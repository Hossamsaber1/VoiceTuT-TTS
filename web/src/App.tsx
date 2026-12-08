import { AnimatePresence, motion } from "framer-motion";
import { AlertCircle, AudioLines, BookOpen, Languages, CheckCircle2, Info as InfoIcon, Mic2, PanelLeftClose, PanelLeftOpen, SlidersHorizontal, Sparkles, Square, Waves } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { cancelJob, getInfo, newerBuildAvailable, onJobState, serverStatus, type JobState, type ServerStatus, streamSynth, synthesize, type Info, type Language, type Metrics, type SynthRequest, type VoiceMode } from "./api";
import { audioContext, concat, decode, encodeWav, engine, mono } from "./audio";
import Editor, { type EditorHandle } from "./components/Editor";
import Episodes from "./components/Episodes";
import { PageHead, Sidebar } from "./components/Header";
import Output, { type HistoryItem, type RunState } from "./components/Output";
import Settings, { COURSE_PARAMS, DEFAULT_PARAMS, type Params } from "./components/Settings";
import Studio, { type StudioSource } from "./components/Studio";
import { Segmented } from "./components/ui";
import Voices, { type RefClip } from "./components/Voices";
import { stopPreview, useTheme, useToasts } from "./hooks";
import { applyPronunciation, DEFAULT_PRONUNCIATION, pronunciationRules } from "./pronunciation";
import { loadValue, persistStorage, readLocal, saveValue, writeLocal } from "./session";

type GenMode = "generate" | "stream";
type Workspace = "generate" | "courses" | "studio";
const WORKSPACE_KEY = "voicetut-workspace";
type Panel = "voice" | "settings" | "lexicon";
const PANEL_KEY = "voicetut-panel";
const HIDDEN_KEY = "voicetut-panel-hidden";

const PAGES: Record<Workspace, { title: string; lead: string }> = {
  generate: { title: "توليد", lead: "اكتب النص بالمصري ومصطلحاته بالإنجليزي، واسمعه بالصوت المختار." },
  courses: { title: "الكورسات", lead: "كل كورس فيه حلقات، وكل حلقة فيها أجزاء تولّدها وتراجعها وتعتمدها، وبعدين تصدّرها WAV." },
  studio: { title: "الاستوديو", lead: "صحّح كلمة أو جملة في تسجيل جاهز من غير ما تعيد التسجيل كله." },
};

const FIRST_TEXT = "اتفقنا نعمل ال meeting بكرة الصبح، فياريت كل واحد يجهز ال presentation بتاعته.";
const FIRST_TEXT_EN = "The meeting has been moved to Thursday at 3:30, so please update your calendars.";

function loadParams(): Params {
  try {
    const p = JSON.parse(localStorage.getItem("voicetut-params") || "null");
    if (p && typeof p.numStep === "number") return { ...DEFAULT_PARAMS, ...p };
  } catch {
    /* ignore */
  }
  return DEFAULT_PARAMS;
}

interface Draft {
  text: string;
  language: Language;
  voiceMode: VoiceMode;
  refText: string;
  genMode: GenMode;
}

const DRAFT_KEY = "voicetut-draft";
const DEFAULT_DRAFT: Draft = { text: FIRST_TEXT, language: "arz", voiceMode: "speaker", refText: "", genMode: "generate" };
const isDraft = (v: unknown) => !!v && typeof (v as Draft).text === "string";

type StoredClip = Omit<RefClip, "url">;

export default function App() {
  const [draft] = useState<Draft>(() => ({ ...DEFAULT_DRAFT, ...readLocal(DRAFT_KEY, DEFAULT_DRAFT, isDraft) }));
  const [theme, toggleTheme] = useTheme();
  const { toasts, push } = useToasts();

  // a tab left open across an update keeps running the old code and its requests fail:
  // check for a newer build when the tab gets focus and every 5 minutes
  const [stale, setStale] = useState(false);
  const [job, setJob] = useState<JobState>({ phase: "idle" });
  useEffect(() => onJobState(setJob), []);
  // what the server is doing (newer servers only): fast while we wait on it, slow otherwise
  const [server, setServer] = useState<ServerStatus | null>(null);
  const active = job.phase !== "idle";
  useEffect(() => {
    let dead = false;
    let timer = 0;
    const tick = async () => {
      const s = await serverStatus();
      if (dead) return;
      setServer(s);
      if (s !== null || active) timer = window.setTimeout(tick, active ? 1500 : 8000);
    };
    void tick();
    return () => { dead = true; clearTimeout(timer); };
  }, [active]);
  useEffect(() => {
    const check = () => { newerBuildAvailable().then((n) => n && setStale(true)).catch(() => {}); };
    const timer = window.setInterval(check, 5 * 60 * 1000);
    window.addEventListener("focus", check);
    return () => { clearInterval(timer); window.removeEventListener("focus", check); };
  }, []);

  const [info, setInfo] = useState<Info | null>(null);
  const [offline, setOffline] = useState(false);

  const [text, setText] = useState(draft.text);
  const [language, setLanguage] = useState<Language>(draft.language);
  const [voiceMode, setVoiceMode] = useState<VoiceMode>(draft.voiceMode);
  const [speaker, setSpeaker] = useState<string | null>(() => {
    try { return localStorage.getItem("voicetut-speaker"); } catch { return null; }
  });
  const [clip, setClip] = useState<RefClip | null>(null);
  const [refText, setRefText] = useState(draft.refText);
  const [params, setParams] = useState<Params>(loadParams);
  const [genMode, setGenMode] = useState<GenMode>(draft.genMode);
  const [workspace, setWorkspace] = useState<Workspace>(() =>
    readLocal<Workspace>(WORKSPACE_KEY, "generate", (v) => v === "generate" || v === "courses" || v === "studio"));
  useEffect(() => writeLocal(WORKSPACE_KEY, workspace), [workspace]);
  const [panel, setPanel] = useState<Panel>(() =>
    readLocal<Panel>(PANEL_KEY, "voice", (v) => v === "voice" || v === "settings" || v === "lexicon"));
  useEffect(() => writeLocal(PANEL_KEY, panel), [panel]);
  // the voice + settings panel takes room the courses page needs: hidden there unless asked for
  const [hiddenPanel, setHiddenPanel] = useState<Record<Workspace, boolean>>(() =>
    readLocal(HIDDEN_KEY, { generate: false, courses: true, studio: false }, (v) => !!v && typeof v === "object"));
  useEffect(() => writeLocal(HIDDEN_KEY, hiddenPanel), [hiddenPanel]);
  const inspectorOpen = !hiddenPanel[workspace];
  const [pronunciation, setPronunciation] = useState(() => {
    try { return localStorage.getItem("voicetut-pronunciation") ?? DEFAULT_PRONUNCIATION; }
    catch { return DEFAULT_PRONUNCIATION; }
  });

  const [run, setRun] = useState<RunState>("idle");
  const [metrics, setMetrics] = useState<Metrics | null>(null);
  const [history, setHistory] = useState<HistoryItem[]>([]);
  const [currentId, setCurrentId] = useState<number | null>(null);
  const [voiceLabel, setVoiceLabel] = useState("");
  const [paragraphIndex, setParagraphIndex] = useState(0);
  const [paragraphClips, setParagraphClips] = useState<Record<string, HistoryItem>>({});
  const [studioGenerating, setStudioGenerating] = useState(false);
  const [episodeWorking, setEpisodeWorking] = useState(false);
  const [studioSource, setStudioSource] = useState<StudioSource>();

  const abort = useRef<AbortController | null>(null);
  const editor = useRef<EditorHandle>(null);
  const editorWrap = useRef<HTMLDivElement>(null);

  // ---- server info (retries while a Space is waking up)
  useEffect(() => {
    let dead = false;
    let timer = 0;
    const load = () =>
      getInfo()
        .then((i) => {
          if (dead) return;
          const pinned = i.speakers.find((s) => s.speaker_id === "local_hossam_saber");
          setInfo(pinned ? { ...i, speakers: [pinned, ...i.speakers.filter((s) => s !== pinned)] } : i);
          setOffline(false);
          setSpeaker((s) => i.speakers.some((x) => x.speaker_id === s)
            ? s
            : pinned?.speaker_id ?? i.speakers.find((x) => x.speaker_name === "Mohammed")?.speaker_id ?? i.speakers[0]?.speaker_id ?? null);
        })
        .catch(() => {
          if (dead) return;
          setOffline(true);
          timer = window.setTimeout(load, 4000);
        });
    load();
    return () => {
      dead = true;
      clearTimeout(timer);
    };
  }, []);

  useEffect(() => {
    try {
      localStorage.setItem("voicetut-params", JSON.stringify(params));
      localStorage.setItem("voicetut-pronunciation", pronunciation);
      if (speaker) localStorage.setItem("voicetut-speaker", speaker);
    } catch {
      /* ignore */
    }
  }, [params, speaker, pronunciation]);

  // ---- keep the session across reloads: text + settings now, audio once restored
  const [restored, setRestored] = useState(false);
  useEffect(() => {
    writeLocal(DRAFT_KEY, { text, language, voiceMode, refText, genMode } satisfies Draft);
  }, [text, language, voiceMode, refText, genMode]);

  useEffect(() => {
    let dead = false;
    persistStorage();
    void (async () => {
      const [saved, savedClip, savedCurrent] = await Promise.all([
        loadValue<HistoryItem[]>("history"),
        loadValue<StoredClip>("clip"),
        loadValue<number>("currentId"),
      ]);
      if (dead) return;
      if (savedClip?.wav) setClip({ ...savedClip, url: URL.createObjectURL(savedClip.wav) });
      if (saved?.length) {
        setHistory(saved);
        const current = saved.find((h) => h.id === savedCurrent) ?? saved[0];
        setCurrentId(current.id);
        setMetrics(current.metrics);
        setVoiceLabel(current.voice);
        try {
          await engine.load(current.audio, { autoplay: false });
          if (!dead) setRun("ready");
        } catch {
          /* undecodable leftover: keep it in the list, don't load it */
        }
      }
      if (!dead) setRestored(true);
    })();
    return () => {
      dead = true;
    };
  }, []);

  useEffect(() => {
    if (restored) void saveValue("history", history);
  }, [history, restored]);
  useEffect(() => {
    if (restored) void saveValue("currentId", currentId);
  }, [currentId, restored]);
  useEffect(() => {
    if (!restored) return;
    void saveValue("clip", clip ? { wav: clip.wav, duration: clip.duration, peaks: clip.peaks, name: clip.name } : null);
  }, [clip, restored]);

  // space bar = play / pause (outside text fields)
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const t = e.target as HTMLElement;
      if (e.code !== "Space" || t.closest("textarea, input, button, [role=slider], [role=option], a")) return;
      const mode = engine.getState().mode;
      if (mode !== "ready" && mode !== "streaming") return;
      e.preventDefault();
      engine.toggle();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  const busy = run === "busy" || studioGenerating || episodeWorking;
  const maxChars = info?.max_chars ?? 3000;
  const paragraphs = text.trim().split(/\r?\n[^\S\r\n]*\r?\n/).map((p) => p.trim()).filter(Boolean);
  const selectedParagraph = Math.min(paragraphIndex, Math.max(0, paragraphs.length - 1));
  let rules = new Map<string, string>();
  let pronunciationError = "";
  try { rules = pronunciationRules(pronunciation); }
  catch (error) { pronunciationError = (error as Error).message; }
  const pronounce = (t: string) => applyPronunciation(t, rules);
  const paragraphKey = (index: number) => JSON.stringify([
    index, pronounce(paragraphs[index] ?? ""), language, voiceMode,
    voiceMode === "speaker" ? speaker : [clip?.url, refText], params,
  ]);
  const paragraphClip = paragraphClips[paragraphKey(selectedParagraph)];
  const requestFor = (t: string): SynthRequest => ({
    text: pronounce(t), language, voiceMode, speaker,
    refAudio: clip?.wav ?? null, refText,
    numStep: params.numStep, guidance: params.guidance,
    speed: params.speed, normalize: params.normalize,
    seed: params.lockTake ? params.seed : null, pauseScale: params.pauseScale, takes: params.takes,
  });

  const currentVoiceName = useCallback(() => {
    if (voiceMode === "clone") return "صوتك";
    return info?.speakers.find((s) => s.speaker_id === speaker)?.arabic_name ?? "";
  }, [voiceMode, speaker, info]);

  const addHistory = (audio: ArrayBuffer, m: Metrics, duration: number, voice: string, t: string) => {
    const item = { id: Date.now(), text: t, voice, duration, audio, metrics: m };
    setHistory((h) => [item, ...h].slice(0, 6));
    setCurrentId(item.id);
    return item;
  };

  const generate = async (paragraph?: { text: string; key: string }) => {
    if (busy) return;
    const t = (paragraph?.text ?? text).trim();
    if (!t) return push("info", "اكتب النص الأول");
    if (t.length > maxChars) return push("error", `النص أطول من ${maxChars} حرف`);
    if (!info) return push("error", "السيرفر لسه مش جاهز، استنى ثواني");
    if (voiceMode === "speaker" && !speaker) return push("info", "اختار صوت");
    if (voiceMode === "clone" && !clip) return push("info", "ارفع أو سجّل صوت مرجعي الأول");

    stopPreview();
    audioContext(); // unlock audio inside the click gesture
    const req = requestFor(t);
    if (pronunciationError) return push("error", pronunciationError);
    if (req.text.length > maxChars) return push("error", "النص بعد قواعد النطق أطول من الحد المسموح.");
    const voice = currentVoiceName();
    setRun("busy");
    setMetrics(null);
    setVoiceLabel(voice);

    if (paragraph || genMode === "generate") {
      engine.setLoading();
      try {
        const { audio, metrics: m } = await synthesize(req);
        await engine.load(audio);
        setMetrics(m);
        const item = addHistory(audio, m, m.audio, voice, t);
        if (paragraph) {
          setParagraphClips((clips) => ({
            ...clips,
            [paragraph.key]: item,
          }));
        }
        setRun("ready");
      } catch (e) {
        engine.reset();
        setRun("error");
        push("error", (e as Error).message);
      }
      return;
    }

    // streaming
    const ac = new AbortController();
    abort.current = ac;
    const parts: ArrayBuffer[] = [];
    let last: Metrics | null = null;
    engine.setLoading();
    try {
      let first = true;
      for await (const { audio, metrics: m } of streamSynth(req, ac.signal)) {
        if (first) {
          engine.beginStream();
          first = false;
        }
        parts.push(audio);
        last = m;
        setMetrics(m);
        await engine.pushChunk(audio);
      }
      engine.endStream({ cancelled: ac.signal.aborted });
      if (!parts.length) {
        if (!ac.signal.aborted) throw new Error("مفيش صوت رجع من السيرفر");
        engine.reset();
        setRun("idle");
        return;
      }
      setRun(ac.signal.aborted ? "idle" : "ready");
      // keep a stitched copy in the history list
      const decoded = await Promise.all(parts.map(decode));
      const sr = decoded[0].sampleRate;
      const all = concat(decoded.map(mono));
      const wav = await encodeWav(all, sr).arrayBuffer();
      addHistory(wav, last!, all.length / sr, voice, t);
    } catch (e) {
      engine.endStream({ cancelled: true });
      if (!parts.length) engine.reset();
      setRun("error");
      push("error", (e as Error).message);
    } finally {
      abort.current = null;
    }
  };

  const stop = () => {
    abort.current?.abort();
    engine.endStream({ cancelled: true });
  };

  const pick = async (h: HistoryItem) => {
    stopPreview();
    setCurrentId(h.id);
    setMetrics(h.metrics);
    setVoiceLabel(h.voice);
    setRun("ready");
    await engine.load(h.audio);
  };

  const streaming = busy && abort.current !== null;
  const busyLabel = job.phase === "waiting"
    ? `السيرفر مشغول بطلب تاني، ${job.position != null && job.position > 0 ? `دورك رقم ${job.position + 1}` : "طلبك التالي"}`
    : job.phase === "running" && job.progress?.desc
      ? job.progress.desc + (job.progress.fraction != null ? ` · ${Math.round(job.progress.fraction * 100)}%` : "")
      : streaming ? "بيجهّز أول جملة…" : "بيولّد الصوت…";

  const isCourse = JSON.stringify(params) === JSON.stringify(COURSE_PARAMS);
  const presetLabel = isCourse ? "سرد الكورسات" : JSON.stringify(params) === JSON.stringify(DEFAULT_PARAMS) ? "افتراضي" : "مخصّص";
  const page = PAGES[workspace];

  return (
    <>
      <div className="app">
        <Sidebar
          info={info}
          offline={offline}
          theme={theme}
          onTheme={toggleTheme}
          busy={busy}
          voice={currentVoiceName()}
          preset={presetLabel}
          job={job}
          server={server}
          onCancel={cancelJob}
          value={workspace}
          onChange={(w) => { setWorkspace(w); window.scrollTo({ top: 0, behavior: "smooth" }); }}
          items={[
            { value: "generate", label: "توليد", hint: "نص لصوت مباشرة", icon: <Sparkles size={18} /> },
            { value: "courses", label: "الكورسات", hint: "حلقات ومقاطع معتمدة", icon: <BookOpen size={18} /> },
            { value: "studio", label: "الاستوديو", hint: "تصحيح كلمة في تسجيل", icon: <AudioLines size={18} /> },
          ]}
        />

        <div className="stage">
          {stale && (
            <div className="update-banner" role="alert">
              <span>اتعمل تحديث للبرنامج، والصفحة المفتوحة دي لسه على النسخة القديمة.</span>
              <button className="btn btn-sm" onClick={() => window.location.reload()}>تحميل النسخة الجديدة</button>
            </div>
          )}
          <PageHead title={page.title} lead={page.lead}>
            <button className="btn btn-sm" aria-pressed={inspectorOpen}
              onClick={() => setHiddenPanel((h) => ({ ...h, [workspace]: !h[workspace] }))}>
              {inspectorOpen ? <PanelLeftClose size={15} /> : <PanelLeftOpen size={15} />}
              {inspectorOpen ? "اخفي لوحة الصوت" : "لوحة الصوت والإعدادات"}
            </button>
          </PageHead>
          <div className={`layout${inspectorOpen ? "" : " no-inspector"}`}>
          <main className="col" ref={editorWrap} style={{ scrollMarginTop: 24 }}>
            {/* panes stay mounted so switching tabs never drops work in progress */}
            <div className="pane" hidden={workspace !== "generate"}>
            <Editor
              ref={editor}
              text={text}
              spokenText={pronounce(text)}
              normalize={params.normalize}
              onText={setText}
              language={language}
              onLanguage={setLanguage}
              maxChars={maxChars}
              longestParagraph={paragraphs.reduce((max, p) => Math.max(max, p.length), 0)}
              examples={language === "en" ? info?.examples_en ?? [FIRST_TEXT_EN] : info?.examples ?? [FIRST_TEXT]}
              onSubmit={() => void generate()}
              onToast={push}
            />

            {paragraphs.length > 1 && (
              <div className="card gen-bar paragraph-bar">
                <select
                  className="btn"
                  aria-label="اختار فقرة"
                  value={selectedParagraph}
                  disabled={busy}
                  onChange={(e) => setParagraphIndex(Number(e.target.value))}
                >
                  {paragraphs.map((p, i) => (
                    <option key={i} value={i}>فقرة {i + 1} — {p.replace(/\s+/g, " ").slice(0, 48)}</option>
                  ))}
                </select>
                {paragraphClip && (
                  <button className="btn" type="button" disabled={busy} onClick={() => void pick(paragraphClip)}>
                    اسمع آخر توليد للفقرة
                  </button>
                )}
                <button className="btn" type="button" disabled={busy || !info} onClick={() => void generate({
                  text: paragraphs[selectedParagraph], key: paragraphKey(selectedParagraph),
                })}>
                  {paragraphClip ? "أعد توليد الفقرة" : "ولّد الفقرة"}
                </button>
              </div>
            )}

            <div className="card gen-bar">
              <Segmented
                label="طريقة التوليد"
                value={genMode}
                onChange={setGenMode}
                options={[
                  { value: "generate", label: "توليد", icon: <Sparkles size={15} /> },
                  { value: "stream", label: "بث مباشر", icon: <Waves size={15} /> },
                ]}
              />
              <span className="grow" />
              <AnimatePresence mode="wait" initial={false}>
                {streaming ? (
                  <motion.button key="stop" className="btn" onClick={stop} initial={{ opacity: 0, scale: 0.95 }} animate={{ opacity: 1, scale: 1 }} exit={{ opacity: 0, scale: 0.95 }}>
                    <Square size={14} fill="currentColor" />
                    وقّف
                  </motion.button>
                ) : null}
              </AnimatePresence>
              <motion.button className={`btn-primary${busy ? " busy" : ""}`} onClick={() => void generate()} disabled={busy || !info} whileTap={{ scale: 0.98 }}>
                <span className="shine" />
                {busy ? <span className="spinner" /> : genMode === "stream" ? <Waves size={19} /> : <Sparkles size={19} />}
                {busy ? (streaming ? "بيبث…" : "بيولّد…") : genMode === "stream" ? "ابدأ البث" : "ولّد الصوت"}
              </motion.button>
            </div>

            <Output
              run={run}
              busyLabel={busyLabel}
              metrics={metrics}
              voiceLabel={voiceLabel}
              history={history}
              currentId={currentId}
              onPick={pick}
            />
            </div>
            <div className="pane" hidden={workspace !== "courses"}>
            <Episodes maxChars={maxChars} editorText={text}
              blocked={run === "busy" || studioGenerating}
              onWorking={setEpisodeWorking}
              capture={() => {
                if (!info) throw new Error("استنى السيرفر يبقى جاهز.");
                if ((voiceMode === "speaker" && !speaker) || (voiceMode === "clone" && !clip)) {
                  throw new Error("اختار صوت المشروع الأول.");
                }
                pronunciationRules(pronunciation);
                const { text: _, ...profile } = requestFor("");
                return { voice: currentVoiceName(), profile, pronunciation };
              }}
              onStudio={({ audio, name, course, commit }) => {
                setStudioSource({ audio, name, commit, language: course.profile.language,
                  synthesize: async (replacement) => {
                    const spoken = applyPronunciation(replacement, pronunciationRules(course.pronunciation));
                    if (spoken.length > maxChars) throw new Error("نص التصحيح أطول من الحد.");
                    setStudioGenerating(true);
                    try { return (await synthesize({ ...course.profile, text: spoken })).audio; }
                    finally { setStudioGenerating(false); }
                  },
                });
                setWorkspace("studio");
                window.scrollTo({ top: 0, behavior: "smooth" });
              }}
            />
            </div>
            <div className="pane" hidden={workspace !== "studio"}>
            <Studio
              current={(history.find((h) => h.id === currentId) ??
                Object.values(paragraphClips).find((h) => h.id === currentId))?.audio}
              busy={busy}
              language={language}
              source={studioSource}
              synthesize={async (replacement) => {
                if (pronunciationError) throw new Error(pronunciationError);
                if (!info) throw new Error("السيرفر لسه مش جاهز.");
                if (voiceMode === "speaker" && !speaker) throw new Error("اختار الصوت اللي سجلت بيه.");
                if (voiceMode === "clone" && !clip) throw new Error("ارفع مرجع الصوت الأول.");
                setStudioGenerating(true);
                try {
                  const request = requestFor(replacement);
                  if (request.text.length > maxChars) throw new Error("النص بعد قواعد النطق أطول من الحد المسموح.");
                  return (await synthesize(request)).audio;
                } finally {
                  setStudioGenerating(false);
                }
              }}
            />
            </div>
          </main>

          <aside className="inspector" aria-label="الصوت والإعدادات" hidden={!inspectorOpen}>
            <Segmented
              full
              label="لوحة الضبط"
              value={panel}
              onChange={setPanel}
              options={[
                { value: "voice", label: "الصوت", icon: <Mic2 size={15} /> },
                { value: "settings", label: "الإعدادات", icon: <SlidersHorizontal size={15} /> },
                { value: "lexicon", label: "النطق", icon: pronunciationError ? <AlertCircle size={15} className="icon-bad" /> : <Languages size={15} /> },
              ]}
            />
            <div className="inspector-body">
            <div className="pane" hidden={panel !== "voice"}>
            <Voices
              speakers={info?.speakers ?? []}
              mode={voiceMode}
              onMode={setVoiceMode}
              speaker={speaker}
              onSpeaker={setSpeaker}
              clip={clip}
              onClip={setClip}
              refText={refText}
              onRefText={setRefText}
              onToast={push}
            />
            </div>
            <div className="pane" hidden={panel !== "settings"}>
            <Settings value={params} onChange={setParams} />
            </div>
            <div className="pane" hidden={panel !== "lexicon"}>
            <section className="card" aria-labelledby="pronunciation-title">
              <div className="card-head">
                <h2 id="pronunciation-title"><Languages size={16} /> قاموس النطق</h2>
                <span className="grow" />
                <span className={`count-pill${pronunciationError ? " bad" : ""}`}>
                  {pronunciationError ? "فيه خطأ" : `${rules.size} قاعدة`}
                </span>
              </div>
              <div className="side-body">
                <p className="hint">قاعدة في كل سطر: <code dir="ltr">النص =&gt; طريقة النطق</code>. بتتطبق على التوليد والكورسات والاستوديو.</p>
                <textarea className="field mono" dir="auto" rows={14} maxLength={5000} spellCheck={false}
                  aria-label="قواعد النطق" aria-invalid={!!pronunciationError}
                  value={pronunciation} onChange={(event) => setPronunciation(event.target.value)}
                  placeholder="Pipeline => بايبلاين" />
                {pronunciationError && <p className="field-error" role="alert">{pronunciationError}</p>}
              </div>
            </section>
            </div>
            </div>
          </aside>
          </div>
        </div>
      </div>

      <div className="toasts" aria-live="polite">
        <AnimatePresence>
          {toasts.map((t) => (
            <motion.div
              key={t.id}
              layout
              className={`toast ${t.kind}`}
              initial={{ opacity: 0, y: 16, scale: 0.96 }}
              animate={{ opacity: 1, y: 0, scale: 1 }}
              exit={{ opacity: 0, y: 8, scale: 0.96 }}
            >
              {t.kind === "error" ? <AlertCircle size={17} /> : t.kind === "ok" ? <CheckCircle2 size={17} /> : <InfoIcon size={17} />}
              <span>{t.text}</span>
            </motion.div>
          ))}
        </AnimatePresence>
      </div>
    </>
  );
}
