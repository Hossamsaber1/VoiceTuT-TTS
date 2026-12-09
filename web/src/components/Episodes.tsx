import { useEffect, useRef, useState, type ReactNode } from "react";
import {
  ArrowDown, ArrowUp, AudioLines, BookOpen, Check, ChevronLeft, Copy, Download, FileAudio, FolderDown, FolderUp,
  Merge, Mic2, Pencil, Plus, RefreshCw, Sparkles, Trash2,
} from "lucide-react";
import { synthesize } from "../api";
import { exportBackup, exportEpisode, importBackup, loadCourses, makePauseDraft, saveCourses, splitEpisode, type Course, type Episode, type EpisodePart } from "../episodes";
import { readLocal, writeLocal } from "../session";
import { HintsPanel, HintsToggle, MarksBar } from "./Tashkeel";

type View = { courseId?: string; episodeId?: string };
const VIEW_KEY = "voicetut-courses-view";

type PartState = "approved" | "draft" | "stale" | "empty";
const STATE_LABEL: Record<PartState, string> = { approved: "معتمد", draft: "تجربة", stale: "يحتاج مراجعة", empty: "لم يولّد" };
const stateOf = (item: EpisodePart): PartState => item.approved && item.approvedText === item.text ? "approved"
  : item.draft ? "draft" : item.approved ? "stale" : "empty";
const readyCount = (episode: Episode) => episode.parts.filter((p) => stateOf(p) === "approved").length;
const isReady = (episode: Episode) => episode.parts.length > 0 && readyCount(episode) === episode.parts.length;

const move = <T,>(list: T[], index: number, by: number) => {
  const to = index + by;
  if (to < 0 || to >= list.length) return list;
  const next = [...list];
  [next[index], next[to]] = [next[to], next[index]];
  return next;
};
const copyEpisode = (episode: Episode, name = episode.name): Episode => ({
  ...episode, id: crypto.randomUUID(), name, parts: episode.parts.map((p) => ({ ...p, id: crypto.randomUUID() })),
});

interface Ask {
  title: string;
  body?: string;
  confirm: string;
  danger?: boolean;
  /** when set, the dialog shows a text field starting with this value */
  input?: string;
  run: (value: string) => Promise<void> | void;
}

function Dialog({ ask, onClose }: { ask: Ask; onClose: () => void }) {
  const [value, setValue] = useState(ask.input ?? "");
  const field = useRef<HTMLInputElement>(null);
  const confirmBtn = useRef<HTMLButtonElement>(null);
  const close = useRef(onClose);
  close.current = onClose;
  useEffect(() => {
    (ask.input !== undefined ? field.current : confirmBtn.current)?.focus();
    field.current?.select();
    const onKey = (e: KeyboardEvent) => { if (e.key === "Escape") close.current(); };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [ask]);
  const ok = ask.input === undefined || value.trim().length > 0;
  const submit = () => { if (ok) { onClose(); void ask.run(value.trim()); } };
  return (
    <div className="dialog-backdrop" onMouseDown={(e) => { if (e.target === e.currentTarget) onClose(); }}>
      <div className={`dialog${ask.danger ? " danger" : ""}`} role="dialog" aria-modal="true" aria-labelledby="dialog-title">
        <h3 id="dialog-title">{ask.danger && <Trash2 size={18} aria-hidden />} {ask.title}</h3>
        {ask.body && <p>{ask.body}</p>}
        {ask.input !== undefined && (
          <input ref={field} className="field" dir="auto" value={value} onChange={(e) => setValue(e.target.value)}
            onKeyDown={(e) => { if (e.key === "Enter") submit(); }} aria-label={ask.title} />
        )}
        <div className="dialog-actions">
          <button className="btn btn-sm" onClick={onClose}>إلغاء</button>
          <button ref={confirmBtn} className={ask.danger ? "btn btn-sm btn-danger" : "btn-primary sm"} disabled={!ok} onClick={submit}>{ask.confirm}</button>
        </div>
      </div>
    </div>
  );
}

function Progress({ done, total }: { done: number; total: number }) {
  return (
    <span className="progress-label">
      <span className="progress"><i style={{ width: `${total ? (100 * done) / total : 0}%` }} /></span>
      <span><b className="num">{done}</b> من <b className="num">{total}</b></span>
    </span>
  );
}

function IconAction({ label, onClick, disabled, danger, children }: {
  label: string; onClick: () => void; disabled?: boolean; danger?: boolean; children: ReactNode;
}) {
  return (
    <button type="button" className={`icon-btn sm ghost${danger ? " danger" : ""}`} title={label} aria-label={label}
      disabled={disabled} onClick={(e) => { e.stopPropagation(); onClick(); }}>
      {children}
    </button>
  );
}

export default function Episodes({ maxChars, editorText, capture, blocked, onWorking, onStudio }: {
  maxChars: number;
  editorText: string;
  capture: () => Pick<Course, "voice" | "profile">;
  blocked: boolean;
  onWorking: (working: boolean) => void;
  onStudio: (source: { audio: Blob; name: string; course: Course; commit: (audio: Blob) => Promise<void> }) => void;
}) {
  const [courses, setCourses] = useState<Course[]>([]);
  const latest = useRef<Course[]>([]);
  const [view, setView] = useState<View>(() => readLocal<View>(VIEW_KEY, {}, (v) => !!v && typeof v === "object"));
  const [partId, setPartId] = useState("");
  const [name, setName] = useState("");
  const [newOpen, setNewOpen] = useState(false);
  const [addOpen, setAddOpen] = useState(false);
  const [episodeName, setEpisodeName] = useState("");
  const [script, setScript] = useState("");
  const [preSplit, setPreSplit] = useState(true);
  const [edit, setEdit] = useState("");
  const [loaded, setLoaded] = useState(false);
  const [working, setWorking] = useState(false);
  const [message, setMessage] = useState("");
  const [ask, setAsk] = useState<Ask | null>(null);
  const [preview, setPreview] = useState<{ blob?: Blob; url: string }>({ url: "" });
  const [pauseTarget, setPauseTarget] = useState(0.3);
  const previewPlayer = useRef<HTMLAudioElement>(null);
  const partText = useRef<HTMLTextAreaElement>(null);
  const [showHints, setShowHints] = useState(false);
  const backupInput = useRef<HTMLInputElement>(null);
  const previewPosition = useRef({ seconds: 0, playing: false });

  const course = courses.find((item) => item.id === view.courseId);
  const episode = course?.episodes.find((item) => item.id === view.episodeId);
  const part = episode?.parts.find((item) => item.id === partId) ?? episode?.parts[0];
  const partIndex = episode && part ? episode.parts.indexOf(part) : -1;
  const disabled = !loaded || working || blocked;
  const level = !course ? "courses" : !episode ? "course" : "episode";

  useEffect(() => writeLocal(VIEW_KEY, view), [view]);
  useEffect(() => {
    let live = true;
    loadCourses().then((saved) => {
      if (live) { latest.current = saved; setCourses(saved); setLoaded(true); }
    }).catch(() => {
      if (live) setMessage("تعذّر فتح المشاريع المحفوظة في المتصفح.");
    });
    return () => { live = false; };
  }, []);

  useEffect(() => { setEdit(part?.text ?? ""); }, [part?.id, part?.text]);
  const previewBlob = preview.blob;
  useEffect(() => {
    if (!previewBlob) return;
    const url = URL.createObjectURL(previewBlob);
    setPreview((current) => ({ ...current, url }));
    return () => URL.revokeObjectURL(url);
  }, [previewBlob]);
  useEffect(() => {
    previewPosition.current = { seconds: 0, playing: false };
    setPreview({ url: "" });
  }, [part?.id]);

  const go = (next: View) => {
    setView(next);
    setPartId("");
    setAddOpen(false);
    setNewOpen(false);
    setMessage("");
    window.scrollTo({ top: 0, behavior: "smooth" });
  };

  const audition = (blob: Blob | undefined, compare = true) => {
    if (!blob || blob === preview.blob) return;
    const player = previewPlayer.current;
    previewPosition.current = {
      seconds: compare ? player?.currentTime ?? 0 : 0,
      playing: compare && player ? !player.paused && !player.ended : false,
    };
    setPreview({ blob, url: "" });
  };

  const perform = async (task: () => Promise<void>) => {
    setWorking(true);
    onWorking(true);
    setMessage("");
    try { await task(); }
    catch (error) { setMessage(error instanceof Error ? error.message : "تعذّر إتمام العملية."); }
    finally { setWorking(false); onWorking(false); }
  };

  const persist = async (next: Course[]) => {
    await saveCourses(next);
    latest.current = next;
    setCourses(next);
  };

  // ---- edits, always applied to the latest saved list
  const changeCourse = (courseId: string, update: (c: Course) => Course) =>
    persist(latest.current.map((c) => c.id === courseId ? update(c) : c));
  const changeEpisodes = (courseId: string, update: (eps: Episode[]) => Episode[]) =>
    changeCourse(courseId, (c) => ({ ...c, episodes: update(c.episodes) }));
  const changeEpisode = (courseId: string, episodeId: string, update: (e: Episode) => Episode) =>
    changeEpisodes(courseId, (eps) => eps.map((e) => e.id === episodeId ? update(e) : e));
  const changeParts = (update: (parts: EpisodePart[]) => EpisodePart[]) => {
    if (!course || !episode) return Promise.resolve();
    return changeEpisode(course.id, episode.id, (e) => ({ ...e, parts: update(e.parts) }));
  };
  const changePart = (update: (part: EpisodePart) => EpisodePart) =>
    changeParts((parts) => parts.map((item) => item.id === part?.id ? update(item) : item));

  const generatePart = async (project: Course, text: string) => {
    if (text.length > maxChars) throw new Error("نص المقطع أطول من الحد. قلّل النص أو انقل الباقي لمقطع جديد.");
    if (project.profile.voiceMode === "speaker" && !project.profile.speaker) throw new Error("احفظ إعدادات فيها صوت للمشروع.");
    if (project.profile.voiceMode === "clone" && !project.profile.refAudio) throw new Error("احفظ تسجيل مرجعي للمشروع.");
    const result = await synthesize({ ...project.profile, text });
    return new Blob([result.audio], { type: "audio/wav" });
  };

  // ---- courses
  const addCourse = () => perform(async () => {
    if (!name.trim()) throw new Error("اكتب اسم الكورس.");
    const next: Course = { id: crypto.randomUUID(), name: name.trim(), ...capture(), episodes: [] };
    await persist([...latest.current, next]);
    setName("");
    setNewOpen(false);
    go({ courseId: next.id });
  });
  const renameCourse = (c: Course) => setAsk({
    title: "غيّر اسم الكورس", input: c.name, confirm: "احفظ الاسم",
    run: (value) => perform(() => changeCourse(c.id, (x) => ({ ...x, name: value }))),
  });
  const duplicateCourse = (c: Course) => perform(async () => {
    const copy: Course = { ...c, id: crypto.randomUUID(), name: `${c.name} (نسخة)`, episodes: c.episodes.map((e) => copyEpisode(e)) };
    const list = [...latest.current];
    list.splice(list.findIndex((x) => x.id === c.id) + 1, 0, copy);
    await persist(list);
    setMessage(`اتعملت نسخة من «${c.name}» بكل حلقاتها والصوت المولّد.`);
  });
  const deleteCourse = (c: Course) => setAsk({
    title: `امسح كورس «${c.name}»؟`, danger: true, confirm: "امسح الكورس",
    body: `هيتمسح الكورس و${c.episodes.length} حلقة وكل الصوت المولّد فيهم من المتصفح. لو عايز ترجعه بعدين، نزّل نسخة احتياطية الأول.`,
    run: () => perform(async () => {
      await persist(latest.current.filter((x) => x.id !== c.id));
      if (view.courseId === c.id) go({});
    }),
  });
  const moveCourse = (index: number, by: number) => perform(() => persist(move(latest.current, index, by)));
  const updateVoice = (c: Course) => perform(async () => {
    const profile = capture();
    await changeCourse(c.id, (x) => ({ ...x, ...profile }));
    setMessage(`صوت الكورس بقى «${profile.voice}» بالإعدادات وقاموس النطق الحاليين. المقاطع المعتمدة زي ما هي.`);
  });

  // ---- episodes
  const addEpisode = () => perform(async () => {
    if (!course || !episodeName.trim() || !script.trim()) throw new Error("اكتب اسم الحلقة والسكريبت.");
    const next: Episode = { id: crypto.randomUUID(), name: episodeName.trim(),
      parts: splitEpisode(script, maxChars, preSplit).map((text) => ({ id: crypto.randomUUID(), text })) };
    if (!next.parts.length) throw new Error("السكريبت مفيهوش نص يتولّد.");
    await changeEpisodes(course.id, (eps) => [...eps, next]);
    setScript("");
    setEpisodeName("");
    setAddOpen(false);
    setMessage(`اتضافت «${next.name}» واتقسمت ${next.parts.length} جزء.`);
  });
  const renameEpisode = (c: Course, e: Episode) => setAsk({
    title: "غيّر اسم الحلقة", input: e.name, confirm: "احفظ الاسم",
    run: (value) => perform(() => changeEpisode(c.id, e.id, (x) => ({ ...x, name: value }))),
  });
  const duplicateEpisode = (c: Course, e: Episode) => perform(() => changeEpisodes(c.id, (eps) => {
    const list = [...eps];
    list.splice(list.findIndex((x) => x.id === e.id) + 1, 0, copyEpisode(e, `${e.name} (نسخة)`));
    return list;
  }));
  const deleteEpisode = (c: Course, e: Episode) => setAsk({
    title: `امسح «${e.name}»؟`, danger: true, confirm: "امسح الحلقة",
    body: `هيتمسح ${e.parts.length} جزء والصوت المولّد ليهم. مفيش رجوع غير من نسخة احتياطية.`,
    run: () => perform(async () => {
      await changeEpisodes(c.id, (eps) => eps.filter((x) => x.id !== e.id));
      if (view.episodeId === e.id) go({ courseId: c.id });
    }),
  });
  const moveEpisode = (c: Course, index: number, by: number) => perform(() => changeEpisodes(c.id, (eps) => move(eps, index, by)));

  const download = (e: Episode) => perform(async () => {
    const wav = await exportEpisode(e.parts);
    saveFile(wav, e.name.replace(/[<>:"/\\|?*]/g, "_") + ".wav");
  });

  const generateMissing = () => perform(async () => {
    if (!course || !episode) return;
    for (const [index, item] of episode.parts.entries()) {
      if (item.draft || (item.approved && item.approvedText === item.text)) continue;
      setMessage("بيولّد جزء " + (index + 1) + " من " + episode.parts.length + "…");
      const draft = await generatePart(course, item.text);
      await changeParts((parts) => parts.map((p) => p.id === item.id ? { ...p, draft, draftCorrected: false } : p));
    }
    setMessage("الأجزاء جاهزة للمراجعة. اسمع كل جزء واعتمده قبل التصدير.");
  });
  const approveAllDrafts = () => perform(async () => {
    await changeParts((parts) => parts.map((p) => p.draft
      ? { ...p, approved: p.draft, approvedText: p.text, draft: undefined, draftCorrected: false } : p));
    setMessage("اتعتمدت كل التجارب.");
  });

  // ---- parts
  const generate = () => perform(async () => {
    if (!course || !part || !edit.trim()) throw new Error("اكتب نص الجزء.");
    const text = edit.trim();
    const draft = await generatePart(course, text);
    await changePart((item) => ({ ...item, text, draft, draftCorrected: false }));
    audition(draft, false);
    setMessage("اتولّدت نسخة تجربة. اسمعها واعتمدها لو مناسبة.");
  });
  const addPart = (after?: EpisodePart, text = "") => perform(async () => {
    const next: EpisodePart = { id: crypto.randomUUID(), text };
    await changeParts((parts) => {
      if (!after) return [...parts, next];
      const list = [...parts];
      list.splice(list.findIndex((p) => p.id === after.id) + 1, 0, next);
      return list;
    });
    setPartId(next.id);
  });
  const duplicatePart = (p: EpisodePart) => perform(async () => {
    const copy = { ...p, id: crypto.randomUUID() };
    await changeParts((parts) => {
      const list = [...parts];
      list.splice(list.findIndex((x) => x.id === p.id) + 1, 0, copy);
      return list;
    });
    setPartId(copy.id);
  });
  const deletePart = (p: EpisodePart, index: number) => setAsk({
    title: `امسح الجزء ${index + 1}؟`, danger: true, confirm: "امسح الجزء",
    body: "هيتمسح نص الجزء والصوت المولّد ليه.",
    run: () => perform(async () => {
      await changeParts((parts) => parts.filter((x) => x.id !== p.id));
      setPartId("");
    }),
  });
  const mergeNext = (p: EpisodePart, index: number) => {
    const next = episode?.parts[index + 1];
    if (!next) return;
    setAsk({
      title: `ادمج الجزء ${index + 1} مع ${index + 2}؟`, confirm: "ادمج الجزءين",
      body: "النصين هيبقوا جزء واحد، والصوت المولّد ليهم هيتشال عشان يتولّد من جديد.",
      run: () => perform(async () => {
        const text = `${p.text.trim()}\n${next.text.trim()}`;
        if (text.length > maxChars) throw new Error(`الجزء بعد الدمج هيبقى ${text.length} حرف، والحد ${maxChars}.`);
        await changeParts((parts) => parts.filter((x) => x.id !== next.id).map((x) => x.id === p.id
          ? { id: x.id, text, pauseAfter: next.pauseAfter } : x));
      }),
    });
  };
  const movePart = (index: number, by: number) => perform(() => changeParts((parts) => move(parts, index, by)));

  const tighten = () => perform(async () => {
    if (!part) return;
    const source = part.draft ?? (part.approvedText === part.text ? part.approved : undefined);
    if (!source) throw new Error("ولّد الجزء أو اعتمد النص الحالي الأول.");
    const next = await makePauseDraft(source, pauseTarget);
    if (!next) {
      setMessage("مفيش وقفات هادية أطول من الحد في الجزء ده.");
      return;
    }
    await changePart((item) => ({ ...item, draft: next.audio }));
    audition(next.audio, false);
    setMessage("اتقصّرت " + next.count + " وقفة في نسخة تجربة.");
  });

  const saveFile = (blob: Blob, filename: string) => {
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = filename;
    link.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 30000);
  };

  const backup = () => perform(async () => {
    if (!latest.current.length) throw new Error("مفيش كورسات لسه عشان تتحفظ.");
    saveFile(await exportBackup(latest.current), `voicetut-courses-${new Date().toISOString().slice(0, 10)}.json`);
    setMessage("اتعملت نسخة احتياطية فيها كل الكورسات والمقاطع المولّدة.");
  });

  const restore = (file: File) => perform(async () => {
    const restored = await importBackup(file, latest.current);
    if (!restored.length) throw new Error("النسخة الاحتياطية فاضية.");
    await persist([...latest.current, ...restored]);
    setMessage(`اترجّع ${restored.length} كورس من النسخة الاحتياطية.`);
  });

  const openStudio = (c: Course, e: Episode, p: EpisodePart, index: number) => {
    const audio = p.draft ?? p.approved;
    if (!audio) return;
    onStudio({ audio, name: `${e.name} — جزء ${index + 1}.wav`, course: c, commit: async (edited) => {
      const now = latest.current.find((item) => item.id === c.id)?.episodes
        .find((item) => item.id === e.id)?.parts.find((item) => item.id === p.id);
      if (!now || now.text !== p.text || (now.draft ?? now.approved) !== audio) {
        throw new Error("الجزء اتغيّر في الحلقة. افتح نسخته الحالية في الاستوديو.");
      }
      await changeEpisode(c.id, e.id, (ep) => ({
        ...ep, parts: ep.parts.map((x) => x.id === p.id ? { ...x, draft: edited, draftCorrected: true } : x),
      }));
      setMessage("رجع التصحيح للحلقة كنسخة تجربة. اسمعه واعتمده قبل التصدير.");
    } });
  };

  // ---------------------------------------------------------------- render
  const crumbs = (
    <nav className="crumbs" aria-label="مكانك">
      <button type="button" onClick={() => go({})} aria-current={level === "courses" ? "page" : undefined}>
        <BookOpen size={15} aria-hidden /> كل الكورسات
      </button>
      {course && <>
        <ChevronLeft size={15} aria-hidden className="crumb-sep" />
        <button type="button" onClick={() => go({ courseId: course.id })} aria-current={level === "course" ? "page" : undefined}>{course.name}</button>
      </>}
      {course && episode && <>
        <ChevronLeft size={15} aria-hidden className="crumb-sep" />
        <button type="button" aria-current="page">{episode.name}</button>
      </>}
    </nav>
  );

  const status = (working || message) && <p className="status-bar" role="status">{message || "بيجهّز…"}</p>;

  return (
    <div className="courses-app">
      {level !== "courses" && crumbs}
      {status}

      {/* ------------------------------------------------ level 1: all courses */}
      {level === "courses" && <>
        <div className="level-head">
          <div>
            <h2>كورساتك <span className="count-pill num">{courses.length}</span></h2>
          </div>
          <span className="grow" />
          <IconAction label="نسخة احتياطية: نزّل كل الكورسات في ملف" disabled={disabled || !courses.length} onClick={() => void backup()}><FolderDown size={17} /></IconAction>
          <IconAction label="استرجاع كورسات من نسخة احتياطية" disabled={disabled} onClick={() => backupInput.current?.click()}><FolderUp size={17} /></IconAction>
          <input ref={backupInput} type="file" accept="application/json,.json" hidden onChange={(event) => {
            const file = event.target.files?.[0];
            event.target.value = "";
            if (file) void restore(file);
          }} />
          <button className="btn-primary sm" disabled={disabled} onClick={() => setNewOpen((v) => !v)} aria-expanded={newOpen}><Plus size={16} /> كورس جديد</button>
        </div>

        {(newOpen || (loaded && !courses.length)) && (
          <div className="card form-card">
            <b>كورس جديد</b>
            <p className="hint">الكورس هياخد الصوت والإعدادات وقاموس النطق اللي في «لوحة الصوت والإعدادات» دلوقتي. تقدر تغيّرهم بعدين من صفحة الكورس.</p>
            <div className="inline-form">
              <input className="field" aria-label="اسم كورس جديد" placeholder="اسم الكورس، مثلاً: Jenkins من الصفر" value={name} disabled={disabled}
                onChange={(e) => setName(e.target.value)} onKeyDown={(e) => { if (e.key === "Enter" && name.trim()) void addCourse(); }} />
              <button className="btn-primary sm" disabled={disabled || !name.trim()} onClick={() => void addCourse()}>أنشئ الكورس</button>
            </div>
          </div>
        )}

        {loaded && courses.length > 0 && (
          <div className="course-grid">
            {courses.map((c, index) => {
              const parts = c.episodes.flatMap((e) => e.parts);
              const done = parts.filter((p) => stateOf(p) === "approved").length;
              const ready = c.episodes.filter(isReady).length;
              return (
                <article key={c.id} className="card course-tile">
                  <button type="button" className="tile-open" onClick={() => go({ courseId: c.id })} disabled={working}>
                    <span className="tile-icon" aria-hidden><BookOpen size={20} /></span>
                    <span className="tile-title">{c.name}</span>
                    <span className="tile-sub"><Mic2 size={13} aria-hidden /> {c.voice}</span>
                  </button>
                  <dl className="tile-stats">
                    <div><dt>حلقات</dt><dd className="num">{c.episodes.length}</dd></div>
                    <div><dt>جاهزة للتصدير</dt><dd className="num">{ready}</dd></div>
                    <div><dt>أجزاء معتمدة</dt><dd className="num">{done}/{parts.length}</dd></div>
                  </dl>
                  <span className="progress wide"><i style={{ width: `${parts.length ? (100 * done) / parts.length : 0}%` }} /></span>
                  <div className="tile-actions">
                    <button className="btn btn-sm" onClick={() => go({ courseId: c.id })}>افتح الكورس</button>
                    <span className="grow" />
                    <IconAction label="قدّمه" disabled={disabled || index === 0} onClick={() => void moveCourse(index, -1)}><ArrowUp size={15} /></IconAction>
                    <IconAction label="أخّره" disabled={disabled || index === courses.length - 1} onClick={() => void moveCourse(index, 1)}><ArrowDown size={15} /></IconAction>
                    <IconAction label="غيّر الاسم" disabled={disabled} onClick={() => renameCourse(c)}><Pencil size={15} /></IconAction>
                    <IconAction label="اعمل نسخة" disabled={disabled} onClick={() => void duplicateCourse(c)}><Copy size={15} /></IconAction>
                    <IconAction label="امسح الكورس" danger disabled={disabled} onClick={() => deleteCourse(c)}><Trash2 size={15} /></IconAction>
                  </div>
                </article>
              );
            })}
          </div>
        )}
        <p className="hint backup-note">الكورسات متخزنة في المتصفح ده. نزّل نسخة احتياطية بعد كل جلسة شغل.</p>
      </>}

      {/* ------------------------------------------------ level 2: one course, its episodes */}
      {level === "course" && course && <>
        <div className="level-head">
          <div>
            <h2>{course.name}</h2>
            <p className="level-meta">
              <span className="meta-chip"><Mic2 size={14} aria-hidden /> {course.voice}</span>
              <span className="meta-chip"><span className="num">{course.episodes.length}</span> حلقة</span>
              <span className="meta-chip"><span className="num">{course.episodes.filter(isReady).length}</span> جاهزة للتصدير</span>
            </p>
          </div>
          <span className="grow" />
          <IconAction label="غيّر اسم الكورس" disabled={disabled} onClick={() => renameCourse(course)}><Pencil size={16} /></IconAction>
          <IconAction label="اعمل نسخة من الكورس" disabled={disabled} onClick={() => void duplicateCourse(course)}><Copy size={16} /></IconAction>
          <IconAction label="امسح الكورس" danger disabled={disabled} onClick={() => deleteCourse(course)}><Trash2 size={16} /></IconAction>
          <button className="btn-primary sm" disabled={disabled} onClick={() => setAddOpen((v) => !v)} aria-expanded={addOpen}><Plus size={16} /> حلقة جديدة</button>
        </div>

        <div className="card voice-strip">
          <Mic2 size={16} aria-hidden />
          <span>الحلقات بتتولّد بصوت <b>{course.voice}</b> وإعدادات الكورس وقاموس النطق المحفوظ معاه.</span>
          <span className="grow" />
          <button className="btn btn-sm" disabled={disabled} onClick={() => void updateVoice(course)}
            title="ياخد الصوت والإعدادات وقاموس النطق اللي في «لوحة الصوت والإعدادات» دلوقتي">
            <RefreshCw size={14} /> حدّثها من الإعدادات الحالية
          </button>
        </div>

        {(addOpen || !course.episodes.length) && (
          <div className="card form-card">
            <b>حلقة جديدة</b>
            <label>اسم الحلقة<input className="field" value={episodeName} disabled={disabled} onChange={(e) => setEpisodeName(e.target.value)} placeholder="مثلاً: الحلقة 1، مقدمة عن Jenkins" /></label>
            <label>السكريبت<textarea className="field" rows={8} dir="auto" value={script} disabled={disabled} onChange={(e) => setScript(e.target.value)} placeholder="الصق سكريبت الحلقة. البرنامج هيقسمه أجزاء، وتقدر تفصل بنفسك بسطر فيه --- أو Part 2." /></label>
            <div className="form-actions">
              <label className="check"><input type="checkbox" checked={preSplit} disabled={disabled} onChange={(e) => setPreSplit(e.target.checked)} /> اقسم عند --- أو Part</label>
              <span className="grow" />
              <button className="btn btn-sm" disabled={disabled || !editorText.trim()} onClick={() => setScript(editorText)}>هات النص من صفحة التوليد</button>
              {course.episodes.length > 0 && <button className="btn btn-sm" onClick={() => setAddOpen(false)}>إلغاء</button>}
              <button className="btn-primary sm" disabled={disabled || !episodeName.trim() || !script.trim()} onClick={() => void addEpisode()}>أضف الحلقة</button>
            </div>
          </div>
        )}

        {course.episodes.length > 0 && (
          <div className="card list-card">
            <div className="list-head">
              <span className="col-no">#</span>
              <span className="col-name">الحلقة</span>
              <span className="col-parts">الأجزاء</span>
              <span className="col-progress">المعتمد</span>
              <span className="col-actions" />
            </div>
            <ol className="row-list">
              {course.episodes.map((e, index) => {
                const done = readyCount(e);
                return (
                  <li key={e.id} className="ep-row">
                    <span className="col-no num">{index + 1}</span>
                    <button type="button" className="col-name ep-open" onClick={() => go({ courseId: course.id, episodeId: e.id })}>
                      <b>{e.name}</b>
                      <small>{isReady(e) ? <span className="ok"><Check size={13} aria-hidden /> جاهزة للتصدير</span>
                        : e.parts.some((p) => stateOf(p) === "draft") ? "فيها تجارب مستنية مراجعة"
                        : done ? `ناقص ${e.parts.length - done} جزء` : "لسه متولّدتش"}</small>
                    </button>
                    <span className="col-parts num">{e.parts.length}</span>
                    <span className="col-progress"><Progress done={done} total={e.parts.length} /></span>
                    <span className="col-actions">
                      <IconAction label="قدّمها" disabled={disabled || index === 0} onClick={() => void moveEpisode(course, index, -1)}><ArrowUp size={15} /></IconAction>
                      <IconAction label="أخّرها" disabled={disabled || index === course.episodes.length - 1} onClick={() => void moveEpisode(course, index, 1)}><ArrowDown size={15} /></IconAction>
                      <IconAction label="غيّر الاسم" disabled={disabled} onClick={() => renameEpisode(course, e)}><Pencil size={15} /></IconAction>
                      <IconAction label="اعمل نسخة" disabled={disabled} onClick={() => void duplicateEpisode(course, e)}><Copy size={15} /></IconAction>
                      <IconAction label="صدّر WAV" disabled={disabled || !isReady(e)} onClick={() => void download(e)}><Download size={15} /></IconAction>
                      <IconAction label="امسح الحلقة" danger disabled={disabled} onClick={() => deleteEpisode(course, e)}><Trash2 size={15} /></IconAction>
                      <button className="btn btn-sm" onClick={() => go({ courseId: course.id, episodeId: e.id })}>افتح</button>
                    </span>
                  </li>
                );
              })}
            </ol>
          </div>
        )}
      </>}

      {/* ------------------------------------------------ level 3: one episode, its parts */}
      {level === "episode" && course && episode && <>
        <div className="level-head">
          <div>
            <h2>{episode.name}</h2>
            <p className="level-meta">
              <Progress done={readyCount(episode)} total={episode.parts.length} />
              <span className="muted-txt">أجزاء معتمدة</span>
            </p>
          </div>
          <span className="grow" />
          <IconAction label="غيّر اسم الحلقة" disabled={disabled} onClick={() => renameEpisode(course, episode)}><Pencil size={16} /></IconAction>
          <IconAction label="امسح الحلقة" danger disabled={disabled} onClick={() => deleteEpisode(course, episode)}><Trash2 size={16} /></IconAction>
          {episode.parts.some((p) => p.draft) && (
            <button className="btn btn-sm" disabled={disabled} onClick={() => void approveAllDrafts()}><Check size={14} /> اعتمد كل التجارب</button>
          )}
          <button className="btn btn-sm" disabled={disabled || edit.trim() !== (part?.text ?? "") ||
            !episode.parts.some((item) => !item.draft && (!item.approved || item.approvedText !== item.text))}
            onClick={() => void generateMissing()}><Sparkles size={14} /> ولّد الناقص</button>
          <button className={isReady(episode) ? "btn-primary sm" : "btn btn-sm"} disabled={disabled || !isReady(episode) || edit.trim() !== (part?.text ?? "")}
            onClick={() => void download(episode)} title={isReady(episode) ? undefined : "اعتمد كل الأجزاء الأول"}>
            <Download size={14} /> صدّر WAV</button>
        </div>

        <div className="episode-split">
          <section className="card rundown-card" aria-label="أجزاء الحلقة">
            <div className="rundown-head">
              <b>الأجزاء</b><span className="count-pill num">{episode.parts.length}</span>
              <span className="grow" />
              <button className="btn btn-sm" disabled={disabled} onClick={() => void addPart()}><Plus size={14} /> جزء</button>
            </div>
            <ol className="rundown">
              {episode.parts.map((item, index) => {
                const state = stateOf(item);
                return <li key={item.id}>
                  <button className={`part-chip ${state}`} disabled={working}
                    aria-pressed={item.id === part?.id} onClick={() => setPartId(item.id)}>
                    <span className="part-no num">{index + 1}</span>
                    <span className="part-body">
                      <span className="part-text" dir="auto">{item.text.replace(/\s+/g, " ").slice(0, 90) || "جزء فاضي"}</span>
                      <span className="part-state"><i aria-hidden /> {STATE_LABEL[state]}</span>
                    </span>
                  </button>
                </li>;
              })}
            </ol>
          </section>

          {part && <section className="card part-card" aria-label="الجزء المختار">
            <div className="part-panel-head">
              <b>الجزء <span className="num">{partIndex + 1}</span></b>
              <span className={`state-pill ${stateOf(part)}`}>{STATE_LABEL[stateOf(part)]}</span>
              <span className="grow" />
              <IconAction label="قدّمه" disabled={disabled || partIndex === 0} onClick={() => void movePart(partIndex, -1)}><ArrowUp size={15} /></IconAction>
              <IconAction label="أخّره" disabled={disabled || partIndex === episode.parts.length - 1} onClick={() => void movePart(partIndex, 1)}><ArrowDown size={15} /></IconAction>
              <IconAction label="ادمجه مع اللي بعده" disabled={disabled || partIndex === episode.parts.length - 1} onClick={() => mergeNext(part, partIndex)}><Merge size={15} /></IconAction>
              <IconAction label="اعمل نسخة" disabled={disabled} onClick={() => void duplicatePart(part)}><Copy size={15} /></IconAction>
              <IconAction label="امسح الجزء" danger disabled={disabled} onClick={() => deletePart(part, partIndex)}><Trash2 size={15} /></IconAction>
            </div>
            <div className="part-tashkeel">
              <MarksBar taRef={partText} text={edit} onText={setEdit} disabled={disabled} />
              <HintsToggle on={showHints} onToggle={() => setShowHints((v) => !v)} />
            </div>
            <div className="text-box">
              <textarea ref={partText} className="field episode-text" aria-label="نص الجزء" dir="auto" rows={10} value={edit} disabled={disabled} onChange={(e) => setEdit(e.target.value)} />
              <span className={`counter num ltr${edit.trim().length > maxChars ? " over" : ""}`}>{edit.trim().length} / {maxChars}</span>
            </div>
            <HintsPanel show={showHints} taRef={partText} text={edit} />
            <div className="part-toolbar">
              <button className="btn-primary sm" disabled={disabled || !edit.trim()} onClick={() => void generate()}>
                <Sparkles size={15} /> {part.draft || part.approved ? "ولّد تجربة جديدة" : "ولّد الجزء"}</button>
              {part.draft && <button className="btn btn-sm approve" disabled={disabled || !edit.trim() || (!part.draftCorrected && edit.trim() !== part.text)} onClick={() => void perform(() => changePart((item) =>
                ({ ...item, text: edit.trim(), approved: item.draft, approvedText: edit.trim(), draft: undefined, draftCorrected: false })))}><Check size={15} /> اعتمد التجربة</button>}
              <span className="grow" />
              <button className="btn btn-sm" disabled={disabled || !edit.trim() || edit.trim() === part.text}
                onClick={() => void perform(() => changePart((item) => ({ ...item, text: edit.trim(), draft: undefined, draftCorrected: false })))}>احفظ النص</button>
              <button className="btn btn-sm" disabled={disabled || !edit.trim() || edit.trim() === part.text}
                onClick={() => void addPart(part, edit.trim())} title="يسيب الجزء ده زي ما هو ويضيف النص المكتوب كجزء جديد بعده">النص كجزء جديد بعده</button>
            </div>

            {(part.approved || part.draft) ? <div className="part-sub">
              <div className="part-sub-head">
                <b>اسمع وقارن</b>
                <span className="grow" />
                <div className="ab" role="group" aria-label="مقارنة المعتمد والتجربة">
                  {part.approved && <button className="btn btn-sm" aria-pressed={preview.blob === part.approved}
                    onClick={() => audition(part.approved)}><span className="ab-key">A</span> المعتمد</button>}
                  {part.draft && <button className="btn btn-sm" aria-pressed={preview.blob === part.draft}
                    onClick={() => audition(part.draft)}><span className="ab-key">B</span> التجربة</button>}
                </div>
              </div>
              {preview.url ? <audio ref={previewPlayer} controls src={preview.url} aria-label="معاينة الجزء"
                onLoadedMetadata={(event) => {
                  const audio = event.currentTarget;
                  const { seconds, playing } = previewPosition.current;
                  audio.currentTime = Math.min(seconds, Math.max(0, audio.duration - 0.05));
                  if (playing) void audio.play().catch(() => {});
                }} /> : <p className="hint">اختار A أو B عشان تسمع.</p>}
              <button className="link-btn" disabled={disabled} onClick={() => openStudio(course, episode, part, partIndex)}>
                <AudioLines size={14} /> فيه كلمة غلط؟ صحّحها في الاستوديو</button>
            </div> : <div className="part-sub empty-audio"><FileAudio size={18} aria-hidden /> لسه مفيش صوت للجزء ده. اكتب النص ودوس «ولّد الجزء».</div>}

            <div className="part-sub">
              <div className="part-sub-head"><b>الوقفات</b></div>
              <div className="pacing-grid">
                {part.id !== episode.parts.at(-1)?.id && <label>وقفة بعد الجزء
                  <select value={part.pauseAfter ?? 0.35} disabled={disabled} onChange={(event) => {
                    const pauseAfter = Number(event.target.value);
                    void perform(() => changePart((item) => ({ ...item, pauseAfter })));
                  }}>
                    <option value={0}>بدون وقفة إضافية</option>
                    <option value={0.2}>٠٫٢٠ ثانية</option>
                    <option value={0.35}>٠٫٣٥ ثانية</option>
                    <option value={0.65}>٠٫٦٥ ثانية</option>
                    <option value={1}>ثانية</option>
                  </select>
                </label>}
                {(part.draft || (part.approved && part.approvedText === part.text)) && <>
                  <label>أقصى سكوت جوه الجزء
                    <select value={pauseTarget} disabled={disabled} onChange={(event) => setPauseTarget(Number(event.target.value))}>
                      <option value={0.2}>٠٫٢٠ ثانية</option>
                      <option value={0.3}>٠٫٣٠ ثانية</option>
                      <option value={0.45}>٠٫٤٥ ثانية</option>
                    </select>
                  </label>
                  <button className="btn btn-sm" disabled={disabled || edit.trim() !== part.text} onClick={() => void tighten()}>قصّر السكوت الطويل</button>
                </>}
              </div>
            </div>
          </section>}
          {!part && <section className="card part-card empty-state">
            <b>الحلقة مفيهاش أجزاء</b>
            <span>دوس «+ جزء» عشان تضيف أول جزء.</span>
          </section>}
        </div>
      </>}

      {ask && <Dialog ask={ask} onClose={() => setAsk(null)} />}
    </div>
  );
}
