import { useEffect, useRef, useState } from "react";
import { AudioLines, BookOpen, Check, Download, RotateCcw, Scissors, Sparkles, Upload } from "lucide-react";
import { decode, toReferenceWav } from "../audio";
import { wordTimestamps, type Language } from "../api";
import { readTake, replaceAudioRange, writeTake, type StudioTake } from "../studio";

function useAudioUrl(audio?: Blob) {
  const [url, setUrl] = useState("");
  useEffect(() => {
    if (!audio) {
      setUrl("");
      return;
    }
    const next = URL.createObjectURL(audio);
    setUrl(next);
    return () => URL.revokeObjectURL(next);
  }, [audio]);
  return url;
}

export interface StudioSource {
  audio: Blob;
  name: string;
  language: Language;
  synthesize: (text: string) => Promise<ArrayBuffer>;
  commit: (audio: Blob) => Promise<void>;
}

export default function Studio({ current, busy, language, synthesize, source }: {
  current?: ArrayBuffer;
  busy: boolean;
  language: Language;
  synthesize: (text: string) => Promise<ArrayBuffer>;
  source?: StudioSource;
}) {
  const [take, setTake] = useState<StudioTake>();
  const [draft, setDraft] = useState<Blob>();
  const [loaded, setLoaded] = useState(false);
  const [working, setWorking] = useState(false);
  const [message, setMessage] = useState("");
  const [start, setStart] = useState("");
  const [end, setEnd] = useState("");
  const [words, setWords] = useState("");
  const [previewFrom, setPreviewFrom] = useState(0);
  const [playhead, setPlayhead] = useState(0);
  const [anchor, setAnchor] = useState<number | null>(null);
  const [episodeSource, setEpisodeSource] = useState<StudioSource>();
  const player = useRef<HTMLAudioElement>(null);
  const url = useAudioUrl(take?.audio);
  const draftUrl = useAudioUrl(draft);
  const disabled = !loaded || busy || working;

  useEffect(() => {
    let mounted = true;
    readTake().then((saved) => {
      if (mounted) setTake(saved);
    }).catch(() => {
      if (mounted) setMessage("تعذّر فتح التسجيل المحفوظ في المتصفح.");
    }).finally(() => {
      if (mounted) setLoaded(true);
    });
    return () => { mounted = false; };
  }, []);

  const perform = async (task: () => Promise<void>) => {
    setWorking(true);
    setMessage("");
    try {
      await task();
    } catch (error) {
      setMessage(error instanceof Error ? error.message : "تعذّر تنفيذ التعديل.");
    } finally {
      setWorking(false);
    }
  };

  const save = async (next: StudioTake) => {
    await writeTake(next);
    setTake(next);
    setDraft(undefined);
    setStart("");
    setEnd("");
    setAnchor(null);
    setMessage("اتحفظ التسجيل في المتصفح.");
  };

  const open = (audio: Blob, name: string, projectSource?: StudioSource) => perform(async () => {
    await decode(await audio.arrayBuffer());
    await save({ audio, name, previous: take && { audio: take.audio, name: take.name, words: take.words } });
    setEpisodeSource(projectSource);
  });

  const prepareWords = () => perform(async () => {
    if (!take) return;
    const duration = player.current?.duration;
    if (!duration || duration > 1800) throw new Error("افتح تسجيل مدته ٣٠ دقيقة أو أقل.");
    const { wav } = await toReferenceWav(take.audio, 1800, 16000);
    const timed = await wordTimestamps(wav, episodeSource?.language ?? language);
    if (!timed.length) throw new Error("التفريغ ما لقاش كلمات. جرّب تحدّد المقطع يدويًا.");
    const next = { ...take, words: timed };
    await writeTake(next);
    setTake(next);
    setMessage("اختار كلمة من النص. لتحديد عبارة، اضغط Shift مع آخر كلمة.");
  });

  const selectWord = (index: number, extend: boolean) => {
    const timed = take?.words;
    if (!timed) return;
    const first = extend && anchor !== null ? Math.min(anchor, index) : index;
    const last = extend && anchor !== null ? Math.max(anchor, index) : index;
    if (!extend || anchor === null) setAnchor(index);
    setDraft(undefined);
    setStart(String(timed[first].start));
    setEnd(String(timed[last].end));
    setWords(timed.slice(first, last + 1).map((word) => word.text).join(" "));
    if (player.current) {
      player.current.pause();
      player.current.currentTime = Math.max(0, timed[first].start - 0.2);
    }
  };

  const makeDraft = () => perform(async () => {
    if (!take || !words.trim() || !start.trim() || !end.trim()) {
      throw new Error("حدّد البداية والنهاية واكتب الكلام البديل.");
    }
    const left = Number(start);
    const right = Number(end);
    if (!Number.isFinite(left) || !Number.isFinite(right) || left < 0 || right <= left || right > (player.current?.duration ?? 0) + 0.0001) {
      throw new Error("حدّد بداية ونهاية بالترتيب داخل التسجيل.");
    }
    const audio = await (episodeSource?.synthesize ?? synthesize)(words.trim());
    setDraft(await replaceAudioRange(take.audio, left, right, audio));
    setPreviewFrom(Math.max(0, left - 1));
  });

  const setRange = (setter: (value: string) => void, value: string) => {
    setDraft(undefined);
    setter(value);
  };

  return (
    <section id="recording-studio" className="card studio" aria-labelledby="studio-title">
      <div className="studio-heading">
        <AudioLines size={18} aria-hidden />
        <h2 id="studio-title">التسجيل المفتوح</h2>
        {take && <span className="take-name" title={take.name} dir="auto">{take.name}</span>}
      </div>
      <div className="studio-actions">
        {source && <button className="btn btn-sm" disabled={disabled || source === episodeSource}
          onClick={() => void open(source.audio, source.name, source)}><BookOpen size={14} /> افتح مقطع الحلقة المختار</button>}
        <button className="btn btn-sm" disabled={disabled || !current} onClick={() => current && void open(new Blob([current], { type: "audio/wav" }), "التسجيل المولّد.wav")}><Sparkles size={14} /> افتح آخر نتيجة</button>
        <label className={`btn btn-sm file-btn${disabled ? " disabled" : ""}`}>
          <Upload size={14} /> افتح ملف صوت
          <input type="file" accept="audio/*" disabled={disabled} onChange={(event) => {
            const file = event.target.files?.[0];
            event.target.value = "";
            if (file) void open(file, file.name);
          }} />
        </label>
        <span className="grow" />
        {take?.previous && <button className="btn btn-sm" disabled={disabled} onClick={() => {
          const previous = take.previous;
          if (previous) void perform(async () => {
            await save(previous);
            setEpisodeSource(undefined);
          });
        }}><RotateCcw size={14} /> ارجع للنسخة السابقة</button>}
        {take && episodeSource && <button className="btn-primary sm" disabled={disabled || take.audio === episodeSource.audio || !!draft}
          onClick={() => void perform(async () => {
            await episodeSource.commit(take.audio);
            setEpisodeSource(undefined);
            setMessage("اتحفظ التصحيح في الحلقة كنسخة تجربة.");
          })}>رجّع التصحيح للحلقة</button>}
      </div>
      {!take && (
        <div className="empty-state">
          <b>صحّح كلمة من غير ما تعيد التسجيل كله</b>
          <span>افتح آخر نتيجة أو أي تسجيل ليك، طلّع الكلمات، حدّد الجزء الغلط، واكتب الصح. البرنامج يولّده بصوتك ويركّبه مكانه.</span>
        </div>
      )}
      {take && url && (
        <>
          <audio ref={player} src={url} controls preload="metadata" aria-label="التسجيل الحالي"
            onTimeUpdate={(event) => setPlayhead(event.currentTarget.currentTime)} />
          <div className="step">
            <div className="step-head"><span className="step-no">1</span><b>حدّد الجزء الغلط</b>
              <span className="grow" />
              <button className="btn btn-sm" disabled={disabled} onClick={() => void prepareWords()}>
                {take.words ? "حدّث توقيت الكلمات" : "طلّع الكلمات من التسجيل"}
              </button>
            </div>
            {take.words ? (
              <>
                <p className="hint">دوس على كلمة، واضغط Shift مع كلمة تانية عشان تحدد من لحد.</p>
                <div className="studio-transcript" dir="auto" aria-label="كلمات التسجيل">
                  {take.words.map((word, index) => (
                    <button key={index} type="button" disabled={disabled}
                      aria-pressed={start !== "" && end !== "" && word.start >= Number(start) && word.end <= Number(end)}
                      className={word.start <= playhead && word.end > playhead ? "playing" : undefined}
                      onClick={(event) => selectWord(index, event.shiftKey)}>
                      {word.text}
                    </button>
                  ))}
                </div>
              </>
            ) : <p className="hint">طلّع الكلمات عشان تختار بالضغط، أو حدّد الثواني بإيدك من المشغّل.</p>}
            <div className="studio-range">
              <label>من ثانية<input type="number" min="0" step="0.01" disabled={disabled} value={start} onChange={(e) => setRange(setStart, e.target.value)} /></label>
              <button className="btn btn-sm" disabled={disabled} onClick={() => setRange(setStart, (player.current?.currentTime ?? 0).toFixed(3))}>البداية من المشغّل</button>
              <label>لحد ثانية<input type="number" min="0" step="0.01" disabled={disabled} value={end} onChange={(e) => setRange(setEnd, e.target.value)} /></label>
              <button className="btn btn-sm" disabled={disabled} onClick={() => setRange(setEnd, (player.current?.currentTime ?? 0).toFixed(3))}>النهاية من المشغّل</button>
            </div>
          </div>
          <div className="step">
            <div className="step-head"><span className="step-no">2</span><b>اكتب الكلام الصح وجرّبه</b></div>
            <label className="studio-words">
              <span className="sr-only">الكلام البديل</span>
              <input dir="auto" value={words} maxLength={300} disabled={disabled} onChange={(e) => setRange(setWords, e.target.value)} placeholder="اكتب الكلمة أو الجملة القصيرة" aria-label="الكلام البديل" />
            </label>
            <div className="studio-actions">
              <button className="btn-primary sm" disabled={disabled} onClick={() => void makeDraft()}><Scissors size={15} /> جرّب التصحيح بالصوت المختار</button>
              <span className="grow" />
              <a className="btn btn-sm" href={url} download={take.name}><Download size={14} /> نزّل التسجيل</a>
            </div>
          </div>
        </>
      )}
      {draft && draftUrl && take && (
        <div className="step studio-draft">
          <div className="step-head"><span className="step-no">3</span><b>اسمع واعتمد</b></div>
          <audio src={draftUrl} controls preload="metadata" aria-label="معاينة التصحيح" onLoadedMetadata={(event) => { event.currentTarget.currentTime = previewFrom; }} />
          <div className="studio-actions">
            <button className="btn-primary sm" disabled={disabled} onClick={() => void perform(() => save({
              name: take.name.replace(/\.[^.]+$/, "") + ".wav",
              audio: draft,
              previous: { audio: take.audio, name: take.name, words: take.words },
            }))}><Check size={15} /> اعتمد التصحيح</button>
            <button className="btn btn-sm" disabled={disabled} onClick={() => setDraft(undefined)}>الغِ المعاينة</button>
          </div>
        </div>
      )}
      {(working || message) && <p role="status">{working ? "بيجهّز الصوت…" : message}</p>}
    </section>
  );
}
