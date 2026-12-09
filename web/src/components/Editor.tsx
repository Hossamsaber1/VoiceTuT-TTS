import { AnimatePresence, motion } from "framer-motion";
import { Eye, Shuffle, Trash2 } from "lucide-react";
import { forwardRef, useEffect, useImperativeHandle, useRef, useState } from "react";
import { normalizeText, type Language } from "../api";
import { HintsPanel, HintsToggle, MarksBar } from "./Tashkeel";
import { Segmented } from "./ui";

export interface EditorHandle {
  focus: () => void;
}

function CountRing({ n, max }: { n: number; max: number }) {
  const f = Math.min(1, n / max);
  const r = 7;
  const c = 2 * Math.PI * r;
  return (
    <span className={`counter num${n > max ? " over" : ""}`}>
      <svg width="18" height="18" viewBox="0 0 18 18" aria-hidden>
        <circle cx="9" cy="9" r={r} fill="none" stroke="var(--surface-3)" strokeWidth="2.5" />
        <motion.circle
          cx="9"
          cy="9"
          r={r}
          fill="none"
          stroke={n > max ? "var(--danger)" : f > 0.85 ? "var(--warn)" : "var(--accent)"}
          strokeWidth="2.5"
          strokeLinecap="round"
          strokeDasharray={c}
          animate={{ strokeDashoffset: c * (1 - f) }}
          transform="rotate(-90 9 9)"
        />
      </svg>
      <span className="ltr">
        {n.toLocaleString("en")} / {max.toLocaleString("en")}
      </span>
    </span>
  );
}

const Editor = forwardRef<
  EditorHandle,
  {
    text: string;
    spokenText: string;
    normalize: boolean;
    onText: (t: string) => void;
    language: Language;
    onLanguage: (l: Language) => void;
    maxChars: number;
    longestParagraph: number;
    examples: string[];
    onSubmit: () => void;
    onToast: (kind: "error" | "info" | "ok", text: string) => void;
  }
>(function Editor({ text, spokenText, normalize, onText, language, onLanguage, maxChars, longestParagraph, examples, onSubmit, onToast }, ref) {
  const ta = useRef<HTMLTextAreaElement>(null);
  const [showNorm, setShowNorm] = useState(false);
  const [norm, setNorm] = useState<string>("");
  const [normBusy, setNormBusy] = useState(false);
  const [showHints, setShowHints] = useState(false);

  useImperativeHandle(ref, () => ({ focus: () => ta.current?.focus() }), []);

  // auto-grow
  useEffect(() => {
    const el = ta.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(460, Math.max(190, el.scrollHeight))}px`;
  }, [text]);

  // debounced "what the model reads" preview
  useEffect(() => {
    if (!showNorm) return;
    if (!normalize || !spokenText.trim() || spokenText.length > maxChars) {
      setNorm(spokenText);
      setNormBusy(false);
      return;
    }
    setNormBusy(true);
    let active = true;
    const id = setTimeout(() => {
      normalizeText(spokenText, language)
        .then((value) => { if (active) setNorm(value); })
        .catch(() => { if (active) setNorm(spokenText); })
        .finally(() => { if (active) setNormBusy(false); });
    }, 380);
    return () => { active = false; clearTimeout(id); };
  }, [spokenText, normalize, maxChars, showNorm, language]);

  const setWithCaret = (value: string, caret: number) => {
    onText(value);
    requestAnimationFrame(() => {
      const el = ta.current;
      if (!el) return;
      el.focus();
      el.setSelectionRange(caret, caret);
    });
  };

  const random = () => {
    if (!examples.length) return;
    let next = text;
    for (let i = 0; i < 6 && next === text; i++) next = examples[Math.floor(Math.random() * examples.length)];
    setWithCaret(next, next.length);
  };

  return (
    <div className="card editor">
      <div className="editor-top">
        <Segmented
          label="اللغة"
          value={language}
          onChange={onLanguage}
          options={[
            { value: "arz", label: "مصري" },
            { value: "en", label: "English" },
          ]}
        />
        <span className="grow" />
        <button className="tool" onClick={random} title="جملة عشوائية">
          <Shuffle size={15} />
          <span className="lbl">جملة عشوائية</span>
        </button>
        <HintsToggle on={showHints} onToggle={() => setShowHints((v) => !v)} />
        <button className="tool" aria-pressed={showNorm} onClick={() => setShowNorm((v) => !v)} title="النص زي ما الموديل هيقراه">
          <Eye size={15} />
          <span className="lbl">النص المقروء</span>
        </button>
        <button className="tool" onClick={() => setWithCaret("", 0)} title="امسح النص" aria-label="امسح النص">
          <Trash2 size={15} />
        </button>
      </div>

      <MarksBar taRef={ta} text={text} onText={onText} onToast={onToast} />

      <div className="textarea-wrap">
        <textarea
          ref={ta}
          className="textarea"
          dir="auto"
          spellCheck={false}
          value={text}
          placeholder="اكتب النص هنا…"
          onChange={(e) => onText(e.target.value)}
          onKeyDown={(e) => {
            if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
              e.preventDefault();
              onSubmit();
            }
          }}
        />
      </div>

      <HintsPanel show={showHints} taRef={ta} text={text} arabic={language === "arz"} />

      <AnimatePresence initial={false}>
        {showNorm && (
          <motion.div
            className="norm-box"
            initial={{ opacity: 0, height: 0, marginTop: 0 }}
            animate={{ opacity: 1, height: "auto", marginTop: 4 }}
            exit={{ opacity: 0, height: 0, marginTop: 0 }}
            transition={{ duration: 0.25 }}
          >
            <div className="section-label">
              <Eye size={13} />
              النص زي ما الموديل هيقراه {normBusy && "…"}
            </div>
            <p dir="auto">{norm || "—"}</p>
          </motion.div>
        )}
      </AnimatePresence>

      <div className="editor-foot">
        <CountRing n={longestParagraph} max={maxChars} />
        <span className="grow" />
        <span className="kbd" style={{ color: "var(--muted)", background: "var(--surface-3)" }} title="ولّد الصوت">
          Ctrl + Enter
        </span>
      </div>
    </div>
  );
});

export default Editor;
