import { AnimatePresence, motion } from "framer-motion";
import { Eraser, Highlighter, Type } from "lucide-react";
import { useMemo, type RefObject } from "react";
import { DIACRITICS_RE, MARKS } from "../data";
import { tashkeelHints, type Hint } from "../tashkeelHints";

const LETTER = /[ء-ي]/;
const MARK = /[ً-ْٰ]/;
const SHADDA = "ّ";

type Toast = (kind: "error" | "info" | "ok", text: string) => void;

function setWithCaret(ta: HTMLTextAreaElement | null, onText: (t: string) => void, value: string, caret: number) {
  onText(value);
  requestAnimationFrame(() => {
    if (!ta) return;
    ta.focus();
    ta.setSelectionRange(caret, caret);
  });
}

/** The tashkeel bar: puts a mark on the letter before the caret (vowels replace each other,
 * shadda toggles), or clears marks from the selection / the whole text. */
export function MarksBar({ taRef, text, onText, onToast, disabled }: {
  taRef: RefObject<HTMLTextAreaElement>;
  text: string;
  onText: (t: string) => void;
  onToast?: Toast;
  disabled?: boolean;
}) {
  const applyMark = (mark: string) => {
    const el = taRef.current;
    if (!el) return;
    let pos = el.selectionEnd;
    while (pos < text.length && MARK.test(text[pos])) pos++; // caret inside a cluster -> its end
    let start = pos;
    while (start > 0 && MARK.test(text[start - 1])) start--;
    const base = start - 1;
    if (base < 0 || !LETTER.test(text[base])) {
      onToast?.("info", "حط المؤشر بعد الحرف اللي عايز تشكّله");
      el.focus();
      return;
    }
    const cluster = text.slice(start, pos);
    let shadda = cluster.includes(SHADDA);
    let vowel = [...cluster].find((c) => c !== SHADDA) ?? "";
    if (mark === SHADDA) shadda = !shadda;
    else vowel = vowel === mark ? "" : mark;
    const next = (shadda ? SHADDA : "") + vowel;
    setWithCaret(el, onText, text.slice(0, start) + next + text.slice(pos), start + next.length);
  };

  const stripMarks = () => {
    const el = taRef.current;
    if (!el) return;
    const { selectionStart: s, selectionEnd: e } = el;
    if (s !== e) {
      const mid = text.slice(s, e).replace(DIACRITICS_RE, "");
      setWithCaret(el, onText, text.slice(0, s) + mid + text.slice(e), s + mid.length);
    } else if (MARK.test(text)) {
      setWithCaret(el, onText, text.replace(DIACRITICS_RE, ""), 0);
      onToast?.("ok", "اتشال التشكيل من النص كله");
    }
  };

  return (
    <div className="marks" role="toolbar" aria-label="التشكيل">
      <span className="marks-label">
        <Type size={14} />
        شكّل
      </span>
      {MARKS.map((m) => (
        <motion.button
          key={m.char}
          className="mark"
          whileTap={{ scale: 0.88 }}
          disabled={disabled}
          onMouseDown={(e) => e.preventDefault()}
          onClick={() => applyMark(m.char)}
          aria-label={m.name}
        >
          {"◌" + m.char}
          <span className="tip">{m.name}</span>
        </motion.button>
      ))}
      <span className="marks-sep" />
      <motion.button
        className="mark text"
        whileTap={{ scale: 0.94 }}
        disabled={disabled}
        onMouseDown={(e) => e.preventDefault()}
        onClick={stripMarks}
        title="امسح التشكيل من الجزء المحدد (أو من النص كله)"
      >
        <Eraser size={14} />
        امسح التشكيل
      </motion.button>
    </div>
  );
}

/** Toggle button for the hints panel. */
export function HintsToggle({ on, onToggle }: { on: boolean; onToggle: () => void }) {
  return (
    <button
      className="tool"
      aria-pressed={on}
      onClick={onToggle}
      title="يعلّم على الأفعال اللي ممكن الموديل يقراها غلط من غير تشكيل"
    >
      <Highlighter size={15} />
      <span className="lbl">كلمات محتاجة تشكيل</span>
    </button>
  );
}

/** Words that probably need tashkeel; a click selects the word in the textarea. */
export function HintsPanel({ show, taRef, text, arabic = true }: {
  show: boolean;
  taRef: RefObject<HTMLTextAreaElement>;
  text: string;
  arabic?: boolean;
}) {
  const hints = useMemo(() => (show && arabic ? tashkeelHints(text) : []), [show, arabic, text]);

  const select = (h: Hint) => {
    const el = taRef.current;
    if (!el) return;
    el.focus();
    el.setSelectionRange(h.start, h.start);
    el.blur();
    el.focus(); // re-focusing scrolls the caret into view
    el.setSelectionRange(h.start, h.end);
  };

  return (
    <AnimatePresence initial={false}>
      {show && (
        <motion.div
          className="norm-box hints-box"
          initial={{ opacity: 0, height: 0, marginTop: 0 }}
          animate={{ opacity: 1, height: "auto", marginTop: 4 }}
          exit={{ opacity: 0, height: 0, marginTop: 0 }}
          transition={{ duration: 0.25 }}
        >
          <div className="section-label">
            <Highlighter size={13} />
            {!arabic
              ? "التعليم ده للنص المصري بس"
              : hints.length
                ? `كلمات ممكن تتقري غلط (${hints.length.toLocaleString("en")}): دوس على الكلمة، وشكّلها بشريط التشكيل`
                : "مفيش كلمات محتاجة تشكيل"}
          </div>
          {hints.length > 0 && (
            <div className="hint-chips">
              {hints.map((h) => (
                <button key={h.start} className="hint-chip" onMouseDown={(e) => e.preventDefault()} onClick={() => select(h)}>
                  {h.word}
                </button>
              ))}
            </div>
          )}
        </motion.div>
      )}
    </AnimatePresence>
  );
}
