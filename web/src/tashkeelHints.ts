// Finds Egyptian-Arabic words the model may misread because they carry no tashkeel.
// The usual cause is a verb whose form is invisible without marks: بنشغل (بِنْشَغّل) vs a
// plain form-I reading, ننزل (نْنَزّل), رفعنا (رَفَعْنا), مسببتش (مَسَبِّبِتْش).
// These are word-shape rules, not a word list: they flag likely verbs for the writer to mark
// with the tashkeel bar. A few very common words that are always read right are skipped.

export interface Hint {
  start: number;
  end: number;
  word: string;
}

const MARKS = /[ً-ْٰ]/;
const WORD = /[ء-يً-ْٰ]+/g;
/** a long vowel inside a stem usually pins the reading down (نشوف، بيدير، بيعتمد) */
const LONG = /[اويىآ]/;
const SUFFIX = "(?:ها|هم|ه|نا|ني|ك|كم|لي|له|لها|لهم|لنا|لك)?";
// optional tense marker (ب ه ح) + person prefix (ن ي ت أ) + bare 3-4 letter stem + object suffix
const IMPERFECT = new RegExp(`^[بهح]?[نيتأ]([\\u0621-\\u064A]{3,4}?)${SUFFIX}$`);
// past tense with "we" (رفعنا، حولنا، جهزناها، اتأكدنا)
const PAST_WE = new RegExp(`^(?:ات)?([\\u0621-\\u064A]{3,4})نا${SUFFIX}$`);
// negation م...ش (مسببتش، مشتغلتش)
const NEGATED = /^م([ء-ي]{3,6})ش$/;

const COMMON = new Set([
  "يعني", "يبقى", "تاني", "تانية", "تبع", "عندنا", "علينا", "لينا", "بينا", "معانا", "إحنا", "احنا",
  "أكتر", "اكتر", "أقل", "أهم", "أحسن", "أصلا", "تقريبا", "بتاعنا", "بتاعتنا", "منها", "منهم", "فيها",
  "بيها", "بيهم", "نفسه", "نفسها", "إنه", "إنها", "إننا", "انه", "انها", "اننا", "ليه", "إيه", "ايه",
  "كمان", "بردو", "برضه", "مفيش", "مش", "مافيش", "تمام", "دلوقتي", "النهارده", "بكره", "أنا", "انا",
  "كنا", "إنت", "انت", "هنا", "هناك", "يمكن", "بسرعة", "بنفس", "بكل", "بشكل", "بعض", "حتى", "زينا",
]);

/** strip a leading و/ف/ل conjunction when what's left is still a word */
function core(w: string): string {
  return /^[وفل]/.test(w) && w.length > 4 ? w.slice(1) : w;
}

export function isLikelyMisread(word: string): boolean {
  if (MARKS.test(word) || word.length < 4) return false;
  if (COMMON.has(word)) return false;
  const w = core(word);
  if (COMMON.has(w) || w.startsWith("ال") || w.endsWith("ة")) return false;
  for (const re of [IMPERFECT, PAST_WE, NEGATED]) {
    const m = re.exec(w);
    if (!m) continue;
    const stem = m[1];
    // first and last stem letters are consonants or verb endings (يوقف، أخلي، نستنى); a long
    // vowel in between settles the reading, and so does an alef anywhere
    if (LONG.test(stem.slice(1, -1)) || stem.includes("ا")) continue;
    return true;
  }
  return false;
}

/** Spans of words in `text` that probably need tashkeel, in reading order. */
export function tashkeelHints(text: string): Hint[] {
  const out: Hint[] = [];
  for (const m of text.matchAll(WORD)) {
    if (isLikelyMisread(m[0])) out.push({ start: m.index!, end: m.index! + m[0].length, word: m[0] });
  }
  return out;
}
