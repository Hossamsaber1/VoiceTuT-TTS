export const DEFAULT_PRONUNCIATION = "ونشغل الـ Tests => ونعمل Testing\nمسببتش => ما سبّبِتش";

export function pronunciationRules(source: string): Map<string, string> {
  const rules = new Map<string, string>();
  for (const raw of source.split(/\r?\n/)) {
    const line = raw.trim();
    if (!line) continue;
    const separator = line.indexOf("=>");
    const term = line.slice(0, separator).trim();
    const reading = line.slice(separator + 2).trim();
    if (separator < 0 || !term || !reading) throw new Error("اكتب كل قاعدة بالشكل ده: النص => النطق");
    rules.set(term, reading);
  }
  return rules;
}

export function applyPronunciation(text: string, rules: Map<string, string>): string {
  if (!rules.size) return text;
  const terms = [...rules.keys()].sort((a, b) => b.length - a.length)
    .map((term) => term.replace(/[.*+?^$(){}|[\]\\]/g, "\\$&"));
  const words = "[\\p{L}\\p{M}\\p{N}_]";
  // case-insensitive like the server's rules; a rule in the exact case of the text wins
  const lower = new Map([...rules].map(([k, v]) => [k.toLowerCase(), v] as [string, string]));
  const pattern = new RegExp("(?<!" + words + ")(?:" + terms.join("|") + ")(?!" + words + ")", "giu");
  return text.replace(pattern, (term) => rules.get(term) ?? lower.get(term.toLowerCase()) ?? term);
}
