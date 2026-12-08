import type { SynthRequest } from "./api";
import { concat, decode, encodeWav, mono } from "./audio";
import { studioDb } from "./studio";

export interface EpisodePart {
  id: string;
  text: string;
  draft?: Blob;
  draftCorrected?: boolean;
  approved?: Blob;
  approvedText?: string;
  pauseAfter?: number;
}

export interface Episode {
  id: string;
  name: string;
  parts: EpisodePart[];
}

export interface Course {
  id: string;
  name: string;
  voice: string;
  profile: Omit<SynthRequest, "text">;
  pronunciation: string;
  episodes: Episode[];
}

export async function loadCourses(): Promise<Course[]> {
  const db = await studioDb();
  try {
    return await new Promise((resolve, reject) => {
      const request = db.transaction("takes").objectStore("takes").get("courses");
      request.onsuccess = () => resolve(request.result ?? []);
      request.onerror = () => reject(request.error);
    });
  } finally { db.close(); }
}

export async function saveCourses(courses: Course[]): Promise<void> {
  const db = await studioDb();
  try {
    await new Promise<void>((resolve, reject) => {
      const tx = db.transaction("takes", "readwrite");
      tx.objectStore("takes").put(courses, "courses");
      tx.oncomplete = () => resolve();
      tx.onabort = () => reject(tx.error);
    });
  } finally { db.close(); }
}

export function splitEpisode(script: string, limit: number, preSplit: boolean): string[] {
  const result: string[] = [];
  let text = script.trim();
  const blocks = preSplit
    ? text.split(/^\s*(?:---+|(?:Part|الجزء)\s+\d+[^\n]*)\s*$/gim)
    : [text];
  for (const block of blocks) {
    text = block.trim();
    while (text.length > limit) {
      const window = text.slice(0, limit);
      const paragraph = [...window.matchAll(/\n\s*\n/g)].at(-1);
      const sentence = [...window.matchAll(/[.!؟!?]\s+/g)].at(-1);
      const space = [...window.matchAll(/\s/g)].at(-1);
      const cut = [paragraph, sentence, space]
        .map((match) => match ? match.index! + match[0].length : 0)
        .find((index) => index >= limit * 0.45) ?? limit;
      result.push(text.slice(0, cut).trim());
      text = text.slice(cut).trim();
    }
    if (text) result.push(text);
  }
  return result;
}

export async function exportEpisode(parts: EpisodePart[]): Promise<Blob> {
  if (!parts.length || parts.some((part) => !part.approved || part.approvedText !== part.text)) {
    throw new Error("اعتمد النسخة الحالية من كل المقاطع قبل التصدير.");
  }
  const pieces: Float32Array[] = [];
  let rate = 0;
  for (const [index, part] of parts.entries()) {
    const audio = await decode(await part.approved!.arrayBuffer());
    rate ||= audio.sampleRate;
    if (audio.sampleRate !== rate) throw new Error("معدلات الصوت مختلفة.");
    const pcm = mono(audio);
    let power = 0, active = 0, peak = 0;
    for (const sample of pcm) {
      const value = Math.abs(sample);
      peak = Math.max(peak, value);
      if (value > 0.02) { power += sample * sample; active++; }
    }
    if (!active) throw new Error("فيه مقطع معتمد من غير صوت.");
    const gain = Math.min(1.5, 0.94 / peak, Math.max(0.67, 0.14 / Math.sqrt(power / active)));
    for (let i = 0; i < pcm.length; i++) pcm[i] *= gain;
    pieces.push(pcm);
    if (index < parts.length - 1) {
      const gap = Math.max(0, Math.min(3, part.pauseAfter ?? 0.35));
      pieces.push(new Float32Array(Math.round(rate * gap)));
    }
  }
  return encodeWav(concat(pieces), rate);
}

/** Shorten only internal runs of quiet audio, preserving speech and edge padding. */
export function shortenPauses(samples: Float32Array, rate: number, keepSeconds: number) {
  const frame = Math.max(1, Math.round(rate * 0.01));
  const minimum = Math.round(rate * 0.6);
  const keep = Math.round(rate * keepSeconds / 2);
  const parts: Float32Array[] = [];
  let start = -1, from = 0, count = 0;
  for (let offset = 0; offset <= samples.length; offset += frame) {
    const end = Math.min(offset + frame, samples.length);
    let power = 0, peak = 0;
    for (let i = offset; i < end; i++) {
      const abs = Math.abs(samples[i]);
      power += abs * abs;
      peak = Math.max(peak, abs);
    }
    const quiet = end > offset && peak < 0.012 && power < (end - offset) * 0.003 ** 2;
    if (quiet) {
      if (start < 0) start = offset;
      continue;
    }
    if (start > 0 && offset < samples.length && offset - start >= minimum && offset - start > 2 * keep) {
      parts.push(samples.subarray(from, start + keep));
      from = offset - keep;
      count++;
    }
    start = -1;
  }
  if (!count) return { samples, count };
  parts.push(samples.subarray(from));
  return { samples: concat(parts), count };
}

export async function makePauseDraft(source: Blob, keepSeconds: number) {
  const audio = await decode(await source.arrayBuffer());
  const result = shortenPauses(mono(audio), audio.sampleRate, keepSeconds);
  if (!result.count) return null;
  return { audio: encodeWav(result.samples, audio.sampleRate), count: result.count };
}

// ---------------------------------------------------------------------------- backup
// A backup is one JSON file: the courses with every Blob (audio, reference clips) inlined
// as base64, so it can be moved to another browser or machine and restored as-is.
const BACKUP_FORMAT = "voicetut-courses";
const BACKUP_VERSION = 1;

interface PackedBlob { $blob: string; type: string }

async function blobToBase64(blob: Blob): Promise<string> {
  const bytes = new Uint8Array(await blob.arrayBuffer());
  let binary = "";
  for (let i = 0; i < bytes.length; i += 0x8000) {
    binary += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
  }
  return btoa(binary);
}

function base64ToBlob(data: string, type: string): Blob {
  const binary = atob(data);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
  return new Blob([bytes], { type });
}

async function pack(value: unknown): Promise<unknown> {
  if (value instanceof Blob) return { $blob: await blobToBase64(value), type: value.type } satisfies PackedBlob;
  if (Array.isArray(value)) return Promise.all(value.map(pack));
  if (value && typeof value === "object") {
    const entries = await Promise.all(Object.entries(value).map(async ([k, v]) => [k, await pack(v)] as const));
    return Object.fromEntries(entries);
  }
  return value;
}

function unpack(value: unknown): unknown {
  if (Array.isArray(value)) return value.map(unpack);
  if (value && typeof value === "object") {
    const packed = value as Partial<PackedBlob>;
    if (typeof packed.$blob === "string") return base64ToBlob(packed.$blob, packed.type ?? "");
    return Object.fromEntries(Object.entries(value).map(([k, v]) => [k, unpack(v)]));
  }
  return value;
}

export async function exportBackup(courses: Course[]): Promise<Blob> {
  const body = { format: BACKUP_FORMAT, version: BACKUP_VERSION, saved: new Date().toISOString(), courses: await pack(courses) };
  return new Blob([JSON.stringify(body)], { type: "application/json" });
}

/** Parse a backup file. Courses whose id already exists are given a new id, so nothing is overwritten. */
export async function importBackup(file: Blob, existing: Course[]): Promise<Course[]> {
  let body: { format?: string; version?: number; courses?: unknown };
  try { body = JSON.parse(await file.text()); }
  catch { throw new Error("الملف ده مش نسخة احتياطية صالحة."); }
  if (body.format !== BACKUP_FORMAT || !Array.isArray(body.courses)) throw new Error("الملف ده مش نسخة احتياطية من الكورسات.");
  if ((body.version ?? 0) > BACKUP_VERSION) throw new Error("النسخة الاحتياطية دي من إصدار أحدث من البرنامج.");
  const taken = new Set(existing.map((c) => c.id));
  const restored = (unpack(body.courses) as Course[]).filter((c) => c && typeof c.id === "string" && Array.isArray(c.episodes));
  return restored.map((c) => (taken.has(c.id) ? { ...c, id: crypto.randomUUID(), name: `${c.name} (مستعادة)` } : c));
}
