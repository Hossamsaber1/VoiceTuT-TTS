import { concat, decode, encodeWav, mono } from "./audio";
import type { TimedWord } from "./api";

export interface StudioTake {
  audio: Blob;
  name: string;
  words?: TimedWord[];
  previous?: Omit<StudioTake, "previous">;
}

export async function studioDb(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    const request = indexedDB.open("voicetut-studio", 1);
    request.onupgradeneeded = () => request.result.createObjectStore("takes");
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error);
  });
}

export async function readTake(): Promise<StudioTake | undefined> {
  const db = await studioDb();
  try {
    return await new Promise((resolve, reject) => {
      const request = db.transaction("takes").objectStore("takes").get("current");
      request.onsuccess = () => resolve(request.result);
      request.onerror = () => reject(request.error);
    });
  } finally {
    db.close();
  }
}

export async function writeTake(take: StudioTake): Promise<void> {
  const db = await studioDb();
  try {
    await new Promise<void>((resolve, reject) => {
      const transaction = db.transaction("takes", "readwrite");
      transaction.objectStore("takes").put(take, "current");
      transaction.oncomplete = () => resolve();
      transaction.onabort = () => reject(transaction.error);
    });
  } finally {
    db.close();
  }
}

export async function replaceAudioRange(source: Blob, start: number, end: number, replacement: ArrayBuffer): Promise<Blob> {
  const original = await decode(await source.arrayBuffer());
  const patch = await decode(replacement);
  if (!Number.isFinite(start) || !Number.isFinite(end) || start < 0 || end <= start || end > original.duration) {
    throw new Error("اختار بداية ونهاية جوّه التسجيل.");
  }
  const sr = original.sampleRate;
  const samples = mono(original);
  const insert = mono(patch);
  if (patch.sampleRate !== sr || !insert.length) throw new Error("تعذّر تجهيز صوت التصحيح.");
  // TTS commonly adds quiet padding, which would leave a gap inside a sentence.
  const threshold = 0.008;
  const audibleStart = insert.findIndex((sample) => Math.abs(sample) > threshold);
  if (audibleStart < 0) throw new Error("التصحيح طلع من غير صوت.");
  let audibleEnd = insert.length - 1;
  while (Math.abs(insert[audibleEnd]) <= threshold) audibleEnd--;
  const margin = Math.round(sr * 0.02);
  const clip = insert.slice(Math.max(0, audibleStart - margin), audibleEnd + margin + 1);
  const left = samples.subarray(0, Math.round(start * sr));
  const right = samples.subarray(Math.round(end * sr));
  const fade = Math.min(Math.round(sr * 0.008), Math.floor(clip.length / 2));
  for (let i = 0; i < fade; i++) {
    const weight = i / fade;
    clip[i] *= weight;
    clip[clip.length - i - 1] *= weight;
  }
  // De-click the old cut edges without blending any of the removed word back in.
  for (let i = 0; i < Math.min(fade, left.length); i++) left[left.length - 1 - i] *= i / fade;
  for (let i = 0; i < Math.min(fade, right.length); i++) right[i] *= i / fade;
  return encodeWav(concat([left, clip, right]), sr);
}
