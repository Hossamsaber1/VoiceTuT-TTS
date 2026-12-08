import { Client, handle_file } from "@gradio/client";

export interface Speaker {
  speaker_id: string;
  speaker_name: string;
  arabic_name: string;
  gender: "male" | "female" | string;
  tags: string[];
  reference_text: string;
  audio_url: string;
}

export interface Info {
  name: string;
  version: string;
  model_version: string;
  device: string;
  mock: boolean;
  sampling_rate: number;
  max_chars: number;
  speakers: Speaker[];
  examples: string[];
  examples_en?: string[];
}

export interface Metrics {
  total: number;
  audio: number;
  rtf: number | null;
  ttfa: number | null;
  chunks: number;
  vram_gb?: number | null;
  files?: string[]; // stream only: server paths of every chunk generated so far
}

export type Language = "arz" | "en";
export type VoiceMode = "speaker" | "clone";

export interface SynthRequest {
  text: string;
  language: Language;
  voiceMode: VoiceMode;
  speaker: string | null;
  refAudio: Blob | null;
  refText: string;
  numStep: number;
  guidance: number;
  speed: number;
  normalize: boolean;
  /** fixed seed for a repeatable take; null = a new take every time */
  seed?: number | null;
  pauseScale?: number;
  /** takes per chunk; the server keeps the one closest to the reference voice */
  takes?: number | null;
}

interface FileOut {
  url?: string;
  path: string;
}

// ZeroGPU: let the huggingface.co page attach the visitor's login to GPU requests, so logged-in
// (e.g. PRO) users spend their own quota instead of the small anonymous one. Same handshake as
// Gradio's own frontend: announce support to the parent page, which answers with the same
// message; @gradio/client then fetches the auth headers from the parent for every queued call.
const ZEROGPU_HANDSHAKE = "supports-zerogpu-headers";
if (typeof window !== "undefined" && window.parent !== window) {
  window.addEventListener("message", (e) => {
    if (e.data === ZEROGPU_HANDSHAKE) (window as unknown as { supports_zerogpu_headers: boolean }).supports_zerogpu_headers = true;
  });
  const host = window.location.hostname;
  if (host.endsWith(".hf.space") || host.includes(".dev.")) {
    const origin = host.includes(".dev.") ? `https://moon-${host.split(".")[1]}.dev.spaces.huggingface.tech` : "https://huggingface.co";
    window.parent.postMessage(ZEROGPU_HANDSHAKE, origin);
  }
}

// Everything is resolved relative to the page, so the app works at "/" and under sub-paths.
const pageBase = new URL(".", window.location.href);
// the Gradio app is served on the same origin/path as the page
const API_ROOT = pageBase.href.replace(/\/$/, "");
export const assetUrl = (p: string) => new URL(p, pageBase).href;

/** URL of a file the server wrote (its output dir is in Gradio's allowed paths). */
const fileUrl = (path: string) => `${API_ROOT}/gradio_api/file=${encodeURI(path)}`;

let clientPromise: Promise<Client> | null = null;

function client(): Promise<Client> {
  if (!clientPromise) {
    clientPromise = Client.connect(API_ROOT, { events: ["data", "status"] }).catch((e) => {
      clientPromise = null;
      throw e;
    });
  }
  return clientPromise;
}

function errorText(e: unknown): string {
  if (!e) return "حصل خطأ غير متوقع";
  if (typeof e === "string") return e;
  const m = (e as { message?: unknown }).message;
  if (typeof m === "string" && /ZeroGPU quota/i.test(m)) {
    return "خلصت حصة الـ GPU المجانية. سجّل دخولك على HuggingFace وافتح الـ Space من صفحته على huggingface.co عشان تستخدم حصتك.";
  }
  if (typeof m === "string" && /input values/i.test(m)) {
    return STALE_PAGE;
  }
  if (typeof m === "string" && m) return m;
  return "حصل خطأ غير متوقع";
}

const SERVER_DOWN = "السيرفر مش شغال أو بيعيد التشغيل. استنى دقيقة وجرّب تاني.";
const NETWORKISH = /fetch|network|connect|ERR_CONNECTION|Connection errored out|Could not resolve app config|Could not get API info/i;

/** The error to show for a failed call. A dropped connection (often the server restarting)
 * comes back with no message or a raw network one: check /healthz and say so plainly. */
async function apiError(e: unknown): Promise<ApiError> {
  if (e instanceof ApiError) return e;
  const text = errorText(e);
  const raw = typeof e === "string" ? e : (e as { message?: unknown } | null)?.message;
  if (text === "حصل خطأ غير متوقع" || (typeof raw === "string" && NETWORKISH.test(raw))) {
    const alive = await fetch(`${API_ROOT}/healthz`, { cache: "no-store", signal: AbortSignal.timeout(3000) })
      .then((r) => r.ok).catch(() => false);
    if (!alive) {
      clientPromise = null; // reconnect once the server is back
      return new ApiError(SERVER_DOWN);
    }
  }
  return new ApiError(text);
}

/** Shown when this tab runs an older build than the server (it sends the old list of inputs). */
export const STALE_PAGE = "الصفحة المفتوحة دي نسخة قديمة من البرنامج. اعمل Refresh للصفحة (Ctrl+F5) وجرّب تاني.";

/** Is a newer build of the web UI being served than the one running in this tab?
 * Compares the bundle named in a fresh index.html with the bundle this page loaded. */
export async function newerBuildAvailable(): Promise<boolean> {
  const mine = document.querySelector<HTMLScriptElement>('script[type="module"][src*="index-"]')?.src;
  if (!mine) return false;                       // dev server: no hashed bundle
  const html = await (await fetch(new URL("./", window.location.href), { cache: "no-store" })).text();
  const served = html.match(/ui\/index-[^"']+\.js/)?.[0];
  return !!served && !mine.endsWith(served);
}

export class ApiError extends Error {}

function payload(r: SynthRequest): unknown[] {
  return [
    r.text,
    r.language,
    r.voiceMode,
    r.voiceMode === "speaker" ? r.speaker ?? "" : "",
    // a File (not a bare Blob): @gradio/client checks `instanceof Buffer` before Blob, which throws in browsers
    r.voiceMode === "clone" && r.refAudio ? handle_file(new File([r.refAudio], "reference.wav", { type: "audio/wav" })) : null,
    r.voiceMode === "clone" ? r.refText : "",
    r.numStep,
    r.guidance,
    r.speed,
    r.normalize,
    r.seed ?? -1,
    r.pauseScale ?? 1,
    r.takes ?? null, // null: the server default (VOICETUT_TAKES)
  ];
}

async function fetchFile(f: FileOut): Promise<ArrayBuffer> {
  const res = await fetch(f.url ?? fileUrl(f.path)).catch(async (e) => { throw await apiError(e); });
  if (!res.ok) throw new ApiError(`تعذّر تحميل الصوت (${res.status})`);
  return res.arrayBuffer();
}

export async function getInfo(): Promise<Info> {
  try {
    const c = await client();
    const r = await c.predict("/info", []);
    return (r.data as unknown[])[0] as Info;
  } catch (e) {
    throw await apiError(e);
  }
}

export async function normalizeText(text: string, language: Language): Promise<string> {
  try {
    const c = await client();
    const r = await c.predict("/normalize", [text, language]);
    return String((r.data as unknown[])[0] ?? "");
  } catch (e) {
    throw await apiError(e);
  }
}

export interface TimedWord {
  text: string;
  start: number;
  end: number;
}

export async function wordTimestamps(audio: Blob, language: Language): Promise<TimedWord[]> {
  try {
    const c = await client();
    const file = handle_file(new File([audio], "timeline.wav", { type: "audio/wav" }));
    const result = await c.predict("/word_timestamps", [file, language]);
    return (result.data as unknown[])[0] as TimedWord[];
  } catch (e) {
    throw await apiError(e);
  }
}

// ---- the server has one generation slot: tell the UI whether a request is queued or running
export type JobState =
  | { phase: "idle" }
  | { phase: "waiting"; position: number | null; eta: number | null; since: number; cancellable: boolean }
  | { phase: "running"; since: number; cancellable: boolean; progress?: JobProgress };

export interface JobProgress {
  /** 0..1, or null when only a step label is known */
  fraction: number | null;
  desc: string | null;
}
let jobState: JobState = { phase: "idle" };
const jobListeners = new Set<(s: JobState) => void>();
let cancelCurrent: (() => void) | null = null;
function setJob(next: JobState) {
  jobState = next;
  jobListeners.forEach((l) => l(next));
}
export function onJobState(listener: (s: JobState) => void): () => void {
  jobListeners.add(listener);
  listener(jobState);
  return () => { jobListeners.delete(listener); };
}
/** Cancel the request that is waiting or generating (not the live stream: that has its own stop). */
export function cancelJob() {
  cancelCurrent?.();
}
const CANCELLED = "اتلغى التوليد.";

type ProgressUnit = { progress: number | null; index: number | null; length: number | null; desc: string | null };
function readProgress(data?: ProgressUnit[]): JobProgress | undefined {
  const p = data?.[0];
  if (!p) return undefined;
  const fraction = p.progress ?? (p.index != null && p.length ? p.index / p.length : null);
  return { fraction: fraction == null ? null : Math.max(0, Math.min(1, fraction)), desc: p.desc || null };
}

function trackStatus(msg: { stage: string; position?: number; eta?: number; progress_data?: ProgressUnit[] }, since: number, cancellable: boolean) {
  if (msg.stage === "pending" && jobState.phase !== "running") {
    setJob({ phase: "waiting", position: msg.position ?? null, eta: msg.eta ?? null, since, cancellable });
  } else if (msg.stage === "generating" || msg.stage === "streaming" || msg.progress_data) {
    const started = jobState.phase === "running" ? jobState.since : Date.now();
    const progress = readProgress(msg.progress_data) ?? (jobState.phase === "running" ? jobState.progress : undefined);
    setJob({ phase: "running", since: started, cancellable, progress });
  }
}

// ---- GET /status (newer servers): what the server is doing, for any client
export interface ServerStatus {
  busy: boolean;
  queue: number;
  job?: {
    stage?: string; chunk?: number; chunks_total?: number; take?: number; takes?: number;
    eta_seconds?: number; audio_seconds_done?: number; started_at?: number;
  } | null;
}
let statusSupported = true;
/** null when this server has no /status (older build) or is unreachable */
export async function serverStatus(): Promise<ServerStatus | null> {
  if (!statusSupported) return null;
  try {
    const res = await fetch(`${API_ROOT}/status`, { cache: "no-store", signal: AbortSignal.timeout(2500) });
    if (res.status === 404) { statusSupported = false; return null; }
    if (!res.ok) return null;
    const body = await res.json() as Record<string, unknown>;
    const queue = Number(body.queue_size ?? body.queue ?? 0) || 0;
    return { busy: !!body.busy, queue, job: (body.job as ServerStatus["job"]) ?? null };
  } catch {
    return null;
  }
}

export async function synthesize(req: SynthRequest): Promise<{ audio: ArrayBuffer; metrics: Metrics }> {
  let out: unknown[] | undefined;
  const since = Date.now();
  let cancelled = false;
  try {
    const c = await client();
    const job = c.submit("/synthesize", payload(req));
    const it = job[Symbol.asyncIterator]();
    let stop = () => {};
    const stopped = new Promise<IteratorReturnResult<undefined>>((resolve) => {
      stop = () => resolve({ done: true, value: undefined });
    });
    cancelCurrent = () => {
      cancelled = true;
      void job.cancel();
      stop();
    };
    setJob({ phase: "waiting", position: null, eta: null, since, cancellable: true });
    for (;;) {
      const step = await Promise.race([it.next(), stopped]);
      if (step.done) break;
      const msg = step.value;
      if (msg.type === "data") {
        out = msg.data as unknown[];
        break;
      }
      if (msg.type === "status") {
        if (msg.stage === "error") throw msg;
        trackStatus(msg, since, true);
        if (msg.stage === "complete" && out) break;
      }
    }
    if (cancelled) throw new ApiError(CANCELLED);
    if (!out) throw new ApiError("السيرفر خلّص من غير ما يرجّع صوت. جرّب تاني.");
  } catch (e) {
    throw await apiError(e);
  } finally {
    cancelCurrent = null;
    setJob({ phase: "idle" });
  }
  const audio = await fetchFile(out[0] as FileOut);
  return { audio, metrics: out[1] as Metrics };
}

/** Yields every audio chunk, in order, as the server finishes it.
 *
 * @gradio/client applies streamed diffs to ONE shared object, so by the time a queued
 * message is read it may already show a later chunk. Each message therefore carries the
 * cumulative `metrics.files` list, and we play whatever we haven't played yet, in order. */
export async function* streamSynth(
  req: SynthRequest,
  signal: AbortSignal,
): AsyncGenerator<{ audio: ArrayBuffer; metrics: Metrics }> {
  const c = await client().catch(async (e) => {
    throw await apiError(e);
  });
  const job = c.submit("/stream", payload(req));
  const it = job[Symbol.asyncIterator]();
  let onAbort = () => {};
  const aborted = new Promise<IteratorReturnResult<undefined>>((resolve) => {
    onAbort = () => {
      void job.cancel();
      resolve({ done: true, value: undefined });
    };
  });
  signal.addEventListener("abort", onAbort, { once: true });
  let played = 0;
  const since = Date.now();
  setJob({ phase: "waiting", position: null, eta: null, since, cancellable: false });
  try {
    while (!signal.aborted) {
      const step = await Promise.race([it.next(), aborted]);
      if (step.done) return;
      const msg = step.value;
      if (msg.type === "data") {
        if (jobState.phase !== "running") setJob({ phase: "running", since: Date.now(), cancellable: false });
        const [file, metrics] = msg.data as [FileOut | null, Metrics];
        const paths = metrics?.files ?? (file ? [file.path] : []);
        while (played < paths.length && !signal.aborted) {
          const path = paths[played++];
          yield { audio: await fetchFile({ path }), metrics: { ...metrics, files: undefined } };
        }
      } else if (msg.type === "status") {
        if (msg.stage === "error") throw await apiError(msg);
        if (msg.stage === "complete") return;
        trackStatus(msg, since, false);
      }
    }
  } finally {
    signal.removeEventListener("abort", onAbort);
    setJob({ phase: "idle" });
  }
}
