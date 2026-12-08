// Keeps the working session (text, voice, reference clip, generated takes) across page
// reloads. Small values go to localStorage so the first render already shows them; audio
// goes to IndexedDB, which can hold binary data of any size.

const DB_NAME = "voicetut-session";
const STORE = "kv";

function open(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    const request = indexedDB.open(DB_NAME, 1);
    request.onupgradeneeded = () => request.result.createObjectStore(STORE);
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error);
  });
}

export async function loadValue<T>(key: string): Promise<T | undefined> {
  try {
    const db = await open();
    try {
      return await new Promise<T | undefined>((resolve, reject) => {
        const request = db.transaction(STORE).objectStore(STORE).get(key);
        request.onsuccess = () => resolve(request.result as T | undefined);
        request.onerror = () => reject(request.error);
      });
    } finally {
      db.close();
    }
  } catch {
    return undefined; // private mode / storage disabled: start fresh
  }
}

export async function saveValue(key: string, value: unknown): Promise<void> {
  try {
    const db = await open();
    try {
      await new Promise<void>((resolve, reject) => {
        const tx = db.transaction(STORE, "readwrite");
        if (value === undefined || value === null) tx.objectStore(STORE).delete(key);
        else tx.objectStore(STORE).put(value, key);
        tx.oncomplete = () => resolve();
        tx.onerror = () => reject(tx.error);
      });
    } finally {
      db.close();
    }
  } catch {
    /* quota or storage disabled: the session just won't survive a reload */
  }
}

/** Typed localStorage read with a fallback. */
export function readLocal<T>(key: string, fallback: T, valid: (v: unknown) => boolean = () => true): T {
  try {
    const raw = localStorage.getItem(key);
    if (raw === null) return fallback;
    const value = JSON.parse(raw);
    return valid(value) ? (value as T) : fallback;
  } catch {
    return fallback;
  }
}

export function writeLocal(key: string, value: unknown): void {
  try {
    localStorage.setItem(key, JSON.stringify(value));
  } catch {
    /* storage full or disabled */
  }
}

/** Ask the browser not to evict our data under storage pressure (best effort). */
export function persistStorage(): void {
  void navigator.storage?.persist?.().catch(() => undefined);
}
