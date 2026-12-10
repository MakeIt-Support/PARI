/**
 * IndexedDB persistence.
 *
 * Stores, in one small wrapper:
 *   weights      , downloaded ONNX bytes, keyed by model id + hash
 *   tokenizer    , tokenizer JSON, keyed the same way
 *   knowledge    , user-added documents (the extendable part of the knowledge base)
 *   conversations, chat history
 *   settings     , UI + sampling preferences
 */

const DB_NAME = 'pari';
// Version 2 adds the projects store. The upgrade only creates the missing
// store, so cached weights and existing chats are kept.
const DB_VERSION = 2;

export type StoreName = 'weights' | 'tokenizer' | 'knowledge' | 'conversations' | 'settings' | 'projects';

let dbPromise: Promise<IDBDatabase> | null = null;

function openDB(): Promise<IDBDatabase> {
  if (dbPromise) return dbPromise;
  dbPromise = new Promise((resolve, reject) => {
    if (typeof indexedDB === 'undefined') {
      reject(new Error('IndexedDB is not available in this browser.'));
      return;
    }
    const req = indexedDB.open(DB_NAME, DB_VERSION);
    req.onupgradeneeded = () => {
      const db = req.result;
      for (const store of ['weights', 'tokenizer', 'knowledge', 'conversations', 'settings', 'projects'] as StoreName[]) {
        if (!db.objectStoreNames.contains(store)) db.createObjectStore(store);
      }
    };
    // Another tab of this site can hold the previous database version open. The
    // browser then blocks the upgrade with no event, which would stall the whole
    // app on start. Reject instead so the caller can tell the user to reload.
    req.onblocked = () =>
      reject(new Error('Another PARI tab is using browser storage. Close it and reload this page.'));
    req.onsuccess = () => {
      const db = req.result;
      db.onversionchange = () => db.close();
      resolve(db);
    };
    req.onerror = () => reject(req.error ?? new Error('IndexedDB open failed'));
    // Belt and braces: a browser can leave an open request pending forever (a
    // stuck delete, a locked profile). The app must still start, so give up on
    // storage after a few seconds and run this session from memory.
    window.setTimeout(() => reject(new Error('Browser storage did not open in time')), 4000);
  });
  return dbPromise;
}

export async function idbGet<T>(store: StoreName, key: string): Promise<T | undefined> {
  const db = await openDB();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(store, 'readonly');
    const req = tx.objectStore(store).get(key);
    req.onsuccess = () => resolve(req.result as T | undefined);
    req.onerror = () => reject(req.error);
  });
}

export async function idbPut(store: StoreName, key: string, value: unknown): Promise<void> {
  const db = await openDB();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(store, 'readwrite');
    tx.objectStore(store).put(value, key);
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error);
  });
}

export async function idbDelete(store: StoreName, key: string): Promise<void> {
  const db = await openDB();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(store, 'readwrite');
    tx.objectStore(store).delete(key);
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error);
  });
}

export async function idbGetAll<T>(store: StoreName): Promise<T[]> {
  const db = await openDB();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(store, 'readonly');
    const req = tx.objectStore(store).getAll();
    req.onsuccess = () => resolve(req.result as T[]);
    req.onerror = () => reject(req.error);
  });
}

export async function idbClear(store: StoreName): Promise<void> {
  const db = await openDB();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(store, 'readwrite');
    tx.objectStore(store).clear();
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error);
  });
}

/** Rough storage usage, used by the dashboard. */
export async function storageEstimate(): Promise<{ usage: number; quota: number } | null> {
  if (!navigator.storage?.estimate) return null;
  const est = await navigator.storage.estimate();
  return { usage: est.usage ?? 0, quota: est.quota ?? 0 };
}
