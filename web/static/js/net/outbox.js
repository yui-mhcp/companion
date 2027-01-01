/*
 * The outbox : the inputs typed by this client that the bot has not acknowledged yet.
 *
 * Writing to the assistant must "just work", even when its machine sleeps : an input is kept here
 * from the moment it is typed until the bot tells something about its exchange (a status or a
 * message), and (re)sent each time a session opens. The bot never runs an input twice (a re-sent
 * id of a closed exchange is replayed), so re-sending after a lost connection is safe.
 *
 * The list survives a reload (localStorage), and so do the images it references (IndexedDB) :
 * a message written while the server is off is not lost if the app is closed meanwhile.
 */
import { pref } from "../core/config.js";

const DB_NAME = "outbox", STORE = "blobs";

function openDb() {
  return new Promise((resolve, reject) => {
    if (!window.indexedDB) { reject(new Error("no indexedDB")); return; }
    const request = indexedDB.open(DB_NAME, 1);
    request.onupgradeneeded = () => { request.result.createObjectStore(STORE); };
    request.onsuccess = () => { resolve(request.result); };
    request.onerror = () => { reject(request.error); };
  });
}

function withStore(mode, fn) {
  return openDb().then((db) => {
    return new Promise((resolve, reject) => {
      const tx = db.transaction(STORE, mode), result = fn(tx.objectStore(STORE));
      tx.oncomplete = () => { db.close(); resolve(result && result.result); };
      tx.onerror = () => { db.close(); reject(tx.error); };
    });
  });
}

export class Outbox {
  constructor() {
    this.items = [];              // [{id, text, attachments : [id], files, channel, inner, created}]
    this.blobs = {};              // id -> Blob, the images of the items (memory copy)
    try { this.items = JSON.parse(pref("outbox") || "[]") || []; } catch (e) {}
  }

  save() { pref("outbox", JSON.stringify(this.items)); }

  get(id) { return this.items.find((item) => item.id === id) || null; }

  /* Keep an input (and the blobs of its images : {id : Blob}) until it is acknowledged. */
  add(item, blobs) {
    this.items.push(item);
    this.save();
    Object.keys(blobs || {}).forEach((id) => {
      this.blobs[id] = blobs[id];
      withStore("readwrite", (store) => store.put(blobs[id], id)).catch(() => {});
    });
  }

  /* The input `id` is acknowledged : forget it, and the images no other input uses. */
  remove(id) {
    const item = this.get(id);
    if (!item) return false;
    this.items = this.items.filter((other) => other.id !== id);
    this.save();

    const used = new Set(this.items.flatMap((other) => other.attachments));
    item.attachments.forEach((blobId) => {
      if (used.has(blobId)) return;
      delete this.blobs[blobId];
      withStore("readwrite", (store) => store.delete(blobId)).catch(() => {});
    });
    return true;
  }

  /* The blob of an image of the outbox (memory, else IndexedDB), or null. */
  blob(id) {
    if (this.blobs[id]) return Promise.resolve(this.blobs[id]);
    return withStore("readonly", (store) => store.get(id)).then((blob) => {
      if (blob) this.blobs[id] = blob;
      return blob || null;
    }).catch(() => null);
  }
}

/* Forget the images kept on this device (a logout), whatever happens. */
export function clearBlobs() {
  return new Promise((resolve) => {
    try {
      const request = indexedDB.deleteDatabase(DB_NAME);
      request.onsuccess = request.onerror = request.onblocked = () => { resolve(); };
    } catch (e) { resolve(); }
  });
}
