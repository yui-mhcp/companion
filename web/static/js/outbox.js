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

var DB_NAME = "outbox", STORE = "blobs";

function openDb() {
  return new Promise(function (resolve, reject) {
    if (!window.indexedDB) { reject(new Error("no indexedDB")); return; }
    var request = indexedDB.open(DB_NAME, 1);
    request.onupgradeneeded = function () { request.result.createObjectStore(STORE); };
    request.onsuccess = function () { resolve(request.result); };
    request.onerror = function () { reject(request.error); };
  });
}

function withStore(mode, fn) {
  return openDb().then(function (db) {
    return new Promise(function (resolve, reject) {
      var tx = db.transaction(STORE, mode), result = fn(tx.objectStore(STORE));
      tx.oncomplete = function () { db.close(); resolve(result && result.result); };
      tx.onerror = function () { db.close(); reject(tx.error); };
    });
  });
}

export function Outbox(prefix) {
  this.key = prefix + "-outbox";
  this.items = [];              // [{id, text, attachments : [id], created}]
  this.blobs = {};              // id -> Blob, the images of the items (memory copy)
  try {
    this.items = JSON.parse(localStorage.getItem(this.key) || "[]") || [];
  } catch (e) {
    this.items = [];
  }
}

Outbox.prototype.save = function () {
  try { localStorage.setItem(this.key, JSON.stringify(this.items)); } catch (e) {}
};

Outbox.prototype.get = function (id) {
  for (var i = 0; i < this.items.length; i++) if (this.items[i].id === id) return this.items[i];
  return null;
};

/* Keep an input (and the blobs of its images : {id : Blob}) until it is acknowledged. */
Outbox.prototype.add = function (item, blobs) {
  var self = this;
  this.items.push(item);
  this.save();
  Object.keys(blobs || {}).forEach(function (id) {
    self.blobs[id] = blobs[id];
    withStore("readwrite", function (store) { return store.put(blobs[id], id); }).catch(function () {});
  });
};

/* The input `id` is acknowledged : forget it, and the images no other input uses. */
Outbox.prototype.remove = function (id) {
  var item = this.get(id);
  if (!item) return false;
  this.items = this.items.filter(function (other) { return other.id !== id; });
  this.save();

  var self = this, used = {};
  this.items.forEach(function (other) { other.attachments.forEach(function (a) { used[a] = true; }); });
  item.attachments.forEach(function (blobId) {
    if (used[blobId]) return;
    delete self.blobs[blobId];
    withStore("readwrite", function (store) { return store.delete(blobId); }).catch(function () {});
  });
  return true;
};

/* The blob of an image of the outbox (memory, else IndexedDB), or null. */
Outbox.prototype.blob = function (id) {
  var self = this;
  if (this.blobs[id]) return Promise.resolve(this.blobs[id]);
  return withStore("readonly", function (store) { return store.get(id); }).then(function (blob) {
    if (blob) self.blobs[id] = blob;
    return blob || null;
  }).catch(function () { return null; });
};
