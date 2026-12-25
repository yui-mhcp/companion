/*
 * The wire format of the bot (see bots/platforms/web/protocol.py, the reference) :
 *   - a text frame is a json message {type, ...} ;
 *   - a binary frame is `u32 BE header length | json header | payload`, in a single frame.
 * Same format in both directions.
 */

// the version of the protocol this front-end speaks (`PROTOCOL_VERSION` of protocol.py, the same) : a bot
// speaking another one makes the page stale
export var PROTOCOL_VERSION = 12;

export var FINAL_STATUSES = ["done", "aborted", "superseded", "error", "heard"];
export var ABORT_STATUSES = ["aborted", "superseded"];

var encoder = new TextEncoder();
var decoder = new TextDecoder();

function toBytes(payload) {
  if (payload instanceof ArrayBuffer) return new Uint8Array(payload);
  return new Uint8Array(payload.buffer, payload.byteOffset, payload.byteLength);
}

/* A binary frame : the header and its payload (an ArrayBuffer or a typed array). */
export function packFrame(header, payload) {
  var head = encoder.encode(JSON.stringify(header));
  var body = payload ? toBytes(payload) : new Uint8Array(0);
  var out = new Uint8Array(4 + head.length + body.length);
  new DataView(out.buffer).setUint32(0, head.length, false);
  out.set(head, 4);
  out.set(body, 4 + head.length);
  return out.buffer;
}

/* {header, payload} of a binary frame (the payload is a fresh, aligned ArrayBuffer). */
export function unpackFrame(buffer) {
  var size = new DataView(buffer).getUint32(0, false);
  var header = JSON.parse(decoder.decode(new Uint8Array(buffer, 4, size)));
  return { header: header, payload: buffer.slice(4 + size) };
}

/* The id of an upload : the sha-256 of its content (hex). Needs a secure context. */
export function sha256Hex(buffer) {
  return crypto.subtle.digest("SHA-256", buffer).then(function (digest) {
    var bytes = new Uint8Array(digest), hex = "";
    for (var i = 0; i < bytes.length; i++) hex += (bytes[i] < 16 ? "0" : "") + bytes[i].toString(16);
    return hex;
  });
}

/* A client-chosen id (exchanges, refs) : `[A-Za-z0-9_.:-]{1,64}`. */
export function newId(prefix) {
  return (prefix || "c") + Date.now().toString(36) + Math.random().toString(36).slice(2, 8);
}

export function isFinal(status) { return FINAL_STATUSES.indexOf(status) !== -1; }
export function isAborted(status) { return ABORT_STATUSES.indexOf(status) !== -1; }
