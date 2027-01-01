/*
 * The wire format of the bot (see bots/platforms/web/protocol.py, the reference) :
 *   - a text frame is a json message {type, ...} ;
 *   - a binary frame is `u32 BE header length | json header | payload`, in a single frame.
 * Same format in both directions.
 */

// the version of the protocol this front-end speaks (`PROTOCOL_VERSION` of protocol.py, the same) : a bot
// speaking another one makes the page stale
export const PROTOCOL_VERSION = 12;

const FINAL_STATUSES = ["done", "aborted", "superseded", "error", "heard"];
const ABORT_STATUSES = ["aborted", "superseded"];

const encoder = new TextEncoder();
const decoder = new TextDecoder();

function toBytes(payload) {
  if (payload instanceof ArrayBuffer) return new Uint8Array(payload);
  return new Uint8Array(payload.buffer, payload.byteOffset, payload.byteLength);
}

/* A binary frame : the header and its payload (an ArrayBuffer or a typed array). */
export function packFrame(header, payload) {
  const head = encoder.encode(JSON.stringify(header));
  const body = payload ? toBytes(payload) : new Uint8Array(0);
  const out = new Uint8Array(4 + head.length + body.length);
  new DataView(out.buffer).setUint32(0, head.length, false);
  out.set(head, 4);
  out.set(body, 4 + head.length);
  return out.buffer;
}

/* {header, payload} of a binary frame (the payload is a fresh, aligned ArrayBuffer). */
export function unpackFrame(buffer) {
  const size = new DataView(buffer).getUint32(0, false);
  const header = JSON.parse(decoder.decode(new Uint8Array(buffer, 4, size)));
  return { header, payload: buffer.slice(4 + size) };
}

/* The id of an upload : the sha-256 of its content (hex). Needs a secure context. */
export function sha256Hex(buffer) {
  return crypto.subtle.digest("SHA-256", buffer).then((digest) => {
    const bytes = new Uint8Array(digest);
    let hex = "";
    for (let i = 0; i < bytes.length; i++) hex += (bytes[i] < 16 ? "0" : "") + bytes[i].toString(16);
    return hex;
  });
}

/* A client-chosen id (exchanges, refs) : `[A-Za-z0-9_.:-]{1,64}`. */
export function newId(prefix) {
  return (prefix || "c") + Date.now().toString(36) + Math.random().toString(36).slice(2, 8);
}

export function isFinal(status) { return FINAL_STATUSES.includes(status); }
export function isAborted(status) { return ABORT_STATUSES.includes(status); }
