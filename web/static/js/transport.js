/*
 * The two contracts of the client :
 *   - the gateway (always up, see web/gateway.py) : GET /status tells whether the GPU machine is
 *     `off` / `booting` / `ready`, POST /wake sends the Wake-on-LAN magic packet. Both answer 401
 *     once the session cookie expires, which sends us back to the login form ;
 *   - the bot (only reachable when that machine is up) : the WS /events, typed in both
 *     directions (see protocol.js).
 *
 * No token here : the reverse proxy authenticates every request and injects the bot's own token
 * server-side, so the only client-side secret is an HttpOnly cookie this script cannot read.
 *
 * A single poller drives the connection : it refreshes /status, opens the socket as soon as the
 * bot answers, and paces itself on the machine state (fast while waking, slow while off) instead
 * of hammering a server that is powered down.
 *
 * A socket may die without its `close` event (the app suspended in the background, the machine
 * asleep, another network) : it still looks open, and takes messages that go nowhere. It is
 * replaced (`reconnect`) when a beat shows that the page was suspended, or when the bot stays
 * silent after a message it must acknowledge (`expect`). A new session starts from the state of
 * the bot (its `hello`) : replacing a socket that was alive only costs a voice answer in progress.
 */
import { packFrame, unpackFrame } from "./protocol.js";

var BEAT = 2000;                // the period of the beat, in ms
var SUSPENDED = 6000;           // two beats further apart : the page did not run in between

export function api(path, opts) {
  return fetch(path, opts || {}).then(function (res) {
    // an expired cookie answers 401 (or redirects to the form) : go log in again rather than
    // silently degrading into an app that cannot do anything
    if (res.status === 401 || res.redirected) {
      location.href = "/login";
      throw new Error("unauthenticated");
    }
    if (!res.ok) throw new Error("HTTP " + res.status);
    return res.status === 204 ? null : res.json();
  });
}

export function Transport(handlers) {
  this.handlers = handlers;     // {onStatus(server, data), onMessage(header, payload), onClose()}
  this.server = "unknown";      // unknown | off | booting | ready   (the GPU machine)
  this.ws = null;
  this.sessionOpen = false;     // the `hello` was received
  this.timer = null;
  this.ignoreUntil = 0;

  this.lastBeat = 0;
  this.suspended = false;       // the page did not run for a while since the socket opened
  this.lastFrame = 0;           // when the bot was last heard
  this.expected = {};           // id -> {since, delay} : the messages the bot must acknowledge
  this.patience = 1;            // grows with each silent socket replaced, until an acknowledgement
}

Transport.prototype.start = function () {
  var self = this;
  this.lastBeat = Date.now();
  setInterval(function () { self.beat(); }, BEAT);
  // back on screen : checked at once, not at the next beat
  document.addEventListener("visibilitychange", function () { self.beat(); });
  this.tick();
};

/*
 * Replace the socket when it can no longer be trusted. A hidden page waits to be shown : its timers
 * may only be slowed down, and nobody reads it.
 */
Transport.prototype.beat = function () {
  var now = Date.now();
  if (now - this.lastBeat >= SUSPENDED) this.suspended = true;
  this.lastBeat = now;
  if (document.hidden || !this.ws) return;
  if (this.suspended) return this.reconnect();
  if (this.isSilent(now)) {
    this.patience *= 2;
    this.reconnect();
  }
};

/* The page was held by a dialog of the browser (`confirm`), not suspended : its socket is fine. */
Transport.prototype.held = function () { this.lastBeat = Date.now(); };

/* Whether the bot said nothing at all for too long after a message it must acknowledge. */
Transport.prototype.isSilent = function (now) {
  var self = this;
  if (!this.isOpen()) return false;
  // still leaving this device (an upload) : the wait starts once it is gone
  if (this.ws.bufferedAmount > 0) this.lastFrame = now;
  return Object.keys(this.expected).some(function (id) {
    var wait = self.expected[id];
    return now - Math.max(wait.since, self.lastFrame) >= wait.delay * self.patience;
  });
};

/* The bot must acknowledge the message `id` just sent (see `settle`), within `delay` ms of silence. */
Transport.prototype.expect = function (id, delay) {
  this.expected[id] = { since: Date.now(), delay: delay };
};

/* The message `id` is acknowledged. */
Transport.prototype.settle = function (id) {
  if (!this.expected[id]) return;
  delete this.expected[id];
  this.patience = 1;
};

/* Forget the socket (closed, or not to be trusted) ; its late events are ignored. */
Transport.prototype.drop = function () {
  var ws = this.ws;
  this.ws = null;
  this.sessionOpen = false;
  this.suspended = false;
  this.expected = {};
  if (ws) { try { ws.close(); } catch (e) {} }
};

/* Replace the socket by a new one, as if it had just been lost. */
Transport.prototype.reconnect = function () {
  this.drop();
  this.handlers.onClose();
  this.schedule(0);
};

Transport.prototype.isOpen = function () {
  return !!this.ws && this.ws.readyState === WebSocket.OPEN && this.sessionOpen;
};

Transport.prototype.pollDelay = function () {
  if (this.server === "ready") return this.sessionOpen ? 30000 : 1500;
  if (this.server === "booting") return 3000;
  return 15000;                 // off : just enough to notice it came back some other way
};

Transport.prototype.schedule = function (delay) {
  var self = this;
  if (this.timer) clearTimeout(this.timer);
  this.timer = setTimeout(function () { self.tick(); }, delay);
};

Transport.prototype.tick = function () {
  var self = this;
  this.refreshStatus().then(function () {
    if (self.server === "ready" && !self.ws) self.connect();
  }).catch(function () {
    // the gateway itself is unreachable : keep the previous state and retry
  }).then(function () {
    self.schedule(self.pollDelay());
  });
};

Transport.prototype.refreshStatus = function () {
  var self = this;
  return api("/status").then(function (data) {
    if (!data || Date.now() < self.ignoreUntil) return;
    // an open, authenticated socket is proof the machine is up : it must win over a probe
    // that timed out, otherwise a transient hiccup would drop us to "server off"
    self.setServer(self.isOpen() ? "ready" : data.state, data);
  });
};

Transport.prototype.setServer = function (server, data) {
  this.server = server;
  this.handlers.onStatus(server, data || null);
};

Transport.prototype.wake = function () {
  var self = this;
  this.setServer("booting");
  var request = api("/wake", { method: "POST" }).then(function (data) {
    if (data && data.state) self.setServer(data.state, data);
    return data;
  });
  this.schedule(0);
  return request;
};

Transport.prototype.connect = function () {
  var self = this;
  var proto = location.protocol === "https:" ? "wss" : "ws";
  var ws = new WebSocket(proto + "://" + location.host + "/events");
  ws.binaryType = "arraybuffer";
  this.ws = ws;
  this.suspended = false;

  // no token frame : the reverse proxy authenticated the handshake with the X-Token header
  ws.onmessage = function (ev) {
    if (self.ws !== ws) return;   // an old socket, already replaced
    self.lastFrame = Date.now();
    var header, payload = null;
    try {
      if (typeof ev.data === "string") {
        header = JSON.parse(ev.data);
      } else {
        var frame = unpackFrame(ev.data);
        header = frame.header; payload = frame.payload;
      }
    } catch (e) {
      return;                   // a malformed frame : nothing sensible to do with it
    }
    if (header.type === "hello") self.sessionOpen = true;
    self.handlers.onMessage(header, payload);
  };
  ws.onclose = function () {
    // the poller owns reconnection : it knows whether the machine is up, booting or gone
    if (self.ws === ws) self.reconnect();
  };
  ws.onerror = function () { try { ws.close(); } catch (e) {} };
};

/* Send a json message ; returns whether the socket could take it. */
Transport.prototype.send = function (message) {
  if (!this.isOpen()) return false;
  this.ws.send(JSON.stringify(message));
  return true;
};

/* Send a binary frame (a header and its payload). */
Transport.prototype.sendFrame = function (header, payload) {
  if (!this.isOpen()) return false;
  this.ws.send(packFrame(header, payload));
  return true;
};

/*
 * The machine is going down : ignore /status for `grace` ms (it keeps answering `ready` for a
 * few seconds), and close the socket explicitly — a half-open socket can linger for minutes,
 * and the poller only reconnects when there is no socket.
 */
Transport.prototype.shutdown = function (grace) {
  this.ignoreUntil = Date.now() + grace;
  this.drop();
  this.server = "off";
  this.schedule(grace);
};
