/*
 * The client : the wiring of the views and the modules, the messages of the bot, and `render()`,
 * the single place where the state (state.js) becomes UI — with a dozen states spread over the
 * header, the thread and two docks, updating them at each transition site is how they end up
 * contradicting each other.
 *
 * Two modes share the thread : the text (the composer, the default) and the voice (voice.js). Every
 * decision is taken on typed messages (see protocol.js) : the statuses of the exchanges, the states
 * of the models and the capabilities. The texts (i18n.js) are display only.
 *
 * A text input goes through the outbox (outbox.js) : it is shown at once, sent as soon as a
 * session is open (the machine is woken up if needed), and kept until the bot acknowledges it — a
 * socket that stays silent after it is replaced, and the input sent again (transport.js).
 *
 * The header names the conversation on screen : the DM (the assistant), a room, a workshop. With a
 * room, its title opens the list of the conversations (views/channels.js) : the DM, the rooms, their
 * workshops.
 *
 * An inner conversation (a workshop opened by the assistant, views/inner.js) is a thread of its own,
 * entered from the card of its call, from the bar of its channel while the channel waits for it, or
 * from the list of the conversations : the header names it (its channel and status under it, the way
 * back before it), the decision it waits for from the user (open it, approve its delivery or ask for
 * changes) sits above its composer, the others in the menu of the header (approve it without waiting,
 * interrupt it, abandon it), confirmed by a sheet (views/sheet.js) when they need it — a delivery with
 * something to review is decided in the review panel (views/review.js, its texts editable) —, its
 * composer writes in it.
 */
import { PROTOCOL_VERSION, newId, isAborted, isFinal } from "./protocol.js";
import { Transport } from "./transport.js";
import {
  state, reduce, addLocalExchange, addNotice, hasCapability, modelsWith, canLoad, exchangeOf, userMessageOf,
  saveMirror, loadMirror, DM, inThread, selectChannel, findExchange, currentRoom, channelKeys, roomOf, isUnread,
  innerKey, keyParts, wireOf, currentInner, isAmong, isVisible, innerDecision,
  currentDisplay, showDisplay
} from "./state.js";
import { Player } from "./audio.js";
import { Outbox } from "./outbox.js";
import { errorText } from "./errors.js";
import { label, listText, t } from "./i18n.js";
import { Requests } from "./requests.js";
import { Panel } from "./panels.js";
import { Attachments, fileOf, uploadHeader } from "./attachments.js";
import { TEXT, VOICE, Voice, voiceActive, voiceReady } from "./voice.js";
import { ChatView } from "./views/chat.js";
import { Composer } from "./views/composer.js";
import { Menu } from "./views/menu.js";
import { AdminView } from "./views/admin.js";
import { RoomsView } from "./views/rooms.js";
import { AccountsView } from "./views/accounts.js";
import { MemoryView } from "./views/memory.js";
import { Sheet } from "./views/sheet.js";
import { ReviewView } from "./views/review.js";
import { ChannelList } from "./views/channels.js";
import { LiveView } from "./views/live.js";
import {
  ACTIVE_INNER, innerTitle, innerLabel, innerRef, statusLabel, statusKind, isLive, liveInnerOf, innerActions,
  actionButton, journalEntries, endText, resumeText, toolLabel, membersText, activityText, agentName
} from "./views/inner.js";

var CFG = window.APP_CONFIG || {};
var NAME = CFG.name || "Assistant";
var ICON = CFG.icon || "/static/icon.svg";
var PREFIX = CFG.storage_prefix || "app";
// served by the bot itself to the only user of its machine (web/local.py) : no login, no room, no power-off
var LOCAL = !!CFG.local;

var FONT_SCALES = [0.85, 1, 1.15, 1.3, 1.5];
var SHUTDOWN_GRACE = 15000;     // ignore /status while the machine actually goes down
// the silence of the bot after an input before its socket is replaced (with files : their upload may still be on its way)
var ACK_DELAY = 10000, UPLOAD_ACK_DELAY = 60000;
// the bot closes the sessions before powering off (final summary, memory cards) : up to its own
// bound (10 min), then the machine goes down — past this delay, we stop waiting for its answer
var CLOSING_TIMEOUT = 11 * 60 * 1000;
var PENDING_TIMEOUT = 120000;   // a control whose effect never shows is forgotten after this
var READ_TIMEOUT = 60000;       // a read of the memory (from the disk of the bot)
var ROOM_TIMEOUT = 30000;       // a change of a room
// a change of status of a line (retract, share) or the unlock of a room may first load the language model (minutes)
var LOADING_TIMEOUT = 15 * 60 * 1000;
var STATUS_ACTIONS = ["retract", "share"];
var FILES_CACHE = "files-v1";   // the cache of the files of the thread (`FILES` of sw.js)

// ── DOM ────────────────────────────────────────────────────────────────────────────────
var $ = function (id) { return document.getElementById(id); };
var statusEl = $("status"), statusText = $("status-text"), banner = $("banner");
var composerEl = $("composer"), voiceEl = $("voice");
var jumpBtn = $("jump-btn"), lightbox = $("lightbox"), lightboxClose = $("lightbox-close");
var roomBar = $("roombar"), switcher = $("switcher"), backBtn = $("back-btn"), titleEl = $("channel-title");
var badgeEl = $("switcher-badge"), avatarEl = $("brand-avatar"), menuInner = $("menu-inner");
var sheet = new Sheet();
var appEl = document.querySelector(".app");

var player = new Player(render);
var outbox = new Outbox(PREFIX);
var attachments = new Attachments(render);

var shuttingDown = false;
var closing = null;             // the shutdown asked, while the bot closes the sessions : {ref, timer}
var wakeRequested = false;      // a wake-up was asked since the server was last seen up
var sent = { uploads: {}, inputs: {} };     // the uploads and the outbox inputs sent during the current session
var flushing = Promise.resolve();
var mirrorTimer = null;

function pref(key, value) {
  try {
    if (value === undefined) return localStorage.getItem(PREFIX + "-" + key);
    if (value === null) localStorage.removeItem(PREFIX + "-" + key);
    else localStorage.setItem(PREFIX + "-" + key, value);
  } catch (e) {}
  return null;
}

// whether the user manages the accounts (an admin of the gateway, which answers while the bot sleeps)
var gatewayAdmin = false;
// whether the user folded the column of what a tool shows (views/live.js)
var liveClosed = pref("live") === "closed";

var transport = new Transport({
  onStatus: function (server, data) {
    if (shuttingDown && server !== "off") return;
    if (data && typeof data.can_wake === "boolean") state.canWake = data.can_wake;
    if (data && typeof data.is_admin === "boolean") {
      gatewayAdmin = data.is_admin;
      if (!gatewayAdmin) accountsPanel.close();
    }
    state.server = server;
    if (server !== "ready") state.session = null;
    if (server === "ready") wakeRequested = false;
    // a message is waiting : the machine is woken up for it
    if (server === "off" && outbox.items.length) ensureServer();
    render();
  },
  onMessage: onMessage,
  onClose: function () {
    requests.failAll("disconnected");
    // the machine went down while it was closing the sessions : it is shutting down
    if (closing) return goDown();
    state.session = null;
    if (state.recording) voice.cancelRecording();
    render();
  }
});
var requests = new Requests(transport);

// the dialogs of the browser stop the page while they are read : the transport must not take it for a suspension
["confirm", "prompt"].forEach(function (name) {
  var ask = window[name];
  window[name] = function () {
    try { return ask.apply(window, arguments); } finally { transport.held(); }
  };
});

var chat = new ChatView($("thread"), $("convo"), {
  name: NAME,
  icon: ICON,
  hint: hint,
  announcer: $("announcer"),
  onRetry: retry,
  onImage: openImage,
  onScroll: function (atBottom) { jumpBtn.hidden = atBottom; },
  display: function () { var view = currentDisplay(); return view ? view.key : null; },
  onDisplay: function (key) { showDisplay(key); live.open(key); },
  inner: innerView,
  workshop: workshopView,
  onInner: function (name) { switchChannel(innerKey(keyParts(state.channel).channel, name)); },
  onInnerAction: function (name, entry) {
    var inner = state.innerConversations[innerKey(keyParts(state.channel).channel, name)];
    if (inner) innerAction(inner, entry);
  },
  onBack: function () { switchChannel(keyParts(state.channel).channel); },
  onResume: resumeWorkshop
});

var channelList = new ChannelList($("channel-list"), switcher, {
  icon: ICON,
  onSelect: function (key) { switchChannel(key); },
  onManage: openRooms
});
backBtn.addEventListener("click", function () {
  var inner = currentInner();
  if (inner) switchChannel(inner.channel);
});

var composer = new Composer({
  form: composerEl, input: $("input"), attachBtn: $("attach-btn"), fileInput: $("file-input"),
  micBtn: $("mic-btn"), sendBtn: $("send-btn"), attachments: $("draft-images")
}, {
  onSend: function (text) { return sendText(text); },
  onStop: stopAnswer,
  onFiles: function (files) { attachments.add(files); },
  onRemove: function (id) { attachments.remove(id); },
  onVoice: function () { voice.enter(!!roomChannel()); },
  onDraft: function (text) { pref("draft", text || null); },
  onInput: render
});

var voice = new Voice({
  pad: $("ptt"), label: $("ptt-label"), cameraBtn: $("camera-btn"), cameraWrap: $("camera"),
  cameraVideo: $("camera-video"), keyboardBtn: $("keyboard-btn")
}, {
  transport: transport,
  player: player,
  sent: sent,
  control: control,
  wakeServer: wakeServer,
  render: render,
  pref: pref,
  currentExchange: currentExchange,
  stopping: function () { return closing ? "closing" : shuttingDown ? "down" : null; },
  onKeyboard: function () { composer.focus(); }
});

var menu = new Menu($("menu-btn"), $("menu"), {
  newSession: newSession,
  theme: toggleTheme,
  fontDown: function () { stepFont(-1); },
  fontUp: function () { stepFont(1); },
  wake: function () { wakeServer(false); },
  voice: function () { if (voiceReady()) voice.release(); else voice.load(); },
  shutdown: shutdownServer,
  admin: openAdmin,
  rooms: openRooms,
  accounts: openAccounts,
  memory: openMemory,
  lock: toggleLock,
  pause: pauseAgent,
  logout: logout
});

// ── Panels ─────────────────────────────────────────────────────────────────────────────
var adminPanel = new Panel("admin", "#memory", appEl, $("menu-btn"));
var roomsPanel = new Panel("rooms", "#rooms", appEl, $("menu-btn"));
var memoryPanel = new Panel("memory", "#room-memory", appEl, $("menu-btn"));
var accountsPanel = new Panel("accounts", "#accounts", appEl, $("menu-btn"));
var reviewPanel = new Panel("review", "#review", appEl, null);

var adminView = new AdminView($("admin"), {
  body: $("admin-body"), filter: $("admin-filter"), close: $("admin-close"), refresh: $("admin-refresh"),
  status: $("admin-status"), tabs: Array.prototype.slice.call(document.querySelectorAll("#admin [data-tab]"))
}, {
  request: function (action, params) {
    return requests.send("admin", action, params, STATUS_ACTIONS.indexOf(action) !== -1 ? LOADING_TIMEOUT : READ_TIMEOUT);
  },
  connection: function () {
    if (transport.isOpen()) return "open";
    return state.server === "off" || state.server === "booting" ? state.server : "connecting";
  },
  llmReady: function () { return state.models.llm === "ready"; },
  onWake: function () { wakeServer(false); },
  onOpen: adminPanel.onOpen,
  onClose: adminPanel.onClose
});
adminPanel.bind(adminView);

var roomsView = new RoomsView($("rooms"), {
  body: $("rooms-body"), close: $("rooms-close"), status: $("rooms-status")
}, {
  request: function (action, params) { return requests.send("room", action, params, ROOM_TIMEOUT); },
  rooms: function () { return state.rooms; },
  users: function () { return state.users; },
  me: function () { return state.session ? state.session.userId : null; },
  connected: function () { return transport.isOpen(); },
  onUnlock: function (id) { setLock(id, false); },
  onLock: function (id) { setLock(id, true); },
  onOpenRoom: function (id) { roomsPanel.close(); switchChannel(id); },
  onOpen: roomsPanel.onOpen,
  onClose: roomsPanel.onClose
});
roomsPanel.bind(roomsView);

var accountsView = new AccountsView($("accounts"), {
  body: $("accounts-body"), close: $("accounts-close"), refresh: $("accounts-refresh"), status: $("accounts-status")
}, {
  persons: function () {
    return requests.send("accounts", "persons", {}, READ_TIMEOUT).then(function (data) { return data.persons; });
  },
  connected: function () { return transport.isOpen(); },
  sheet: sheet,
  onOpen: accountsPanel.onOpen,
  onClose: accountsPanel.onClose
});
accountsPanel.bind(accountsView);

var memoryView = new MemoryView($("memory"), {
  body: $("memory-body"), close: $("memory-close"), refresh: $("memory-refresh"), status: $("memory-status"),
  title: $("memory-title")
}, {
  name: NAME,
  request: function (channel) { return requests.send("memory", null, { channel: channel }, READ_TIMEOUT); },
  room: function (id) { return roomOf(id); },
  connected: function () { return transport.isOpen(); },
  onOpen: memoryPanel.onOpen,
  onClose: memoryPanel.onClose
});
memoryPanel.bind(memoryView);

var reviewView = new ReviewView($("review"), {
  body: $("review-body"), foot: $("review-foot"), close: $("review-close"), refresh: $("review-refresh"),
  status: $("review-status"), title: $("review-title")
}, {
  inner: function (key) { return state.innerConversations[key] || null; },
  request: function (inner) { return requests.send("inner", "review", innerParams(inner), READ_TIMEOUT); },
  decide: function (inner, action, params) {
    return requests.send("inner", action, Object.assign(innerParams(inner), params), LOADING_TIMEOUT);
  },
  onImage: openImage,
  connected: function () { return transport.isOpen(); },
  onOpen: reviewPanel.onOpen,
  onClose: reviewPanel.onClose
});
reviewPanel.bind(reviewView);

var live = new LiveView({
  root: $("live"), bar: $("live-bar"), close: $("live-close"), title: $("live-title"), summary: $("live-summary"), body: $("live-body"),
  foot: $("live-foot"), container: $("stage")
}, {
  closed: function () { return liveClosed; },
  setClosed: function (closed) {
    liveClosed = closed;
    pref("live", closed ? "closed" : null);
  },
  onImage: openImage,
  onAction: function (entry) { if (currentInner()) innerAction(currentInner(), entry); },
  onClose: function () {
    showDisplay(null);
    composer.focus();
    render();
  },
  onLayout: render,
  announce: function (text) { $("announcer").textContent = text; }
});

function isAdmin() { return !!(state.session ? state.session.isAdmin : state.known.isAdmin); }

function openAdmin() {
  // while the server sleeps, the last session tells : the panel offers to wake it up
  if (isAdmin()) adminView.open();
}

function openRooms() {
  if (isAdmin()) roomsView.open();
}

function openAccounts() {
  if (gatewayAdmin) accountsView.open();
}

function openMemory() {
  var room = currentRoom();
  if (room && state.session) memoryView.open(room.id);
}

// ── Derived state ──────────────────────────────────────────────────────────────────────
function loadingModel() {
  var loading = modelsWith("loading");
  return loading.length ? loading[0] : null;
}

/* Our last exchange while it is not over (waiting, thinking or answering). */
function currentExchange() {
  var exchange = state.current ? exchangeOf(state.current) : null;
  return exchange && !exchange.restored && !isFinal(exchange.status) ? exchange : null;
}

/* The text of an empty thread (the thread of a workshop is never empty : its head tells it). */
function hint() {
  var room = currentRoom();
  if (room) return t("thread.hint_room", { name: room.name });
  if (!state.dm) return t("thread.no_room");
  if (state.mode === VOICE) {
    return t(voiceReady() ? "thread.hint_voice" : "thread.hint_voice_loading");
  }
  return t("thread.hint");
}

/* The room of a message to send : the room on screen (or the room of the inner conversation on screen), null in the DM. */
function roomChannel() { return wireOf(state.channel).channel; }

/* Whether the inner conversation `inner` takes the inputs of the user : active, and the user one of its speakers. */
function innerOpen(inner) {
  return ACTIVE_INNER.indexOf(inner.status) !== -1 && isAmong(inner.speakers);
}

/* Whether the channel on screen takes no input : a locked room, an inner conversation closed to the user, or no channel
   at all. */
function channelClosed() {
  var inner = currentInner(), room = currentRoom();
  if (inner) return !innerOpen(inner) || (room ? room.locked : !state.dm);
  if (room) return room.locked;
  return !state.dm;
}

// ── Render ─────────────────────────────────────────────────────────────────────────────
function setStatus(text, kind) {
  if (statusText.textContent !== text) statusText.textContent = text;
  statusEl.setAttribute("data-state", kind);
}

function renderStatus() {
  if (shuttingDown) return setStatus(t("status.shutting_down"), "off");
  if (closing) return setStatus(t("status.closing"), "loading");
  if (state.server === "unknown") return setStatus(t("status.connecting"), "loading");
  if (state.server === "off") return setStatus(t(outbox.items.length ? "status.off_waiting" : "status.off"), "off");
  if (state.server === "booting") return setStatus(t("status.booting"), "loading");
  if (!state.session) return setStatus(t("status.connecting"), "loading");

  var loading = loadingModel(), pending = state.pending ? state.pending.action : null;
  if (pending === "release") setStatus(t("status.releasing"), "loading");
  else if (loading) setStatus(label("status", "loading_" + loading, t("status.loading")), "loading");
  else if (pending === "load") setStatus(t("status.starting"), "loading");
  else if (modelsWith("error").length) setStatus(t("status.model_failed"), "error");
  else if (currentInner()) setStatus(innerStatusText(currentInner()), INNER_STATES[statusKind(currentInner().status)] || "ready");
  else if (voiceReady()) setStatus(t("status.voice_ready"), "ready");
  else if (hasCapability(TEXT)) setStatus(t("status.online"), "ready");
  else setStatus(t("status.idle"), "idle");
}

/* The state line of a workshop on screen : its channel and its status (« Totoro · to approve », « # choir · in progress »). */
var INNER_STATES = { warn: "warn", danger: "error", ok: "ready" };

function innerStatusText(inner) {
  var room = roomOf(inner.channel);
  return (room ? "# " + room.name : NAME) + " · " + statusLabel(inner.status);
}

function renderBanner() {
  var text = null, action = null;
  if (state.stale) { text = t("banner.stale"); action = t("banner.reload"); }
  else if (!window.isSecureContext) text = t("banner.insecure");

  banner.hidden = !text;
  if (!text || banner.dataset.text === text) return;
  banner.dataset.text = text;
  banner.textContent = text;
  if (action) {
    var button = document.createElement("button");
    button.type = "button";
    button.className = "chip";
    button.textContent = action;
    button.addEventListener("click", function () { location.reload(); });
    banner.appendChild(button);
  }
}

function renderComposer() {
  var running = currentExchange(), room = currentRoom(), closed = channelClosed(), inner = currentInner();
  var placeholder = inner ? innerPlaceholder(inner, closed)
    : room ? (closed ? t("composer.placeholder_locked") : t("composer.placeholder_room", { name: room.name }))
    : t(closed ? "composer.placeholder_no_room" : "composer.placeholder");
  composer.render({
    placeholder: placeholder,
    stop: !!(running && running.modality === TEXT),
    canSend: !closed && !shuttingDown && !closing && !state.preparing && !!(composer.text().trim() || state.draft.length),
    canAttach: !closed && !shuttingDown && attachments.canAdd() && !!window.isSecureContext,
    showMic: !room && !inner && !closed && (voiceReady() || canLoad(VOICE)),
    micBusy: !!(state.pending && state.pending.action === "load")
  });
}

/* What a tool shows beside the thread on screen : a call of the assistant (closable), else the workshop on screen — with the
   decision the workshop waits for from the user. */
function renderLive() {
  var inner = currentInner(), view = currentDisplay();
  view = view ? Object.assign({ closable: true }, view) : inner ? { key: inner.key, display: inner.display } : null;
  live.render(view, inner ? innerActions(inner).primary : [], inner ? decisionText(inner) : "");
}

/* The state of the room on screen, above the composer : locked, being unlocked, the machine asleep — or the workshop its
   conversation waits for (the way into it) ; in a workshop, the decision it waits for from the user (unless the column of what it shows carries it). */
function renderRoomBar() {
  var inner = currentInner(), room = currentRoom(), text = null, actions = [], attention = false, open = null;
  if (inner) {
    if (!live.isPane()) actions = innerActions(inner).primary;
    if (actions.length) {
      text = decisionText(inner);
      attention = true;
    }
  } else if (!room && !state.dm && !state.rooms.length) text = t("thread.no_room");
  else if (room && room.unlocking) text = t("roombar.unlocking");
  else if (room && room.locked) {
    if (state.server !== "ready") text = t("roombar.asleep");
    else text = t(isAdmin() ? "roombar.locked_admin" : "roombar.locked");
  } else if ((open = liveInnerOf(state.channel))) {
    text = liveText(open);
    attention = !!innerDecision(open);
    actions = [{ label: t("inner.enter"), primary: attention, enter: true }];
  }
  roomBar.hidden = !text;
  roomBar.classList.toggle("is-busy", !!(room && room.unlocking && !inner));
  roomBar.classList.toggle("roombar--attention", attention);
  var sig = [text, inner ? inner.key : open ? open.key : ""].concat(actions.map(function (entry) { return entry.label; })).join("|");
  if (!text || roomBar.dataset.sig === sig) return;
  roomBar.dataset.sig = sig;
  roomBar.textContent = "";
  var label = document.createElement("span");
  label.className = "roombar__text";
  label.setAttribute("role", "status");
  label.textContent = text;
  roomBar.appendChild(label);
  var target = inner || open;
  actions.forEach(function (entry) {
    roomBar.appendChild(actionButton(entry, function () {
      if (entry.enter) switchChannel(target.key);
      else innerAction(target, entry);
    }));
  });
}

/* What the bar of a workshop on screen says of the decision it waits for from the user. */
function decisionText(inner) {
  if (innerDecision(inner) === "open") return t("inner.decide.open");
  return t(inner.reviewable ? "inner.decide.review" : "inner.decide.approve");
}

/* What the bar of a channel says of the workshop it waits for. */
function liveText(inner) {
  var ref = innerRef(inner);
  var decision = innerDecision(inner);
  if (inner.waiting) return t("inner.wait.answer", { ref: ref });
  var working = !decision && activityText(inner);
  if (working) return t("inner.activity_in", { activity: working, ref: ref });
  if (decision === "open") return t("inner.wait.open_decision", { ref: ref });
  if (decision === "close") return t("inner.wait.close_decision", { ref: ref });
  if (inner.status === "proposed") return t("inner.wait.opening", { ref: ref });
  if (inner.status === "pending_validation") return t("inner.wait.approval", { ref: ref });
  return t("inner.wait.working", { ref: ref });
}

/* The placeholder of the composer of the workshop on screen. */
function innerPlaceholder(inner, closed) {
  if (!closed) return t("composer.placeholder_inner");
  if (inner.status === "proposed") return t("composer.placeholder_inner_proposed");
  if (ACTIVE_INNER.indexOf(inner.status) !== -1 && !isAmong(inner.speakers)) return t("composer.placeholder_inner_silent");
  return t("composer.placeholder_inner_over");
}

/* The workshop `name` of the channel on screen, as its card tells it (see ChatView). */
function innerView(name) {
  var inner = state.innerConversations[innerKey(keyParts(state.channel).channel, name)] || null;
  var actions = inner ? innerActions(inner) : { primary: [] };
  return {
    title: innerTitle(inner), ref: innerRef(inner), known: !!inner && isVisible(inner.key),
    status: inner ? statusLabel(inner.status) : null, kind: inner ? statusKind(inner.status) : "",
    // from the channel : its primary decision only (the others are taken inside)
    decisions: actions.primary.filter(function (entry) { return entry.primary; })
  };
}

/* The workshop on screen, as its thread tells it (see ChatView), null in a channel. */
function workshopView() {
  var inner = currentInner();
  if (!inner) return null;
  var agents = (inner.agents || []).map(agentName);
  var working = ACTIVE_INNER.indexOf(inner.status) !== -1 ? activityText(inner) : null;
  return {
    title: innerTitle(inner), kind: toolLabel(inner), members: membersText(inner, NAME),
    // with an agent, the people address each one by its name at the start of their message
    hint: agents.length && ACTIVE_INNER.indexOf(inner.status) !== -1 && isAmong(inner.speakers)
      ? t("inner.address_hint", { examples: listText(agents.concat([NAME]).map(function (name) {
        return t("inner.address_example", { name: name });
      }), "disjunction") })
      : null,
    activity: working ? t("inner.activity_ongoing", { activity: working }) : null,
    journal: journalEntries(inner, NAME), end: endText(inner), resume: resumeText(inner)
  };
}

/* « Resume » a closed workshop : its channel on screen, the message asking the assistant to open it again prepared
   in the composer (the user sends it, or changes it first). */
function resumeWorkshop() {
  var text = resumeText(currentInner());
  if (!text) return;
  switchChannel(keyParts(state.channel).channel);
  composer.setText(text);
  pref("draft", text);
  composer.focus();
}

/* The parameters of a request naming the inner conversation `inner`. */
function innerParams(inner) {
  var params = { inner: inner.inner };
  if (inner.channel !== DM) params.channel = inner.channel;
  return params;
}

/* Take the decision `entry` on the inner conversation `inner` (confirmed by its sheet, with its reason, when it asks for
   it ; decided in the review panel when its delivery has something to review) : its new state comes back with an
   `inner` message, a failure as a notice. */
function innerAction(inner, entry) {
  if (entry.review) {
    reviewView.open(inner.key);
    return;
  }
  var asked = entry.sheet ? sheet.ask(entry.sheet) : Promise.resolve({ reason: null });
  asked.then(function (answer) {
    if (!answer) return;
    var params = innerParams(inner);
    if (answer.reason) params.reason = answer.reason;
    return requests.send("inner", entry.action, params, LOADING_TIMEOUT);
  }).catch(function (err) {
    inThread(inner.key, function () { addNotice(t("controls.error", { error: errorText(err && err.code) })); });
    render();
  });
}

/* The keys of the channel bar : the DM and the rooms, each followed by its active inner conversations (and the one on
   screen). */
function channelBarKeys() {
  var keys = [];
  channelKeys().forEach(function (key) {
    keys.push(key);
    Object.keys(state.innerConversations).forEach(function (innerKeyOf) {
      var inner = state.innerConversations[innerKeyOf];
      if (inner.channel !== key) return;
      if (innerKeyOf === state.channel || isLive(inner)) {
        keys.push(innerKeyOf);
      }
    });
  });
  return keys;
}

/* The groups of the list of the conversations : the DM and its workshops, then the rooms and theirs. */
function channelGroups() {
  var groups = [{ label: t("channels.dm"), items: [] }, { label: t("channels.rooms"), items: [] }];
  channelBarKeys().forEach(function (key) {
    var room = roomOf(key), inner = state.innerConversations[key];
    var item = { key: key, current: key === state.channel, unread: isUnread(key) };
    if (inner) {
      item.kind = "inner";
      item.label = innerLabel(inner);
      item.status = statusLabel(innerDecision(inner) ? "pending_validation" : inner.status);
      item.statusKind = statusKind(inner.status);
      item.waits = !!innerDecision(inner);
    } else if (room) {
      item.kind = "room";
      item.label = room.name;
      item.locked = !!room.locked;
    } else {
      item.kind = "dm";
      item.label = NAME;
    }
    groups[keyParts(key).channel === DM ? 0 : 1].items.push(item);
  });
  return groups;
}

/* What waits out of the conversation on screen : "decision" (a workshop waits for the user), "unread", or null. */
function waitingElsewhere() {
  var unread = false;
  var keys = channelKeys().concat(Object.keys(state.innerConversations).filter(function (key) { return isVisible(key); }));
  for (var i = 0; i < keys.length; i++) {
    if (keys[i] === state.channel) continue;
    var inner = state.innerConversations[keys[i]];
    if (inner && isLive(inner) && innerDecision(inner)) return "decision";
    if (isUnread(keys[i])) unread = true;
  }
  return unread ? "unread" : null;
}

/*
 * The header : the conversation on screen named (the DM : the assistant, a room, a workshop with the way back to its
 * channel) ; with a room, its title opens the list of the conversations, its badge telling what waits elsewhere —
 * without, the DM and its workshops are reached by the bar of the DM (« Enter ») and the way back of a workshop.
 */
function renderHeader() {
  var room = currentRoom(), inner = currentInner(), switching = state.rooms.length > 0;
  var title = inner ? innerLabel(inner) : room ? room.name : NAME;
  var mark = inner ? "↳" : room ? "#" : "";
  var sig = [mark, title].join("\u0001");
  if (titleEl.dataset.sig !== sig) {
    titleEl.dataset.sig = sig;
    titleEl.textContent = "";
    if (mark) {
      var span = document.createElement("span");
      span.className = "brand__mark";
      span.setAttribute("aria-hidden", "true");
      span.textContent = mark;
      titleEl.appendChild(span);
    }
    titleEl.appendChild(document.createTextNode(title));
    document.title = mark && title !== NAME ? title + " · " + NAME : NAME;
  }
  backBtn.hidden = !inner;
  if (inner) backBtn.setAttribute("aria-label", room ? t("header.back_to", { name: room.name }) : t("header.back"));
  avatarEl.hidden = !!inner;

  var waiting = switching ? waitingElsewhere() : null;
  badgeEl.hidden = !waiting;
  badgeEl.classList.toggle("is-decision", waiting === "decision");
  switcher.disabled = !switching;
  switcher.classList.toggle("is-static", !switching);
  if (switching) {
    var shown = inner ? t("inner.title", { name: title }) : room ? t("header.room", { name: title }) : title;
    switcher.setAttribute("aria-label", t(waiting === "decision" ? "header.switch_decision"
      : waiting ? "header.switch_unread" : "header.switch", { title: shown }));
    channelList.render(channelGroups(), isAdmin());
  } else {
    switcher.removeAttribute("aria-label");
    channelList.close();
  }
}

function switchChannel(key) {
  if (!isVisible(key)) return;
  channelList.close();
  selectChannel(key);
  pref("channel", key);
  if (key !== DM && state.mode === VOICE) voice.leave();
  render();
  chat.scrollToBottom(false);
}

function renderMenu() {
  var loading = state.pending ? state.pending.action : (voiceActive() && !voiceReady() ? "load" : null);
  var dark = document.documentElement.getAttribute("data-theme") !== "light";
  var admin = !!(state.session && state.session.isAdmin);
  var room = currentRoom(), inner = currentInner();
  menu.render({
    newSession: {
      hidden: !!inner || (room && !admin) || (!room && !state.dm),
      disabled: !state.session || !!closing || !!liveInnerOf(state.channel)
    },
    lock: {
      hidden: !!inner || !room || !admin, disabled: !state.session || !!(room && room.unlocking),
      label: t(room && room.unlocking ? "common.unlocking" : room && !room.locked ? "menu.lock" : "menu.unlock")
    },
    pause: { hidden: !!inner || !room, disabled: !state.session || !!(room && room.locked) },
    memory: { hidden: !!inner || !room, disabled: !state.session },
    rooms: { hidden: LOCAL || !(admin || state.known.isAdmin) },
    accounts: { hidden: !gatewayAdmin },
    theme: { label: t(dark ? "menu.light_theme" : "menu.dark_theme") },
    fontDown: { disabled: fontIndex() <= 0 },
    fontUp: { disabled: fontIndex() >= FONT_SCALES.length - 1 },
    wake: { hidden: state.server !== "off" || shuttingDown || !state.canWake },
    voice: {
      hidden: !state.session || !!room || !!inner || !state.dm || !(voiceReady() || canLoad(VOICE)),
      disabled: !!loading || (voiceReady() && !admin),
      label: t(loading === "release" ? "status.releasing" : loading ? "status.loading_tts"
        : voiceReady() ? "menu.release_voice" : "menu.load_voice")
    },
    shutdown: { hidden: LOCAL || !admin, disabled: !!closing },
    logout: { hidden: LOCAL },
    admin: { hidden: !(admin || state.known.isAdmin) }
  });
  $("font-value").textContent = t("menu.font_value", { value: Math.round(FONT_SCALES[fontIndex()] * 100) });
  // in a workshop : its secondary decisions (the primary ones above the composer)
  menu.renderExtra(menuInner, inner ? innerActions(inner).menu.map(function (entry) {
    return { label: entry.label, danger: entry.danger, onClick: function () { innerAction(inner, entry); } };
  }) : []);
}

function render() {
  chat.render(player.exchangeId());
  composerEl.hidden = state.mode !== TEXT;
  voiceEl.hidden = state.mode !== VOICE;
  renderStatus();
  renderBanner();
  renderHeader();
  renderLive();
  renderRoomBar();
  renderComposer();
  voice.render();
  renderMenu();
  adminView.render();
  roomsView.render();
  accountsView.changed();
  // a room the user left : its memory is not shown anymore
  if (memoryPanel.isOpen() && !roomOf(memoryView.room())) memoryPanel.close();
  memoryView.render();
  // a workshop over : its delivery is not reviewed anymore
  if (reviewPanel.isOpen()) {
    var reviewed = state.innerConversations[reviewView.inner()];
    if (!reviewed || ACTIVE_INNER.indexOf(reviewed.status) === -1) reviewPanel.close();
  }
  reviewView.render();
  scheduleMirror();
}

function scheduleMirror() {
  if (mirrorTimer) return;
  mirrorTimer = setTimeout(function () { mirrorTimer = null; saveMirror(PREFIX); }, 500);
}

// ── Bot messages ───────────────────────────────────────────────────────────────────────
function onMessage(message, payload) {
  switch (message.type) {
    case "hello":
      var current = state.current;
      reduce(message);
      sent.uploads = {};
      sent.inputs = {};
      state.stale = message.protocol !== PROTOCOL_VERSION;
      if (state.stale && navigator.serviceWorker) {
        navigator.serviceWorker.getRegistration().then(function (r) { if (r) r.update(); }).catch(function () {});
      }
      // the inputs the snapshots do not know yet are still to be sent (those of a room the user left are dropped)
      outbox.items.slice().forEach(function (item) {
        if (findExchange(item.id) || (item.channel && !roomOf(item.channel))) outbox.remove(item.id);
      });
      showOutbox();
      // our last exchange is still ours if the rebuilt thread holds it
      if (current && exchangeOf(current)) state.current = current;
      flushOutbox();
      if (state.autoLoad || state.mode === VOICE) {
        state.autoLoad = false;
        if (!voiceReady() && canLoad(VOICE)) voice.load();
        else if (!voiceReady() && !canLoad(VOICE)) voice.leave();
      }
      chat.scrollToBottom(false);
      if (!message.is_admin) { adminPanel.close(); roomsPanel.close(); }
      else adminView.connected();
      break;

    case "reply":
      // the answer of a request (an upload is answered too : nothing waits for it)
      requests.settle(message.ref, null, message.data);
      break;

    case "rooms":
      reduce(message);
      break;

    case "state":
      reduce(message);
      settlePending();
      break;

    case "exchange":
      acknowledge(message.exchange_id);
      reduce(message);
      // an interrupted exchange is not heard anymore : drop its audio
      if (isAborted(message.status)) player.flush(message.exchange_id);
      break;

    case "message":
      acknowledge(message.exchange_id);
      reduce(message);
      break;

    case "segment":
      var exchange = exchangeOf(message.exchange_id);
      if (payload && !(exchange && isAborted(exchange.status))) {
        player.enqueue(message.exchange_id, message.index, payload, message.rate);
      }
      break;

    case "error":
      if (requests.settle(message.ref, { code: message.code, detail: message.detail || null })) break;
      if (state.pending && message.ref === state.pending.ref) state.pending = null;
      if (closing && message.ref === closing.ref) cancelClosing();
      if (message.ref && sent.uploads[message.ref]) {
        delete sent.uploads[message.ref];
        addNotice(t("controls.file_refused", { error: errorText(message.code) }));
      } else {
        addNotice(t("controls.error", { error: errorText(message.code) }));
      }
      break;

    case "session":
      // a session boundary (`closed`) : a separator in the thread, the waiting inputs below it
      reduce(message);
      player.flush();
      break;

    default:                    // notice
      reduce(message);
      // the answer of the shutdown : the sessions are closed, the machine goes down
      if (message.type === "notice" && closing && message.ref === closing.ref) goDown();
  }
  render();
}

/* The bot knows the exchange `id` : the input left the outbox. */
function acknowledge(id) {
  if (id) transport.settle(id);
  if (!id || !outbox.remove(id)) return;
  var found = findExchange(id);
  if (found) found.exchange.outbox = false;
}

/* A pending control is over once the models reflect it. */
function settlePending() {
  if (!state.pending) return;
  if (state.pending.action === "load" && (voiceReady() || modelsWith("error").length || loadingModel())) {
    state.pending = null;
  } else if (state.pending.action === "release" && !voiceActive()) {
    state.pending = null;
  }
}

// ── Outbox : the text inputs ───────────────────────────────────────────────────────────
/* Show the waiting inputs in the thread (and their images, restored from the outbox). */
function showOutbox() {
  outbox.items.forEach(function (item) {
    var key = item.inner ? innerKey(item.channel || DM, item.inner) : item.channel || DM;
    var exchange = inThread(key, function () {
      return addLocalExchange(item.id, TEXT, item.text, item.attachments, item.files);
    });
    exchange.outbox = true;
    item.attachments.forEach(function (id) {
      if (state.uploads[id]) return;
      outbox.blob(id).then(function (blob) {
        if (blob && !state.uploads[id]) { state.uploads[id] = URL.createObjectURL(blob); render(); }
      });
    });
  });
}

/* Send the waiting inputs, in order, once each (they stay in the outbox until acknowledged). */
function flushOutbox() {
  flushing = flushing.then(function () {
    var items = outbox.items.filter(function (item) { return !sent.inputs[item.id]; });
    return items.reduce(function (chain, item) {
      return chain.then(function () { return sendInput(item); });
    }, Promise.resolve());
  }).catch(function () {});
  return flushing;
}

function sendInput(item) {
  if (!transport.isOpen()) return Promise.resolve(false);
  var missing = item.attachments.filter(function (id) { return !sent.uploads[id]; });

  return Promise.all(missing.map(function (id) {
    return outbox.blob(id).then(function (blob) {
      return blob ? blob.arrayBuffer().then(function (buffer) { return { id: id, buffer: buffer }; }) : null;
    });
  })).then(function (files) {
    if (!transport.isOpen() || !outbox.get(item.id)) return false;
    // the uploads first, then the input that references them : a socket keeps the order
    files.forEach(function (file) {
      if (!file) return;    // not kept : the bot may know it already (else `unknown_attachment`)
      if (transport.sendFrame(uploadHeader(file.id, item.files, item.channel), file.buffer)) sent.uploads[file.id] = true;
    });
    var input = { type: "input", exchange_id: item.id, modality: TEXT, text: item.text };
    if (item.attachments.length) input.attachments = item.attachments;
    if (item.channel) input.channel = item.channel;
    if (item.inner) input.inner = item.inner;
    if (!transport.send(input)) return false;
    sent.inputs[item.id] = true;
    transport.expect(item.id, item.attachments.length ? UPLOAD_ACK_DELAY : ACK_DELAY);
    render();
    return true;
  });
}

/* Ask for the machine when an input waits for it (once per wake-up), when the user may wake it. */
function ensureServer() {
  if (state.server === "off" && !wakeRequested && !shuttingDown && state.canWake) wakeServer(false);
}

/*
 * Send a text input : with the attachments of the draft, or those of a previous input
 * (`ids` : their ids, `files` : their description, see fileOf).
 */
function sendText(text, ids, files) {
  var draft = ids ? [] : state.draft;
  ids = ids || draft.map(function (attachment) { return attachment.id; });
  if (state.preparing || shuttingDown || channelClosed()) return false;
  if (!text.trim() && !ids.length) return false;

  var blobs = {};
  draft.forEach(function (attachment) {
    blobs[attachment.id] = attachment.blob;
    if (attachment.url) state.uploads[attachment.id] = attachment.url;
  });
  files = files || draft.map(fileOf);
  if (draft.length) state.draft = [];

  var id = newId("t"), wire = wireOf(state.channel);
  outbox.add({
    id: id, text: text.trim(), attachments: ids, files: files, channel: wire.channel, inner: wire.inner, created: Date.now()
  }, blobs);
  var exchange = addLocalExchange(id, TEXT, text.trim(), ids, files);
  exchange.outbox = true;
  state.current = id;

  if (transport.isOpen()) flushOutbox();
  else if (state.server === "off" && !shuttingDown) {
    // a new message is a new reason to wake the machine (even after a wake-up that gave up, or
    // after it was powered off from here)
    wakeRequested = false;
    ensureServer();
  }
  render();
  chat.scrollToBottom(true);
  return true;
}

function retry(exchange) {
  var user = userMessageOf(exchange);
  if (user) sendText(user.text || "", user.attachments.slice(), user.files.slice());
}

function stopAnswer() {
  var exchange = currentExchange();
  if (!exchange) return;
  var abort = { type: "abort", exchange_id: exchange.id }, wire = wireOf(state.channel);
  if (wire.channel) abort.channel = wire.channel;
  if (wire.inner) abort.inner = wire.inner;
  if (exchange.outbox) {
    // not sent yet : it simply never leaves
    outbox.remove(exchange.id);
    exchange.outbox = false;
    exchange.status = "aborted";
    if (sent.inputs[exchange.id]) transport.send(abort);
  } else {
    transport.send(abort);
  }
  render();
}

// ── Controls of the machine, the models and the rooms ──────────────────────────────────
/* Send a control (of the room `channel`, when given) ; returns its `ref` (null when the socket could not take it). */
function control(action, profile, channel) {
  var ref = newId("r");
  var message = { type: "control", action: action, ref: ref };
  if (profile) message.profile = profile;
  if (channel) message.channel = channel;
  if (!transport.send(message)) return null;
  if (action === "load" || action === "release") {
    state.pending = { action: action, ref: ref };
    setTimeout(function () {
      if (state.pending && state.pending.ref === ref) { state.pending = null; render(); }
    }, PENDING_TIMEOUT);
  }
  return ref;
}

function wakeServer(withVoice) {
  if (!state.canWake) return;
  wakeRequested = true;
  if (withVoice) state.autoLoad = true;
  transport.wake().catch(function (err) {
    state.autoLoad = false;
    addNotice(t("controls.wake_failed", { error: err.message }));
    transport.setServer("off");
  });
  render();
}

function newSession() {
  if (!state.session) return;
  if (!window.confirm(t(roomChannel() ? "controls.confirm_new_room_session" : "controls.confirm_new_session"))) return;
  control("new_session", null, roomChannel());
}

/* Unlock a room (the model loaded, the assistant given to the room) or lock it (admins) : its state comes
 * back with the rooms, a failure as a notice. */
function setLock(id, lock) {
  var timeout = lock ? ROOM_TIMEOUT : LOADING_TIMEOUT;
  requests.send("room", lock ? "lock" : "unlock", { room: id }, timeout).catch(function (err) {
    addNotice(t("controls.error", { error: errorText(err && err.code) }));
    render();
  });
}

/* Unlock the room on screen, or lock it (admins). */
function toggleLock() {
  var room = currentRoom();
  if (!room || !state.session || !state.session.isAdmin || room.unlocking) return;
  if (room.locked && !window.confirm(t("controls.confirm_unlock", { name: room.name }))) return;
  setLock(room.id, !room.locked);
  render();
}

/* Pause the assistant in the room on screen : it answers again once called (its name). */
function pauseAgent() {
  var room = currentRoom();
  if (!room || room.locked) return;
  transport.send({ type: "command", text: "/pause", ref: newId("r"), channel: room.id });
}

/*
 * Powering the machine off : the bot first closes the sessions (their final summary and memory
 * cards — the end of a chat), which may take a minute or two. The socket stays open meanwhile ;
 * the answer of the shutdown (its notice), the loss of the socket or a timeout end the wait.
 */
function shutdownServer() {
  if (!state.session || !state.session.isAdmin || closing) return;
  if (!window.confirm(t("controls.confirm_shutdown"))) return;

  var ref = control("shutdown");
  if (!ref) { addNotice(t("controls.shutdown_failed")); render(); return; }
  player.flush();
  voice.leave();
  state.autoLoad = false;
  closing = { ref: ref, timer: setTimeout(goDown, CLOSING_TIMEOUT) };
  render();
}

/* The shutdown was refused (e.g. not allowed) : back to normal. */
function cancelClosing() {
  clearTimeout(closing.timer);
  closing = null;
}

/* The machine is going down : stop talking to it for a while. */
function goDown() {
  if (closing) { clearTimeout(closing.timer); closing = null; }
  state.pending = null;
  state.session = null;
  state.server = "off";
  shuttingDown = true;
  wakeRequested = true;         // a waiting message must not wake it up right away
  transport.shutdown(SHUTDOWN_GRACE);
  setTimeout(function () { shuttingDown = false; render(); }, SHUTDOWN_GRACE);
  render();
}

function logout() {
  if (!window.confirm(t("controls.confirm_logout"))) return;
  // the thread of this device is private : it does not outlive the session — nor do the images of
  // the outbox (IndexedDB) and of the thread (the cache of the service worker)
  pref("thread", null);
  pref("channel", null);
  pref("draft", null);
  pref("outbox", null);
  var cleared = Promise.all([
    new Promise(function (resolve) {
      try {
        var request = indexedDB.deleteDatabase("outbox");
        request.onsuccess = request.onerror = request.onblocked = function () { resolve(); };
      } catch (e) { resolve(); }
    }),
    window.caches ? caches.delete(FILES_CACHE).catch(function () {}) : null
  ]);
  // never let a stuck cleanup prevent the logout
  var timeout = new Promise(function (resolve) { setTimeout(resolve, 1500); });
  Promise.race([cleared, timeout]).then(function () { $("logout-form").submit(); });
}

// ── Preferences ────────────────────────────────────────────────────────────────────────
function toggleTheme() {
  var root = document.documentElement;
  var next = root.getAttribute("data-theme") === "light" ? "dark" : "light";
  window.applyTheme(next);          // theme-init.js : data-theme + the color-scheme / theme-color metas
  pref("theme", next);
  // the on-screen keyboard reads its appearance when it opens : reopen it in the new theme
  var input = $("input");
  if (document.activeElement === input) {
    input.blur();
    composer.focus();
  }
  render();
}

function fontIndex() {
  var scale = parseFloat(getComputedStyle(document.documentElement).getPropertyValue("--font-scale")) || 1;
  var best = 0;
  FONT_SCALES.forEach(function (value, i) {
    if (Math.abs(value - scale) < Math.abs(FONT_SCALES[best] - scale)) best = i;
  });
  return best;
}

function stepFont(delta) {
  var index = Math.max(0, Math.min(FONT_SCALES.length - 1, fontIndex() + delta));
  document.documentElement.style.setProperty("--font-scale", String(FONT_SCALES[index]));
  pref("font-scale", String(FONT_SCALES[index]));
  composer.autosize();
  render();
}

// ── Thread helpers ─────────────────────────────────────────────────────────────────────
// The lightbox is a modal dialog : the focus moves to its close button, stays there (Tab), and
// goes back to the thumbnail that opened it.
var lightboxOpener = null;

function openImage(src) {
  lightboxOpener = document.activeElement;
  $("lightbox-img").src = src;
  lightbox.hidden = false;
  lightboxClose.focus();
}

function closeImage() {
  if (lightbox.hidden) return;
  lightbox.hidden = true;
  if (lightboxOpener && document.contains(lightboxOpener)) lightboxOpener.focus();
  lightboxOpener = null;
}

lightbox.addEventListener("click", closeImage);
document.addEventListener("keydown", function (e) {
  if (lightbox.hidden) {
    if (e.key === "Escape") live.fold();
    return;
  }
  if (e.key === "Escape") closeImage();
  else if (e.key === "Tab") { e.preventDefault(); lightboxClose.focus(); }
});
jumpBtn.addEventListener("click", function () { chat.scrollToBottom(true); });

// ── Boot ───────────────────────────────────────────────────────────────────────────────
Panel.dropEntries([adminPanel, roomsPanel, memoryPanel, reviewPanel, accountsPanel]);
loadMirror(PREFIX);
if (pref("channel") && isVisible(pref("channel"))) selectChannel(pref("channel"));
showOutbox();
state.mode = pref("mode") === VOICE && state.channel === DM ? VOICE : TEXT;
composer.setText(pref("draft") || "");
render();
chat.scrollToBottom(false);
transport.start();

if ("serviceWorker" in navigator) {
  navigator.serviceWorker.register("/sw.js").catch(function () {});
}

// exposed for debugging from the console
window.APP = { state: state, transport: transport, outbox: outbox, requests: requests };
