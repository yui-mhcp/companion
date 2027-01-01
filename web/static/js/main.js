/*
 * The client : its parts made and wired (app/app.js), its views brought to the state (`draw`), its boot.
 *
 *   - core/  : what any module uses (the DOM, the texts, the config of the deployment) ;
 *   - net/   : the gateway and the bot (the socket, its protocol, the outbox) ;
 *   - state/ : the state, changed by the messages of the bot, without any DOM ;
 *   - media/ : the audio, the camera, the images, the documents ;
 *   - views/ : what is on screen, told what to show and calling back ;
 *   - app/   : what the user and the bot do, between the state, the network and the views.
 *
 * Two modes share the thread : the text (the composer, the default) and the voice. Every decision is taken on typed
 * messages (see net/protocol.js) : the texts are display only.
 */
import { app } from "./app/app.js";
import { leaveWorkshop, switchChannel } from "./app/channel.js";
import { canSend, retry, sendText, sent, showOutbox, stopAnswer } from "./app/delivery.js";
import { Header } from "./app/header.js";
import { Lightbox } from "./app/lightbox.js";
import { control, onDisconnected, onServer, stopping, wakeServer } from "./app/machine.js";
import { createMenu, renderMenu } from "./app/menu.js";
import { onMessage } from "./app/messages.js";
import { avatarState } from "./app/mood.js";
import { createPanels } from "./app/panels.js";
import { render, renderNow, startRendering } from "./app/render.js";
import { renderRoomBar } from "./app/roombar.js";
import { innerAction, innerView, resumeWorkshop, workshopKey, workshopView } from "./app/workshops.js";
import { AVATAR, ICON, NAME, pref } from "./core/config.js";
import { $ } from "./core/dom.js";
import { t } from "./core/i18n.js";
import { Attachments } from "./media/attachments.js";
import { Player } from "./media/audio.js";
import { Outbox } from "./net/outbox.js";
import { Requests } from "./net/requests.js";
import { Transport } from "./net/transport.js";
import { currentDisplay, showDisplay } from "./state/displays.js";
import { channelClosed } from "./state/inner.js";
import { loadMirror } from "./state/mirror.js";
import {
  state, DM, TEXT, VOICE, canLoad, currentInner, currentRoom, isVisible, selectChannel, voiceReady
} from "./state/store.js";
import { currentExchange } from "./state/thread.js";
import { AvatarView } from "./views/avatar.js";
import { Composer } from "./views/composer.js";
import { decisionText, innerActions, placeholderText } from "./views/inner.js";
import { LiveView } from "./views/live.js";
import { Sheet } from "./views/sheet.js";
import { ThreadView } from "./views/thread/index.js";
import { Voice } from "./views/voice.js";

const appNode = document.querySelector(".app"), announcer = $("announcer");

// ── The parts ──────────────────────────────────────────────────────────────────────────
app.outbox = new Outbox();
app.player = new Player(render);
app.attachments = new Attachments(render);
app.sheet = new Sheet();
app.transport = new Transport({ onStatus: onServer, onMessage, onClose: onDisconnected });
app.requests = new Requests(app.transport);

const lightbox = new Lightbox(renderAvatar);
const openImage = (src) => { lightbox.open(src); };

app.thread = new ThreadView($("thread"), $("convo"), {
  name: NAME,
  icon: ICON,
  hint: threadHint,
  announcer,
  onRetry: retry,
  onImage: openImage,
  onScroll: (atBottom) => { $("jump-btn").hidden = atBottom; app.avatar.scrolled(atBottom); },
  display: () => { const view = currentDisplay(); return view ? view.key : null; },
  onDisplay: (key) => { showDisplay(key); app.live.open(key); },
  inner: innerView,
  workshop: workshopView,
  onInner: (name) => { switchChannel(workshopKey(name)); },
  onInnerAction: (name, entry) => { innerAction(state.innerConversations[workshopKey(name)], entry); },
  onBack: leaveWorkshop,
  onResume: resumeWorkshop
});

app.composer = new Composer({
  form: $("composer"), input: $("input"), attachBtn: $("attach-btn"), fileInput: $("file-input"),
  micBtn: $("mic-btn"), sendBtn: $("send-btn"), attachments: $("draft-images")
}, {
  onSend: sendText,
  onStop: stopAnswer,
  onFiles: (files) => { app.attachments.add(files); },
  onRemove: (id) => { app.attachments.remove(id); },
  onVoice: () => { app.voice.enter(); },
  onDraft: (text) => { pref("draft", text || null); },
  onInput: render
});

app.voice = new Voice({
  pad: $("ptt"), label: $("ptt-label"), cameraBtn: $("camera-btn"), cameraWrap: $("camera"),
  cameraVideo: $("camera-video"), keyboardBtn: $("keyboard-btn")
}, {
  transport: app.transport, player: app.player, sent, control, wakeServer, render, stopping,
  onKeyboard: () => { app.composer.focus(); }
});

let liveClosed = pref("live") === "closed";     // the user folded its column (remembered)
app.live = new LiveView({
  root: $("live"), bar: $("live-bar"), close: $("live-close"), title: $("live-title"), summary: $("live-summary"),
  body: $("live-body"), foot: $("live-foot"), container: $("stage")
}, {
  closed: () => liveClosed,
  setClosed: (closed) => {
    liveClosed = closed;
    pref("live", closed ? "closed" : null);
  },
  onImage: openImage,
  onAction: (entry) => { if (currentInner()) innerAction(currentInner(), entry); },
  onClose: () => {
    showDisplay(null);
    app.composer.focus();
    render();
  },
  onLayout: render,
  announce: (text) => { announcer.textContent = text; }
});

app.avatar = new AvatarView({
  app: appNode, medallion: $("avatar-medallion"), companion: $("avatar-companion"), companionTap: $("avatar-tap"),
  face: $("avatar-face"), sheet: $("avatar-sheet"), input: $("input"), thread: $("thread"), convo: $("convo")
}, AVATAR, { pref, onChange: render });

app.panels = createPanels(openImage);

const header = new Header(), menu = createMenu();

// ── The rendering ──────────────────────────────────────────────────────────────────────
/* The text of an empty thread (the thread of a workshop is never empty : its head tells it). */
function threadHint() {
  const room = currentRoom();
  if (room) return t("thread.hint_room", { name: room.name });
  if (!state.dm) return t("thread.no_room");
  if (state.mode === VOICE) return t(voiceReady() ? "thread.hint_voice" : "thread.hint_voice_loading");
  return t("thread.hint");
}

/* What a tool shows beside the thread on screen : a call of the assistant (closable), else the workshop on screen — with the
   decision the workshop waits for from the user. */
function renderLive() {
  const inner = currentInner(), call = currentDisplay();
  app.live.render(
    call ? { closable: true, ...call } : inner && { key: inner.key, display: inner.display },
    innerActions(inner).primary, inner ? decisionText(inner) : ""
  );
}

function renderComposer() {
  const running = currentExchange(), room = currentRoom(), inner = currentInner(), closed = channelClosed();
  app.composer.render({
    placeholder: inner ? placeholderText(inner, closed)
      : room ? (closed ? t("composer.placeholder_locked") : t("composer.placeholder_room", { name: room.name }))
      : t(closed ? "composer.placeholder_no_room" : "composer.placeholder"),
    stop: !!(running && running.modality === TEXT),
    canSend: canSend() && !!(app.composer.text().trim() || state.draft.length),
    canAttach: !closed && stopping() !== "down" && app.attachments.canAdd() && window.isSecureContext,
    showMic: !room && !inner && !closed && (voiceReady() || canLoad(VOICE)),
    micBusy: !!(state.pending && state.pending.action === "load")
  });
}

/* Nothing is drawn under a full-screen panel nor an enlarged image. */
function renderAvatar() { app.avatar.render(avatarState(), !appNode.inert && !lightbox.isOpen()); }

startRendering(() => {
  app.thread.render(app.player.exchangeId());
  $("composer").hidden = state.mode !== TEXT;
  $("voice").hidden = state.mode !== VOICE;
  header.render();
  renderLive();
  renderRoomBar();
  renderComposer();
  app.voice.render();
  renderMenu(menu);
  Object.values(app.panels).forEach((panel) => { panel.render(); });
  renderAvatar();
});

// ── The events of the page ─────────────────────────────────────────────────────────────
// a panel covers the app or leaves it
new MutationObserver(renderAvatar).observe(appNode, { attributes: true, attributeFilter: ["inert"] });
["focus", "blur"].forEach((name) => { $("input").addEventListener(name, renderAvatar); });
$("jump-btn").addEventListener("click", () => { app.thread.scrollToBottom(true); });
document.addEventListener("keydown", (e) => {
  if (lightbox.isOpen()) lightbox.onKey(e);
  else if (e.key === "Escape") app.live.fold();
});

// `confirm` stops the page while it is read : the transport must not take it for a suspension
const ask = window.confirm;
window.confirm = (text) => {
  try { return ask.call(window, text); } finally { app.transport.held(); }
};

// ── Boot ───────────────────────────────────────────────────────────────────────────────
loadMirror();
if (pref("channel") && isVisible(pref("channel"))) selectChannel(pref("channel"));
showOutbox();
state.mode = pref("mode") === VOICE && state.channel === DM ? VOICE : TEXT;
app.composer.setText(pref("draft") || "");
renderNow();
app.thread.scrollToBottom(false);
app.transport.start();

if ("serviceWorker" in navigator) navigator.serviceWorker.register("/sw.js").catch(() => {});

// exposed for debugging from the console
window.APP = { state, ...app };
