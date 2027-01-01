/* The full-screen panels (views/panels/), wired to the app. */
import { NAME } from "../core/config.js";
import { $ } from "../core/dom.js";
import { state, currentRoom, isAdmin, roomOf } from "../state/store.js";
import { AccountsPanel } from "../views/panels/accounts.js";
import { AdminPanel } from "../views/panels/admin/index.js";
import { MemoryPanel } from "../views/panels/memory.js";
import { ReviewPanel } from "../views/panels/review.js";
import { RoomsPanel } from "../views/panels/rooms.js";
import { app } from "./app.js";
import { setLock, switchChannel } from "./channel.js";
import { wakeServer } from "./machine.js";
import { LOADING_TIMEOUT, READ_TIMEOUT, WRITE_TIMEOUT } from "./timeouts.js";
import { requestInner } from "./workshops.js";

const STATUS_ACTIONS = ["retract", "share"];     // the changes of status of a line of the memory

/* {admin, rooms, accounts, memory, review} ; onImage(src) : an image to enlarge. */
export function createPanels(onImage) {
  const { requests, transport, sheet } = app, connected = () => transport.isOpen();
  const common = { app: document.querySelector(".app"), returnFocus: $("menu-btn"), connected };
  const rooms = new RoomsPanel({
    ...common,
    request: (action, params) => requests.send("room", action, params, WRITE_TIMEOUT),
    rooms: () => state.rooms,
    users: () => state.users,
    me: () => state.session ? state.session.userId : null,
    onUnlock: (id) => { setLock(id, false); },
    onLock: (id) => { setLock(id, true); },
    onOpenRoom: (id) => { rooms.close(); switchChannel(id); }
  });
  return {
    rooms,
    admin: new AdminPanel({
      ...common,
      request: (action, params) => {
        return requests.send("admin", action, params, STATUS_ACTIONS.includes(action) ? LOADING_TIMEOUT : READ_TIMEOUT);
      },
      connection: () => connected() ? "open" : ["off", "booting"].includes(state.server) ? state.server : "connecting",
      llmReady: () => state.models.llm === "ready",
      onWake: () => { wakeServer(false); }
    }),
    accounts: new AccountsPanel({
      ...common, sheet,
      persons: () => requests.send("accounts", "persons", {}, READ_TIMEOUT).then((data) => data.persons)
    }),
    memory: new MemoryPanel({
      ...common, name: NAME, room: roomOf,
      request: (channel) => requests.send("memory", null, { channel }, READ_TIMEOUT)
    }),
    review: new ReviewPanel({
      ...common, onImage, returnFocus: null,
      inner: (key) => state.innerConversations[key] || null,
      request: (inner) => requestInner(inner, "review", {}, READ_TIMEOUT),
      decide: (inner, action, params) => requestInner(inner, action, params, LOADING_TIMEOUT)
    })
  };
}

/* The entries of the menu opening a panel (the memory of the assistant opens while its machine sleeps : it offers to wake it). */
export const openPanel = {
  admin: () => { if (isAdmin()) app.panels.admin.open(); },
  rooms: () => { if (isAdmin()) app.panels.rooms.open(); },
  accounts: () => { if (state.gatewayAdmin) app.panels.accounts.open(); },
  memory: () => {
    const room = currentRoom();
    if (room && state.session) app.panels.memory.show(room.id);
  }
};
