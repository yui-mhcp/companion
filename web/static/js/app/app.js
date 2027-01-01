/*
 * The parts of the app its modules share, put here once by main.js at boot (nothing reads one before) :
 *   - transport, requests, outbox, player, attachments : the socket, its requests, the inputs waiting to be sent, the
 *     voice of the assistant, the attachments of the draft ;
 *   - thread, composer, voice, live, avatar, sheet : the views ;
 *   - panels : {admin, rooms, accounts, memory, review}.
 */
export const app = {};
