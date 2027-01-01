/*
 * The requests of the client to the bot (the messages answered by a `reply`, see protocol.py) : each one
 * carries its `ref`, and is settled by the `reply` or the `error` of that `ref`, by a timeout, or when the
 * socket is gone.
 */
import { newId } from "./protocol.js";

/* transport : the `Transport` the requests are sent on. */
export class Requests {
  constructor(transport) {
    this.transport = transport;
    this.pending = {};            // ref -> {resolve, reject, timer}
  }

  /* Send a request : a Promise of the `data` of its `reply`, rejected with {code}. */
  send(type, action, params, timeout) {
    return new Promise((resolve, reject) => {
      const ref = newId("q");
      const message = Object.assign({ type, ref }, action ? { action } : {}, params || {});
      if (!this.transport.send(message)) return reject({ code: "disconnected" });
      this.pending[ref] = {
        resolve, reject,
        timer: setTimeout(() => { this.settle(ref, { code: "timeout" }); }, timeout)
      };
    });
  }

  /* Settle the request `ref` : rejected with `error`, else resolved with `data`. */
  settle(ref, error, data) {
    const request = ref ? this.pending[ref] : null;
    if (!request) return false;
    delete this.pending[ref];
    clearTimeout(request.timer);
    if (error) request.reject(error);
    else request.resolve(data);
    return true;
  }

  /* The socket is gone : no answer will come. */
  failAll(code) {
    Object.keys(this.pending).forEach((ref) => { this.settle(ref, { code }); });
  }
}
