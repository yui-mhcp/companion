/*
 * The requests of the client (`room`, `memory`, `admin` messages, see protocol.py) : each one carries
 * its `ref`, and is settled by the `reply` or the `error` of that `ref`, by a timeout, or when the
 * socket is gone.
 */
import { newId } from "./protocol.js";

/* transport : the `Transport` the requests are sent on. */
export function Requests(transport) {
  this.transport = transport;
  this.pending = {};            // ref -> {resolve, reject, timer}
}

/* Send a request : a Promise of the `data` of its `reply`, rejected with {code}. */
Requests.prototype.send = function (type, action, params, timeout) {
  var self = this;
  return new Promise(function (resolve, reject) {
    var ref = newId("q");
    var message = Object.assign({ type: type, ref: ref }, action ? { action: action } : {}, params || {});
    if (!self.transport.send(message)) return reject({ code: "disconnected" });
    self.pending[ref] = {
      resolve: resolve, reject: reject,
      timer: setTimeout(function () { self.settle(ref, { code: "timeout" }); }, timeout)
    };
  });
};

/* Whether `ref` is the one of a pending request. */
Requests.prototype.has = function (ref) { return !!(ref && this.pending[ref]); };

/* Settle the request `ref` : rejected with `error`, else resolved with `data`. */
Requests.prototype.settle = function (ref, error, data) {
  var request = ref ? this.pending[ref] : null;
  if (!request) return false;
  delete this.pending[ref];
  clearTimeout(request.timer);
  if (error) request.reject(error);
  else request.resolve(data);
  return true;
};

/* The socket is gone : no answer will come. */
Requests.prototype.failAll = function (code) {
  var self = this;
  Object.keys(this.pending).forEach(function (ref) { self.settle(ref, { code: code }); });
};
