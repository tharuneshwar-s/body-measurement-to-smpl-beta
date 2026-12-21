// Promise wrapper around the engine worker. Fits are coalesced: at most one runs and one waits; a
// waiting request superseded by a newer one resolves with { stale: true } without ever running.

export class EngineClient {
  constructor() {
    this.worker = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });
    this.pending = new Map();
    this.nextId = 1;
    this.busy = false;
    this.queued = null;
    this.worker.onmessage = ({ data: { id, result, error } }) => {
      const p = this.pending.get(id);
      if (!p) return;
      this.pending.delete(id);
      if (error) p.reject(new Error(error));
      else p.resolve(result);
    };
  }

  call(type, payload, transfer = []) {
    const id = this.nextId++;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      this.worker.postMessage({ id, type, payload }, transfer);
    });
  }

  initAnny(baseUrl) {
    return this.call("initAnny", { baseUrl });
  }

  initSmplx(sex, bytes) {
    return this.call("initSmplx", { sex, bytes }, [bytes]);
  }

  fit(payload) {
    if (this.busy) {
      this.queued?.resolve({ stale: true });
      return new Promise((resolve, reject) => { this.queued = { payload, resolve, reject }; });
    }
    return this.run(payload);
  }

  async run(payload) {
    this.busy = true;
    try {
      return await this.call("fit", payload);
    } finally {
      this.busy = false;
      const next = this.queued;
      this.queued = null;
      if (next) this.run(next.payload).then(next.resolve, next.reject);
    }
  }

  terminate() {
    this.worker.terminate();
  }
}
