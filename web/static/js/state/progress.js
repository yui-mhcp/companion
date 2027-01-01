/*
 * The progress of the loading of the models (the `progress` of a `state` message) : the last one of each, and since when it
 * is measured, which gives the time left of a download.
 */
import { profileModels, state } from "./store.js";

const WINDOW = 30000;             // the speed is the one of the last 30 s (ms)
const MIN_MEASURE = 5000;         // no time left is told before (ms)

/* `progress` : {model : {stage : "download" | "load", done, total, step, steps}} (none : nothing is loading). */
export function applyProgress(progress, now = Date.now()) {
  const known = state.progress;
  state.progress = {};
  Object.entries(progress || {}).forEach(([name, current]) => {
    const previous = known[name], sample = { time: now, done: current.done };
    const goesOn = previous && previous.stage === current.stage && previous.step === current.step
      && previous.total === current.total && previous.done <= current.done;
    // the oldest sample kept is the last one out of the window : a slow download still has its speed
    const samples = goesOn ? previous.samples.filter((_, i, all) => !all[i + 1] || now - all[i + 1].time < WINDOW) : [];
    state.progress[name] = { ...current, samples: samples.concat(sample) };
  });
}

/* The seconds left of a download, null while its speed is unknown. */
function timeLeft({ stage, done, total, samples }) {
  const first = samples[0], last = samples[samples.length - 1], elapsed = last.time - first.time;
  if (stage !== "download" || elapsed < MIN_MEASURE || last.done <= first.done) return null;
  return (total - done) * elapsed / (last.done - first.done) / 1000;
}

/* The progress of the model `name` : {stage, done, total, step, steps, ratio (0 to 1), left (seconds or null)}, null when
   it tells none. */
export function progressOfModel(name) {
  const progress = state.progress[name];
  if (!progress) return null;
  const { stage, done, total, step, steps } = progress;
  return { stage, done, total, step, steps, ratio: total ? Math.min(done / total, 1) : 0, left: timeLeft(progress) };
}

/* The progress of the first model of `profile` telling one, null when none does. */
export function progressOfProfile(profile) {
  return profileModels(profile).map(progressOfModel).find(Boolean) || null;
}
