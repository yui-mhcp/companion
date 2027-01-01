/*
 * The stage of the avatar : one canvas and one WebGL context, whatever the place it is shown at (`mount` moves the canvas
 * there), one model in memory at a time.
 *
 * Its cost follows the need : at most 30 images per second, fewer once nothing happened for a minute or while it sleeps, none
 * after a few minutes (it dozes off first), nor while it is not `active` or the page is hidden (shown again, it wakes up). With the animations reduced by the system (`still`), an
 * image is only drawn when something changes.
 */
import * as T from "/static/vendor/three-0.188.0-vrm-3.7.0.js";
import { loadModel, disposeModel } from "./model.js";
import { disposeDecor, makeDecor } from "./decors.js";
import { Director } from "./director.js";
import { CLOSE } from "./poses.js";
import { Face } from "./face.js";
import { Body } from "./body.js";

/* The framings, for a head at 1.42 m (see `framing`) : the height looked at, the height shown (m), the angle, whether a hat needs more room,
   the bottom faded into the page. */
const FRAMES = {
  head:      { y: 1.455, size: 0.44, angle: 16, hat: true },
  shoulders: { y: 1.33, size: 0.72, angle: 18, hat: true, fade: true },
  thighs:    { y: 1.16, size: 1, angle: 18, hat: true, fade: true },
  bust:      { y: 1.26, size: 1.25, angle: 24 },
  full:      { y: 0.86, size: 1.95, angle: 28 }
};
const HEAD = 1.42;
const WIDE = 220;                               // the width (px) from which the companion is seen to its thighs
const SLOW_AFTER = 60, SLOW_FPS = 15;           // seconds without anything new
const SLEEP_AFTER = 300, SAVING_SLEEP_AFTER = 60;
const DOZE_BEFORE = 14;                         // it falls asleep before its images stop
const LOOK_EVERY = 0.2;
const SETTLE = 45;                              // steps for a pose, the hair and the cloth to rest
const NIGHT = 0.4;                              // the light its sleep takes away

/* A quad over the image, taking its bottom away : a mask of CSS would be composited again at each image. */
function makeFade() {
  const scene = new T.Scene();
  const quad = new T.Mesh(new T.PlaneGeometry(2, 2), new T.ShaderMaterial({
    depthTest: false, depthWrite: false, transparent: true,
    blending: T.CustomBlending, blendSrc: T.ZeroFactor, blendDst: T.SrcAlphaFactor,
    vertexShader: "varying float h; void main() { h = uv.y; gl_Position = vec4(position.xy, 0.0, 1.0); }",
    fragmentShader: "varying float h; void main() { gl_FragColor = vec4(0.0, 0.0, 0.0, smoothstep(0.0, 0.14, h)); }"
  }));
  quad.frustumCulled = false;
  scene.add(quad);
  return scene;
}

/* The shadow under the feet, painted : almost free, and the avatar does not float. */
function makeShadow() {
  const canvas = document.createElement("canvas"), g = canvas.getContext("2d");
  canvas.width = canvas.height = 128;
  const radial = g.createRadialGradient(64, 64, 4, 64, 64, 62);
  radial.addColorStop(0, "rgba(20,25,45,.5)");
  radial.addColorStop(1, "rgba(20,25,45,0)");
  g.fillStyle = radial;
  g.fillRect(0, 0, 128, 128);
  const shadow = new T.Mesh(new T.PlaneGeometry(1.1, 0.8), new T.MeshBasicMaterial({
    map: new T.CanvasTexture(canvas), transparent: true, depthWrite: false
  }));
  shadow.rotation.x = -Math.PI / 2;
  shadow.position.y = 0.004;
  return shadow;
}

export class Stage {
  /*
   * options : {motions : {idle, talk} (urls), still, look() (the point of the page to look at, {x, y}, null : none),
   * onCalm(bool) (it falls asleep, it wakes up), onLost(bool) (the context of WebGL lost, then restored)}. Throws without WebGL.
   */
  constructor(canvas, options) {
    this.canvas = canvas;
    this.options = options;
    this.still = !!options.still;
    this.saving = false;
    this.active = true;
    this.lost = false;
    this.fps = 30;
    this.density = 2;
    this.frame = "bust";
    this.model = this.face = this.body = null;
    this.outfit = null;
    this.decor = null;
    this.decorName = undefined;
    this.request = 0;
    this.last = 0;
    this.lastEvent = performance.now();
    this.lookIn = 0;
    this.night = 0;
    this.hidden = [];                   // the joints of the cloth out of the image, not simulated
    this.director = new Director({
      perform: (name, how) => this.body && this.body.perform(name, how),
      release: () => this.body && this.body.release(),
      look: (look) => this.pose(look),
      close: () => CLOSE.includes(this.framing())
    }, { still: this.still });

    this.renderer = new T.WebGLRenderer({ canvas, antialias: true, alpha: true, powerPreference: "default" });
    this.renderer.autoClear = false;
    this.scene = new T.Scene();
    this.camera = new T.PerspectiveCamera(24, 1, 0.1, 60);
    this.sun = new T.DirectionalLight(0xffffff, 1.6);
    this.sun.position.set(0.7, 2.2, 2);
    this.sky = new T.HemisphereLight(0xffffff, 0xffffff, 1.5);
    this.shadow = makeShadow();
    this.scene.add(this.sun, this.sky, this.shadow);
    this.fade = makeFade();
    this.setDecor(null);

    this.observer = new ResizeObserver(() => this.resize());
    document.addEventListener("visibilitychange", () => { if (document.hidden) this.update(); else this.wake(); });
    canvas.addEventListener("webglcontextlost", (e) => { e.preventDefault(); this.lost = true; this.update(); options.onLost(true); });
    canvas.addEventListener("webglcontextrestored", () => { this.lost = false; this.wake(); this.draw(); options.onLost(false); });
  }

  // ── Where and how it is shown ────────────────────────────────────────────────────────
  /* Show it in `host`. options : {frame (of FRAMES, or `companion` : what its width allows), fps, density : the most pixels per CSS pixel} */
  mount(host, { frame, fps, density }) {
    if (this.canvas.parentElement !== host) {
      host.appendChild(this.canvas);
      this.observer.disconnect();
      this.observer.observe(host);
    }
    this.frame = frame;
    this.fps = fps;
    this.density = density;
    this.resize();
    this.wake();
  }

  unmount() {
    this.observer.disconnect();
    this.canvas.remove();
    this.update();
  }

  setFrame(frame) { this.frame = frame; this.aim(); this.wake(); this.refresh(); }

  resize() {
    const host = this.canvas.parentElement;
    if (!host || !host.clientWidth || !host.clientHeight) return;
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, this.density));
    this.renderer.setSize(host.clientWidth, host.clientHeight, false);
    this.camera.aspect = host.clientWidth / host.clientHeight;
    this.aim();
    this.draw();                        // a resized canvas is empty until the next image
  }

  framing() {
    if (this.frame !== "companion") return this.frame;
    return this.canvas.clientWidth >= WIDE ? "thighs" : "shoulders";
  }

  aim() {
    const frame = FRAMES[this.framing()], hat = frame.hat && this.outfit ? this.outfit.headroom : 0;
    const size = frame.size + hat, scale = this.model ? this.headY / HEAD : 1, y = (frame.y + hat / 2) * scale;
    // a narrow place shows more height, for the width of the avatar to fit
    const height = Math.max(size, size * 0.62 / this.camera.aspect);
    this.camera.fov = frame.angle;
    this.camera.position.set(0, y + 0.04, height / 2 / Math.tan(frame.angle * Math.PI / 360));
    this.camera.lookAt(0, y, 0);
    this.camera.updateProjectionMatrix();
    this.dress();
  }

  /* The skirt is only simulated where it is seen : the springs are most of the work of an image. */
  dress() {
    if (!this.model) return;
    const springs = this.model.springBoneManager, close = CLOSE.includes(this.framing());
    if (close === !!this.hidden.length) return;
    if (close) {
      this.hidden = [...springs.joints].filter((joint) => /Skirt/.test(joint.bone.name));
      for (const joint of this.hidden) springs.deleteJoint(joint);
    } else {
      for (const joint of this.hidden) { springs.addJoint(joint); joint.reset(); }
      this.hidden = [];
    }
  }

  setDecor(name) {
    if (this.decorName === name) return;
    if (this.decor) disposeDecor(this.decor);
    const decor = this.decor = makeDecor(name), [sun, ground, sunLevel, skyLevel] = decor.light;
    this.decorName = name;
    if (decor.group) this.scene.add(decor.group);
    this.scene.background = decor.background;
    this.scene.fog = decor.fog ? new T.Fog(...decor.fog) : null;
    this.shadow.visible = !!decor.group;
    this.sun.color.set(sun);
    this.sky.groundColor.set(ground);
    this.levels = [sunLevel, skyLevel];
    this.light();
  }

  light() {
    const day = 1 - NIGHT * this.night;
    this.sun.intensity = this.levels[0] * day;
    this.sky.intensity = this.levels[1] * day;
  }

  /* outfit : {id, model (its url), arms, headroom}. The previous one is freed first : never two in memory. */
  async setOutfit(outfit) {
    if (this.outfit === outfit && this.model) return;
    if (this.model) {
      disposeModel(this.model);
      this.model = this.face = this.body = this.outfit = null;
      this.hidden = [];
      this.update();                    // nothing to draw until the next one
    }
    const model = await loadModel(outfit.model), body = new Body(model, outfit.arms);
    try { await body.load(this.options.motions); }
    catch (e) { console.warn("The avatar has no animation", e); }     // its pose and what the code adds stay
    this.scene.add(model.scene);
    this.headY = model.humanoid.getRawBoneNode("head").getWorldPosition(new T.Vector3()).y;
    this.model = model;
    this.outfit = outfit;
    this.body = body;
    this.face = new Face(model, this.camera);
    this.aim();
    this.director.start();
    this.night = this.body.calmGoal;
    this.light();
    await this.renderer.compileAsync(this.scene, this.camera);
    if (this.model !== model) return;
    for (let i = 0; i < SETTLE; i++) this.step(1 / 30);
    model.springBoneManager.reset();
    this.draw();
    this.wake();
  }

  // ── What it does ─────────────────────────────────────────────────────────────────────
  /* What the conversation is at (see Director.tell). Only a new mood or a new exchange is an event. */
  tell(told) {
    const { mood, exchange, stirring } = this.director.told;
    this.director.tell(told);
    if (told.mood === mood && told.exchange === exchange && told.stirring === stirring) return;
    this.wake();
    if (this.still && this.model) this.director.start();
    this.refresh();
  }

  /* The user comes back after a while. */
  greet() { this.wake(); this.director.greet(); }

  /* It is touched, at the height `y` of the page (null : from the keyboard). */
  touch(y) {
    if (!this.model) return;
    this.wake();
    if (y === null) { this.director.touch("body"); return; }
    const box = this.canvas.getBoundingClientRect(), chin = this.model.humanoid.getRawBoneNode("neck").getWorldPosition(new T.Vector3()).project(this.camera).y;
    this.director.touch(1 - (y - box.top) / box.height * 2 > chin ? "head" : "body");
  }

  /* The orders of the director to the face and the body : what is left out stays. */
  pose({ gaze, emotion, intensity, lean, talk, calm }) {
    if (!this.body) return;
    if (gaze !== undefined) this.face.setGaze(gaze);
    if (emotion !== undefined) this.face.setEmotion(emotion, intensity);
    if (lean !== undefined) this.body.leanGoal = lean;
    if (talk !== undefined) this.body.setTalk(talk);
    if (calm !== undefined && calm !== this.body.calmGoal) {
      this.body.calmGoal = calm;
      this.options.onCalm(!!calm);
    }
  }

  step(dt) {
    this.director.update(dt);
    if ((this.lookIn -= dt) <= 0) { this.lookIn = LOOK_EVERY; this.face.focus = this.focus(); }
    this.face.update(dt, this.body);
    this.body.update(dt, this.face);
    this.model.update(dt);
    if (Math.abs(this.body.calmGoal - this.night) > 0.002) {
      this.night += (this.body.calmGoal - this.night) * (1 - Math.exp(-dt / 1.2));
      this.light();
    }
  }

  /* The point of the page to look at, around the camera. */
  focus() {
    const point = this.options.look();
    if (!point || !this.canvas.isConnected) return null;
    const box = this.canvas.getBoundingClientRect(), bound = (x, low, high) => Math.max(low, Math.min(high, x));
    return {
      x: bound((point.x - box.left - box.width / 2) / window.innerWidth * 1.6, -0.8, 0.8),
      y: bound((box.top + box.height * 0.4 - point.y) / window.innerHeight * 1.2, -0.5, 0.4)
    };
  }

  // ── When it is drawn ─────────────────────────────────────────────────────────────────
  setActive(active) {
    if (this.active === active) return;
    this.active = active;
    if (active) this.wake(); else this.update();
  }

  /* Something happened : it is drawn at its full rate again. */
  wake() { this.lastEvent = performance.now(); this.director.rouse(); this.update(); }

  /* Start or stop the images, from what is shown. */
  update() {
    const run = !!this.model && this.active && !this.still && !this.lost && !document.hidden && this.canvas.isConnected;
    if (run && !this.request) {
      this.last = performance.now();
      this.request = requestAnimationFrame((now) => this.tick(now));
    } else if (!run && this.request) {
      cancelAnimationFrame(this.request);
      this.request = 0;
    }
  }

  tick(now) {
    const { mood } = this.director, asleep = mood === "asleep", quiet = asleep || mood === "idle" ? (now - this.lastEvent) / 1000 : 0;
    const left = (this.saving ? SAVING_SLEEP_AFTER : SLEEP_AFTER) - quiet;
    if (left < 0) { this.request = 0; return; }       // until `wake`
    if (left < DOZE_BEFORE) this.director.doze();
    this.request = requestAnimationFrame((time) => this.tick(time));
    const slow = this.saving || (quiet > SLOW_AFTER || asleep) && !this.body.moving, fps = slow ? Math.min(SLOW_FPS, this.fps) : this.fps, gap = now - this.last;
    if (gap < 1000 / fps - 4) return;
    this.last = now;
    this.step(Math.min(gap / 1000, 0.1));
    if (this.decor.tick) this.decor.tick(now / 1000);
    this.draw();
  }

  /* Without animation : the pose and the face of the moment, drawn once. */
  refresh() {
    if (!this.still || !this.model) return;
    for (let i = 0; i < SETTLE; i++) this.step(1 / 30);
    this.draw();
  }

  draw() {
    if (!this.model || this.lost || !this.canvas.isConnected) return;
    this.renderer.setClearColor(0x000000, 0);     // given to a new context too : its own is opaque
    this.renderer.clear();
    this.renderer.render(this.scene, this.camera);
    if (FRAMES[this.framing()].fade) this.renderer.render(this.fade, this.camera);
  }
}
