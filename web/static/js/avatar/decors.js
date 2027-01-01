/*
 * The decors, drawn by code (few triangles, no file) : {background, light : [sun, ground, their intensities], group, tick(seconds), fog}.
 */
import * as T from "/static/vendor/three-0.188.0-vrm-3.7.0.js";

function canvasTexture(w, h, draw) {
  const c = document.createElement("canvas"); c.width = w; c.height = h; draw(c.getContext("2d"), w, h);
  const t = new T.CanvasTexture(c); t.colorSpace = T.SRGBColorSpace; return t;
}
const gradient = (...stops) => canvasTexture(4, 512, (g, w, h) => {
  const l = g.createLinearGradient(0, 0, 0, h); stops.forEach(([p, c]) => l.addColorStop(p, c)); g.fillStyle = l; g.fillRect(0, 0, w, h);
});
const glow = () => canvasTexture(64, 64, (g) => {
  const r = g.createRadialGradient(32, 32, 0, 32, 32, 32); r.addColorStop(0, "rgba(255,255,255,1)"); r.addColorStop(0.3, "rgba(255,255,255,.5)"); r.addColorStop(1, "rgba(255,255,255,0)");
  g.fillStyle = r; g.fillRect(0, 0, 64, 64);
});
function rng(seed) { return () => (seed = (seed * 16807) % 2147483647) / 2147483647; }
const flat = (color, o) => new T.MeshLambertMaterial(Object.assign({ color, flatShading: true }, o));
function mesh(geo, mat, x, y, z, rx = 0, ry = 0, rz = 0) { const m = new T.Mesh(geo, mat); m.position.set(x, y, z); m.rotation.set(rx, ry, rz); return m; }
function instances(geo, mat, places) {
  const m = new T.InstancedMesh(geo, mat, places.length), o = new T.Object3D();
  places.forEach(([x, y, z, s, r = 0, c], i) => { o.position.set(x, y, z); o.scale.setScalar(s); o.rotation.y = r; o.updateMatrix(); m.setMatrixAt(i, o.matrix); if (c) m.setColorAt(i, new T.Color(c)); });
  return m;
}
/* Snow or fireflies : one draw call, all the movement in the shader. */
function particles(n, box, size, color, fall, additive) {
  const r = rng(7), g = new T.BufferGeometry(), p = new Float32Array(n * 3), k = new Float32Array(n);
  for (let i = 0; i < n; i++) { p.set([(r() - 0.5) * box[0], r() * box[1], (r() - 0.5) * box[2] - 1], i * 3); k[i] = r(); }
  g.setAttribute("position", new T.BufferAttribute(p, 3)); g.setAttribute("k", new T.BufferAttribute(k, 1));
  const m = new T.ShaderMaterial({ transparent: true, depthWrite: false, blending: additive ? T.AdditiveBlending : T.NormalBlending,
    uniforms: { t: { value: 0 }, map: { value: glow() }, c: { value: new T.Color(color) }, s: { value: size }, h: { value: box[1] }, f: { value: fall } },
    vertexShader: "attribute float k; uniform float t,s,h,f; varying float a; void main(){ vec3 p=position; p.y=mod(p.y-t*f*(.6+k),h); p.x+=sin(t*(.3+k)+k*40.)*.25; p.z+=cos(t*.4+k*30.)*.12; if(f==0.) p.y+=sin(t*(.4+k)+k*20.)*.2; vec4 v=modelViewMatrix*vec4(p,1.); gl_Position=projectionMatrix*v; gl_PointSize=s*(.5+k)/-v.z; a=smoothstep(.3,1.2,-v.z)*(f==0.?.5+.5*sin(t*(1.+k*2.)+k*50.):.85); }",
    fragmentShader: "uniform sampler2D map; uniform vec3 c; varying float a; void main(){ gl_FragColor=vec4(c,a*texture2D(map,gl_PointCoord).a); }" });
  const o = new T.Points(g, m); o.frustumCulled = false; o.tick = (t) => { m.uniforms.t.value = t; }; return o;
}
function pines(places, snow) {
  const g = new T.Group();
  for (const [y, r, h] of [[0.9, 0.95, 1.3], [1.7, 0.72, 1.15], [2.4, 0.46, 0.95]]) {
    const c = new T.ConeGeometry(r, h, 8); c.translate(0, y, 0); g.add(instances(c, flat(snow ? 0x3f6f68 : 0x2f6b4a), places));
    if (snow) { const s = new T.ConeGeometry(r * 0.72, h * 0.62, 8); s.translate(0, y + h * 0.215, 0); g.add(instances(s, flat(0xf2f8ff), places)); }
  }
  const trunk = new T.CylinderGeometry(0.11, 0.15, 0.6, 6); trunk.translate(0, 0.2, 0); g.add(instances(trunk, flat(0x5a4030), places)); return g;
}
function hills(color, z, y, amp, seed) {
  const g = new T.PlaneGeometry(50, 9, 60, 1), p = g.attributes.position, r = rng(seed), a = r() * 9, b = r() * 9;
  for (let i = 0; i <= 60; i++) p.setY(i, y + amp * (Math.sin(i * 0.35 + a) + 0.6 * Math.sin(i * 0.83 + b) + 0.35 * Math.sin(i * 1.7)));
  return mesh(g, new T.MeshBasicMaterial({ color, fog: false }), 0, 0, z);
}

const DECORS = {
  studio: () => ({ background: gradient([0, "#2b3a42"], [0.6, "#4b6260"], [1, "#1d2628"]), light: [0xffffff, 0xb9c8c4, 1.6, 1.5] }),
  dawn: () => {
    const g = new T.Group(), sun = [0, 3.5, -30], light = { fog: false, transparent: true, depthWrite: false };
    // the sun rises behind the head : the hair stands out against it
    g.add(mesh(new T.PlaneGeometry(17, 17), new T.MeshBasicMaterial({ map: glow(), color: 0xfff0cf, opacity: 0.75, ...light }), sun[0], sun[1], sun[2] - 0.5),
      mesh(new T.CircleGeometry(2.9, 48), new T.MeshBasicMaterial({ color: 0xfff3dc, ...light }), ...sun));
    g.add(hills(0xf0ab86, -27, 0.9, 0.5, 3), hills(0xd98a74, -22, 0.1, 0.45, 5), hills(0xcf8072, -17, -0.35, 0.3, 8));
    g.add(mesh(new T.CircleGeometry(26, 48), flat(0xe0a083), 0, -0.01, 0, -Math.PI / 2));
    const motes = particles(45, [6, 3, 5], 30, 0xfff1cf, 0, true); g.add(motes);
    return { group: g, tick: motes.tick, background: gradient([0, "#ef8a5f"], [0.4, "#f8b58a"], [0.72, "#ffdcb8"], [1, "#f3b590"]), fog: [0xe9a688, 9, 26], light: [0xfff3e6, 0xd8c4c8, 1.65, 1.5] };
  },
  snow: () => {
    const g = new T.Group(), r = rng(42), places = [];
    for (let i = 0; i < 46; i++) { const a = -Math.PI * (0.04 + 0.92 * r()), d = 6.5 + r() * 9; places.push([Math.cos(a) * d, 0, Math.sin(a) * d, 0.55 + r() * 0.55, r() * 6]); }
    g.add(hills(0xa9bfe0, -24, 4.4, 0.9, 3), hills(0x8aa6cf, -19, 2.9, 0.6, 5), pines(places, true));
    const ground = new T.CircleGeometry(26, 48); g.add(mesh(ground, flat(0xeaf2ff), 0, 0, 0, -Math.PI / 2));
    // a lantern, the warm note
    g.add(mesh(new T.CylinderGeometry(0.03, 0.04, 1.5, 6), flat(0x4a3628), -1.15, 0.75, -1.1), mesh(new T.BoxGeometry(0.2, 0.26, 0.2), new T.MeshBasicMaterial({ color: 0xffc56b }), -1.15, 1.6, -1.1), mesh(new T.ConeGeometry(0.2, 0.16, 4), flat(0x4a3628), -1.15, 1.81, -1.1, 0, Math.PI / 4));
    const lamp = new T.PointLight(0xffb45a, 3, 5); lamp.position.set(-1.1, 1.6, -0.8); g.add(lamp);
    const snow = particles(420, [12, 5, 10], 34, 0xffffff, 0.35); g.add(snow);
    return { group: g, tick: snow.tick, background: gradient([0, "#5b7fc0"], [0.45, "#a9c3ea"], [0.62, "#ffe0cf"], [1, "#eaf2ff"]), fog: [0xc9d8f0, 7, 24], light: [0xfff1e2, 0xb8ccf0, 1.7, 1.5] };
  },
  clearing: () => {
    const g = new T.Group(), r = rng(11), places = [], tufts = [];
    for (let i = 0; i < 60; i++) { const a = -Math.PI * (0.02 + 0.96 * r()), d = 6.5 + r() * 9; places.push([Math.cos(a) * d, 0, Math.sin(a) * d, 0.6 + r() * 0.75, r() * 6]); }
    for (let i = 0; i < 260; i++) tufts.push([(r() - 0.5) * 11, 0, -r() * 8 + 0.4, 0.5 + r(), r() * 6, ["#5fa564", "#4b8f58", "#77b56a"][i % 3]]);
    const tuft = new T.ConeGeometry(0.03, 0.22, 3); tuft.translate(0, 0.1, 0);
    const flower = new T.SphereGeometry(0.03, 6, 4); flower.translate(0, 0.2, 0);
    g.add(pines(places, false), mesh(new T.CircleGeometry(26, 40), flat(0x4f8a55), 0, 0, 0, -Math.PI / 2), instances(tuft, flat(0xffffff), tufts),
      instances(flower, flat(0xffffff), tufts.slice(0, 70).map(([x, y, z, s, q], i) => [x + 0.1, y, z, s, q, ["#ffd9ec", "#fff3b0", "#d9e4ff"][i % 3]])));
    const flies = particles(90, [7, 2.6, 6], 60, 0xfff2a0, 0, true); g.add(flies);
    return { group: g, tick: flies.tick, background: gradient([0, "#123b46"], [0.5, "#3f8a7c"], [0.7, "#c5e3a1"], [1, "#3b7a4c"]), fog: [0x6fae90, 6, 19], light: [0xfff4d6, 0x9fd0b4, 1.6, 1.4] };
  }
};

// without decor : the avatar over the page
const NONE = { background: null, light: [0xffffff, 0xc8c8d0, 1.6, 1.5] };

/* The decor `name`, null : none. */
export function makeDecor(name) { return name ? (DECORS[name] || DECORS.studio)() : NONE; }

export function disposeDecor(decor) {
  if (decor.background) decor.background.dispose();
  if (!decor.group) return;
  decor.group.removeFromParent();
  decor.group.traverse((node) => {
    if (node.isInstancedMesh) node.dispose();
    if (node.geometry) node.geometry.dispose();
    if (!node.material) return;
    if (node.material.uniforms) node.material.uniforms.map.value.dispose();
    if (node.material.map) node.material.map.dispose();
    node.material.dispose();
  });
}
