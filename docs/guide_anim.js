/* The moving pictures of the guide. One small 3D engine (WebGL2, no library) and the scenes.
   MODEL is docs/model.json: true shapes and places from design/. Lengths in mm.
   Gripper axes: x to the wearer's right, y to the fingertips, z up. Room: the same way, table top z = 0. */
(() => {
'use strict';
// ------------------------------------------------------------------ matrices, column by column
const mul = (a, b) => { const o = new Array(16); for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) o[c * 4 + r] = a[r] * b[c * 4] + a[4 + r] * b[c * 4 + 1] + a[8 + r] * b[c * 4 + 2] + a[12 + r] * b[c * 4 + 3]; return o; };
const chain = (...m) => m.reduce(mul);
const T = (x, y, z) => [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, x, y, z, 1];
const S = (x, y = x, z = x) => [x, 0, 0, 0, 0, y, 0, 0, 0, 0, z, 0, 0, 0, 0, 1];
const R = (ax, deg) => { const l = Math.hypot(...ax), [x, y, z] = ax.map(v => v / l), a = deg * Math.PI / 180, c = Math.cos(a), s = Math.sin(a), k = 1 - c; return [x * x * k + c, x * y * k + z * s, x * z * k - y * s, 0, x * y * k - z * s, y * y * k + c, y * z * k + x * s, 0, x * z * k + y * s, y * z * k - x * s, z * z * k + c, 0, 0, 0, 0, 1]; };
const X = [1, 0, 0], Y = [0, 1, 0], Z = [0, 0, 1], I = S(1);
const at = (m, p) => [0, 1, 2].map(r => m[r] * p[0] + m[4 + r] * p[1] + m[8 + r] * p[2] + m[12 + r]);
const add = (a, b) => a.map((v, i) => v + b[i]), sub = (a, b) => a.map((v, i) => v - b[i]), sc = (a, k) => a.map(v => v * k);
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2], len = a => Math.hypot(...a), unit = a => sc(a, 1 / (len(a) || 1));
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const mix = (a, b, u) => a.map((v, i) => v + (b[i] - v) * u), lerp = (a, b, u) => a + (b - a) * u;
const clamp = (v, a = 0, b = 1) => Math.min(b, Math.max(a, v)), ease = u => { u = clamp(u); return u * u * (3 - 2 * u); };
const part = (u, a, b) => ease((u - a) / (b - a));                   // 0 before a, 1 after b, soft between
const frame = (z, y, p) => { z = unit(z); y = unit(sub(y, sc(z, dot(y, z)))); const x = cross(y, z); return [...x, 0, ...y, 0, ...z, 0, ...p, 1]; };
const look = (eye, to, up) => { const z = unit(sub(eye, to)), x = unit(cross(up, z)), y = cross(z, x); return [x[0], y[0], z[0], 0, x[1], y[1], z[1], 0, x[2], y[2], z[2], 0, -dot(x, eye), -dot(y, eye), -dot(z, eye), 1]; };
const lens = (fov, asp, n, f) => { const t = 1 / Math.tan(fov * Math.PI / 360); return [t / asp, 0, 0, 0, 0, t, 0, 0, 0, 0, (f + n) / (n - f), -1, 0, 0, 2 * f * n / (n - f), 0]; };

// ------------------------------------------------------------------ WebGL: flat shaded, one hidden canvas for all scenes
const glc = document.createElement('canvas'), gl = glc.getContext('webgl2', {antialias: true, alpha: true, premultipliedAlpha: true});
const mesh = {};
let prog, loc;
function program() {
  const make = (type, text) => { const s = gl.createShader(type); gl.shaderSource(s, text); gl.compileShader(s); if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(s)); return s; };
  prog = gl.createProgram();
  gl.attachShader(prog, make(gl.VERTEX_SHADER, '#version 300 es\nin vec3 p;uniform mat4 V,M;out vec3 w;void main(){vec4 q=M*vec4(p,1.);w=q.xyz;gl_Position=V*q;}'));
  gl.attachShader(prog, make(gl.FRAGMENT_SHADER, '#version 300 es\nprecision highp float;in vec3 w;uniform vec3 L;uniform vec4 C;uniform float F;out vec4 o;void main(){vec3 n=normalize(cross(dFdx(w),dFdy(w)));float l=mix(.5+.55*max(dot(n,L),0.),1.,F);o=vec4(min(C.rgb*l,1.)*C.a,C.a);}'));
  gl.linkProgram(prog); gl.useProgram(prog);
  loc = Object.fromEntries(['V', 'M', 'L', 'C', 'F'].map(n => [n, gl.getUniformLocation(prog, n)]));
}
function upload(name, v, i) {
  const vao = gl.createVertexArray(); gl.bindVertexArray(vao);
  gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer()); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(v), gl.STATIC_DRAW);
  gl.enableVertexAttribArray(gl.getAttribLocation(prog, 'p')); gl.vertexAttribPointer(gl.getAttribLocation(prog, 'p'), 3, gl.FLOAT, false, 0, 0);
  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, gl.createBuffer()); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint16Array(i), gl.STATIC_DRAW);
  mesh[name] = {vao, n: i.length};
}
const bytes = s => Uint8Array.from(atob(s), c => c.charCodeAt(0)).buffer;
function shapes() {
  for (const [k, p] of Object.entries(MODEL.parts)) upload(k, Array.from(new Int16Array(bytes(p.v)), v => v / 100), new Uint16Array(bytes(p.i)));
  const b = [-.5, .5], v = []; for (const x of b) for (const y of b) for (const z of b) v.push(x, y, z);
  upload('box', v, [0, 1, 3, 0, 3, 2, 4, 6, 7, 4, 7, 5, 0, 4, 5, 0, 5, 1, 2, 3, 7, 2, 7, 6, 0, 2, 6, 0, 6, 4, 1, 5, 7, 1, 7, 3]);
  const n = 28, cv = [0, 0, 0, 0, 0, 1], ci = [];                    // cylinder: radius 1, from z = 0 to 1
  const kv = [0, 0, 1, 0, 0, 0], ki = [];                            // cone, tip at z = 1
  for (let k = 0; k < n; k++) { const a = 2 * Math.PI * k / n, c = Math.cos(a), s = Math.sin(a), j = (k + 1) % n; cv.push(c, s, 0, c, s, 1); const p = 2 + 2 * k, q = 2 + 2 * j; ci.push(0, q, p, 1, p + 1, q + 1, p, q, q + 1, p, q + 1, p + 1); kv.push(c, s, 0); ki.push(0, 2 + k, 2 + j, 1, 2 + j, 2 + k); }
  upload('cyl', cv, ci); upload('cone', kv, ki);
  const sv = [], si = [], m = 12; for (let a = 0; a <= m; a++) for (let c = 0; c <= n; c++) { const p = Math.PI * a / m, q = 2 * Math.PI * c / n; sv.push(Math.sin(p) * Math.cos(q), Math.sin(p) * Math.sin(q), Math.cos(p)); if (a < m && c < n) { const o = a * (n + 1) + c; si.push(o, o + n + 1, o + 1, o + 1, o + n + 1, o + n + 2); } }
  upload('ball', sv, si);
  upload('tri', [0, 0, 0, 1, 0, 0, 0, 1, 0], [0, 1, 2]);
  const squares = (name, list) => { const q = [], f = []; for (const [x, y, w, h] of list) { const o = q.length / 3; q.push(x, y, 0, x + w, y, 0, x + w, y + h, 0, x, y + h, 0); f.push(o, o + 1, o + 2, o, o + 2, o + 3); } upload(name, q, f); };
  const c = MODEL.side / 6;
  for (const [id, k] of Object.entries(MODEL.markers)) squares('id' + id, k.rows.flatMap((row, r) => [...row].map((b, q) => b === '1' && [(q - 3) * c, (2 - r) * c, c, c]).filter(Boolean)));
  const sq = []; for (let r = 0; r < 6; r++) for (let q = 0; q < 8; q++) if ((r + q) % 2 === 0) sq.push([(q - 4) * 30, (2 - r) * 30, 30, 30]);
  squares('board', sq);
  squares('dots', sq.length ? Array.from({length: 48}, (_, k) => [k % 8, k >> 3]).filter(([q, r]) => (r + q) % 2).map(([q, r]) => [(q - 4) * 30 + 4, (2 - r) * 30 + 4, 22, 22]) : []);
}
const rgb = c => { const n = parseInt(c.slice(1), 16); return [n >> 16 & 255, n >> 8 & 255, n & 255].map(v => v / 255); };
function render(list, view, w, h) {
  if (glc.width < w || glc.height < h) { glc.width = Math.max(glc.width, w); glc.height = Math.max(glc.height, h); }
  gl.viewport(0, 0, w, h); gl.enable(gl.SCISSOR_TEST); gl.scissor(0, 0, w, h);
  gl.clearColor(0, 0, 0, 0); gl.enable(gl.DEPTH_TEST); gl.depthMask(true); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
  gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
  gl.uniformMatrix4fv(loc.V, false, view.vp); gl.uniform3fv(loc.L, unit(add(unit(sub(view.eye, view.to)), [-.25, 0, .7])));
  for (const pass of [0, 1]) {
    gl.depthMask(!pass);
    for (const d of list) { if ((d.a < 1) !== !!pass) continue; const m = mesh[d.k]; gl.bindVertexArray(m.vao); gl.uniformMatrix4fv(loc.M, false, d.m); gl.uniform4fv(loc.C, [...rgb(d.c), d.a]); gl.uniform1f(loc.F, d.f || 0); gl.drawElements(gl.TRIANGLES, m.n, gl.UNSIGNED_SHORT, 0); }
  }
}

// ------------------------------------------------------------------ things to draw. G collects them
const VIVE = '#e2574c', CUBE = '#1f9d89', GOLD = '#c9a23a', DARK = '#3a3f47', WOOD = '#c9b79c';
class Scene {
  constructor() { this.list = []; this.labels = []; this.view = null; this.inset = null; this.note = ''; this.over = null; }
  put(k, m, c = '#999999', a = 1, f = 0) { this.list.push({k, m, c, a, f}); return this; }
  box(p, s, c, a, m = I) { return this.put('box', chain(m, T(...p), S(...s)), c, a); }
  rod(p, q, r, c, a = 1, f = 0) { const d = sub(q, p), L = len(d); if (L < 1e-6) return this; return this.put('cyl', chain(frame(d, Math.abs(d[2] / L) > .9 ? Y : Z, p), S(r, r, L)), c, a, f); }
  arrow(p, q, r, c, a = 1) { const d = sub(q, p), L = len(d); if (L < 1) return this; const h = Math.min(r * 5, L * .5), e = add(p, sc(d, 1 - h / L)); this.rod(p, e, r, c, a, .6); return this.put('cone', chain(frame(d, Math.abs(d[2] / L) > .9 ? Y : Z, e), S(r * 2.4, r * 2.4, h)), c, a, .6); }
  tri(a, b, c, col, al) { const u = sub(b, a), v = sub(c, a), n = unit(cross(u, v)); return this.put('tri', [...u, 0, ...v, 0, ...n, 0, ...a, 1], col, al, 1); }
  tube(pts, r, c) { for (let k = 1; k < pts.length; k++) { this.rod(pts[k - 1], pts[k], r, c); this.put('ball', chain(T(...pts[k]), S(r)), c); } return this; }
  label(p, text, dx = 0, dy = -34, c = null) { this.labels.push({p, text, dx, dy, c}); return this; }
  cam(eye, to, fov = 32, up = Z) { this.view = {eye, to, fov, up}; return this; }
}
const faceOf = (hand, name) => name === 'inner' ? (hand === 'right' ? 'left' : 'right') : name === 'outer' ? (hand === 'right' ? 'right' : 'left') : name;
const idOf = (hand, face) => +Object.keys(MODEL.markers).find(i => MODEL.markers[i].hand === hand && MODEL.markers[i].face === face);
const side = hand => hand === 'right' ? 1 : -1;
const FOOT = [[18.5, 8.6], [18.5, -9.5]];                            // the two camera-foot screws, design/bracket
function sticker(G, M, id, a = 1) { G.put('box', chain(M, S(43.6, 43.6, .1)), '#ffffff', a, .5); G.put('id' + id, chain(M, T(0, 0, .25)), '#111417', a); }
function screwM4(G, M, x, y, top, length) { G.put('cyl', chain(M, T(x, y, top), S(3.5, 3.5, 4)), GOLD); G.put('cyl', chain(M, T(x, y, top - length), S(2, 2, length)), GOLD); }
function tripodScrew(G, M, hand, back = 0) { const K = chain(M, MODEL.tracker[hand]); /* +z points out of the seat, down */ G.put('cyl', chain(K, T(0, 0, -5 + back), S(3.1, 3.1, 12.7)), GOLD); G.put('cyl', chain(K, T(0, 0, 7.7 + back), S(4.75, 4.75, 6.35)), GOLD); }
/* one gripper. o: jaw (deg), bracket and tracker (matrix put before their own place, or false), ids (list, default all) */
function gripper(G, M, o = {}) {
  const h = o.hand || 'right', s = side(h), a = o.a ?? 1, C = MODEL.parts;
  for (const k of ['base', 'saddle_' + h, 'camera', 'cube']) G.put(k, M, C[k].c, a);
  for (const [k, q] of [['claw_right', 1], ['claw_left', -1]]) G.put(k, chain(M, T(q * MODEL.jaw_x, 0, 0), R(Z, -q * (o.jaw ?? 12)), T(-q * MODEL.jaw_x, 0, 0)), C[k].c, a);
  for (const [id, m] of Object.entries(MODEL.markers)) if (m.hand === h && (!o.ids || o.ids.includes(+id))) sticker(G, chain(M, MODEL.frames[m.face], T(0, 0, .15)), id, a);
  if (o.bracket !== false) { G.put('bracket_' + h, chain(M, o.bracket || I), C.bracket_right.c, a); if (!o.loose) for (const [x, y] of FOOT) screwM4(G, M, s * x, y, 9, 16); }
  for (const [x, y] of FOOT) screwM4(G, M, -s * x, y, 5, 12);
  if (o.tracker !== false) { G.put('tracker', chain(M, o.tracker || I, MODEL.tracker[h]), C.tracker.c, a); if (!o.loose) tripodScrew(G, M, h); }
}
const seat = (M, h) => at(chain(M, MODEL.tracker[h]), [0, 0, 0]), dome = (M, h) => at(chain(M, MODEL.tracker[h]), [0, 0, -22]);
const cubeAt = M => at(M, MODEL.cube);
/* which marker faces look at the eye, seen less flat than about 70 degrees */
function seen(M, hand, eye) { return Object.entries(MODEL.markers).filter(([, m]) => m.hand === hand).filter(([, m]) => { const F = chain(M, MODEL.frames[m.face]), c = [F[12], F[13], F[14]]; return dot([F[8], F[9], F[10]], unit(sub(eye, c))) > .35; }).map(([i]) => +i); }

// the table with everything on it
const REST = 57, HOME = T(70, 40, REST), EYE = [0, -270, 470], LOOK = [20, 60, 20];
const CAMERA = {eye: EYE, to: LOOK, fov: 85, up: Z};                 // the real lens: about 85 degrees up and down
const BAR = -360;                                                      // the stand and its arm
function headCamera(G, o = {}) {
  const M = frame(sub(EYE, LOOK), Z, EYE);
  G.box([0, 0, 24], [130, 34, 40], '#2b3036', 1, M);
  for (const x of [-32, 32]) { G.put('cyl', chain(M, T(x, 0, -2), S(11, 11, 7)), '#11161a'); G.put('cyl', chain(M, T(x, 0, -3), S(7, 7, 2)), '#5a8fb8'); }
  if (o.stand !== false) { G.rod([-300, BAR, -750], [-300, BAR, 570], 14, '#6f7a86'); G.rod([-300, BAR, 545], [40, BAR, 545], 11, '#6f7a86'); G.rod([0, BAR, 545], at(M, [0, 0, 44]), 9, '#6f7a86'); G.put('cyl', chain(T(-300, BAR, -750), S(190, 190, 26)), '#565f69'); }
  if (o.reference !== false) { const K = chain(T(-180, BAR, 562 + (o.dz || 0)), R(X, 180)); G.put('tracker', K, DARK); G.box([-180, BAR, 557 + (o.dz || 0)], [40, 30, 10], VIVE); }
  return M;
}
function table(G, o = {}) {
  G.box([0, 60, -16], [1100, 760, 32], WOOD);
  if (o.legs) for (const [x, y] of [[-510, -280], [510, -280], [-510, 400], [510, 400]]) G.box([x, y, -390], [50, 50, 720], '#a8977c');
  if (o.board !== false) { const B = chain(T(-250, 110, 2), R(Z, 8)); G.box([0, 0, 0], [297, 210, 4], '#ffffff', 1, B); G.put('board', chain(B, T(0, 0, 2.6)), '#15191c'); G.put('dots', chain(B, T(0, 0, 2.6)), '#5d656b'); for (const [x, y] of [[-148, 0], [148, 0], [0, 105], [0, -105]]) G.box([x, y, 2.6], [x ? 26 : 60, x ? 60 : 26, 1], '#d9a04a', 1, B); }
  if (o.home !== false) for (const [p, s] of [[[118, 30, 18], [22, 90, 36]], [[22, 30, 18], [22, 90, 36]], [[70, 82, 9], [60, 16, 18]]]) G.box(p, s, '#4d7f73');
}
const twist = (M, u, turns = 5, deg = 30) => chain(M, R(Y, deg * Math.sin(2 * Math.PI * turns * u) * Math.min(1, 12 * u, 12 * (1 - u))));
const shot = (a, b, u) => ({eye: mix(a.eye, b.eye, u), to: mix(a.to, b.to, u), fov: lerp(a.fov, b.fov, u), up: Z});
const WIDE = {eye: [760, -960, 700], to: [-20, -90, 190], fov: 36, up: Z}, NEAR = {eye: [440, -400, 330], to: [60, 20, 90], fov: 36, up: Z};

// ------------------------------------------------------------------ the scenes: steps [seconds, words], draw(G, step, u, tab, seconds)
const DEFS = {};

DEFS.idea = {alt: 'The camera measures the marker cube, the base stations measure the tracker; both give the place of the gripper base',
  steps: () => [[5, 'The <b>head camera</b> reads the marker cube. That gives one answer: where is the gripper?'], [5, 'The <b>base stations</b> sweep the room with infrared light, and the tracker on the same gripper works out where it is. That gives a second answer.'], [5, 'Both answers are carried to the <b>same point</b>, the gripper base, and to the <b>same moment</b>.'], [5, 'The distance between the two answers is the result. It is drawn much too large here.']],
  draw(G, i, u, tab, t) {
    table(G); headCamera(G); const M = chain(T(60 + 25 * Math.sin(t * .7), 40, 120 + 15 * Math.sin(t)), R(Z, 10 * Math.sin(t * .5)));
    const both = i >= 2; gripper(G, M, {a: both ? .22 : 1}); const c = cubeAt(M), d = dome(M, 'right'), b = at(M, [0, 0, 0]);
    if (i === 0 || both) { G.rod(EYE, c, 2.4, CUBE, .9, 1); if (!both) G.label(c, 'marker cube', -70, 30, 'cube').label(EYE, 'head camera', 0, -44); }
    if (i === 1 || both) for (const p of [[-1500, 1300, 1250], [1500, 1300, 1250]]) { const near = add(d, sc(sub(p, d), .42)); G.rod(near, d, 2.4, VIVE, .9, 1); if (i === 1) { const w = 60 * Math.sin(t * 5); G.tri(near, add(d, [w - 26, 0, 90]), add(d, [w + 26, 0, -90]), VIVE, .22); } }
    if (i === 1) G.label(d, 'tracker', 60, -30, 'br').label(add(d, [250, 214, 200]), 'light from two stations', 30, -20, 'br');
    if (both) { const off = i === 3 ? part(u, 0, .3) * 34 : 0, p = add(b, [-off, 0, off * .4]), q = add(b, [off, 0, 0]); G.put('ball', chain(T(...p), S(9)), CUBE); G.put('ball', chain(T(...q), S(9)), VIVE); G.rod(c, p, 2.4, CUBE, .9, 1); G.rod(d, q, 2.4, VIVE, .9, 1); if (i === 2) G.label(b, 'gripper base', 90, 40); else { G.rod(p, q, 1.6, '#d98b1a', 1, 1); G.label(mix(p, q, .5), 'this distance', 110, 46); } }
    const a = part(i === 2 ? u : i > 2 ? 1 : 0, 0, .3); G.cam(mix([560, -760, 480], [330, -330, 320], a), mix([20, -90, 190], [80, 0, 150], a), 38);
  }};

DEFS.stickers = {alt: 'The cube of the gripper with its five markers, one side after the other', tabs: ['Right gripper', 'Left gripper'],
  steps: tab => { const h = tab ? 'left' : 'right'; return [['back', 'Back', 'up'], ['top', 'Top', 'to the fingertips'], ['inner', 'Inner side, towards the other hand', 'up'], ['outer', 'Outer side', 'up'], ['under', 'Under side, towards the forearm', 'away from the gripper base']].map(([f, n, e]) => [4.5, `${n}: <b>marker ${idOf(h, faceOf(h, f))}</b>. The marked edge points <b>${e}</b>.`]); },
  draw(G, i, u, tab) {
    const h = tab ? 'left' : 'right', names = ['back', 'top', 'inner', 'outer', 'under'].map(f => faceOf(h, f)), ids = names.map(f => idOf(h, f));
    gripper(G, I, {hand: h, bracket: false, tracker: false, ids: ids.slice(0, i)});
    const eye = f => ({back: [side(h) * -.22, -1, .3], top: [side(h) * -.16, -.62, 1], left: [-1, -.42, .22], right: [1, -.42, .22], under: [side(h) * .16, -.78, -1]})[f];
    const from = i ? eye(names[i - 1]) : eye('back'), d = unit(mix(unit(from), unit(eye(names[i])), part(u, 0, .28)));
    const F = chain(I, MODEL.frames[names[i]]), fly = part(u, .22, .55);
    if (u > .1) sticker(G, chain(F, T(0, 0, .2 + 70 * (1 - fly))), ids[i], 1);
    G.cam(add(MODEL.cube, sc(d, 235)), add(MODEL.cube, [0, 6, 0]), 36);
    if (fly > .95) { const K = chain(F, T(0, 0, 2)); G.box([0, 20.6, .4], [38, 2.4, 1.2], '#d98b1a', 1, K); G.arrow(at(K, [0, 23, 1]), at(K, [0, 46, 1]), 1.5, '#d98b1a'); G.label(at(K, [0, 46, 1]), 'marked edge', 0, -16, 'warn'); }
  }};

DEFS.bracket = {alt: 'Fitting the bracket and the tracker, step by step', tabs: ['Right gripper', 'Left gripper'],
  steps: tab => [[3, 'Hold the gripper <b>upside down</b>. The nuts lie loose in their pockets; this way they stay in.'], [3.5, `Take out the two camera-foot screws on the <b>outer</b> side: the ${tab ? 'left' : 'right'} one of each pair. The other two stay in and hold the camera.`], [3.5, 'Push the camera cable back. Slide the bracket in from the side, about 5 mm away from the camera foot.'], [2.5, 'Let it down onto the foot. Its lip goes over the outer edge.'], [4, 'Two screws <b>M4 × 16</b>, first by hand, then tighten until snug. <b>Never longer.</b>'], [4, 'Open and close the claws over the full range. If they rub, a screw is too long: take it out.'], [4, 'Turn the gripper back. Set the tracker on the plate: pin in its small hole, <b>USB-C side towards you</b>.'], [3.5, 'The 1/4" screw from below, hand-tight plus a little.'], [3.5, 'Lead the USB cable away from the cube and tie it to the slot in the arm.']],
  draw(G, i, u, tab) {
    const h = tab ? 'left' : 'right', s = side(h), over = i === 0 ? part(u, .25, .85) : i < 6 ? 1 : i === 6 ? 1 - part(u, 0, .35) : 0;
    const M = R(Y, 180 * over * s), slide = i === 2 ? 1 - part(u, .1, .9) : 0, high = i === 2 ? 5 : i === 3 ? 5 * (1 - part(u, .2, .7)) : 0;
    const on = i >= 6, tr = i > 6 ? 0 : 1 - part(u, .45, .95);
    gripper(G, M, {hand: h, loose: true, jaw: i === 5 ? 20 - 20 * Math.cos(u * 4 * Math.PI) : 0, bracket: i >= 2 ? T(s * 62 * slide, 0, high) : false, tracker: i >= 6 && (i > 6 || u > .4) ? chain(MODEL.tracker[h], T(0, 0, -45 * tr), inverse(MODEL.tracker[h])) : false});
    if (i <= 1) { const out = i ? part(u, .2, .8) : 0; if (out < 1) for (const [x, y] of FOOT) screwM4(G, M, s * x, y, 5 + 42 * out, 12); if (i && out > .05 && out < 1) G.label(at(M, [s * 18.5, 0, 9 + 42 * out]), 'old screws out', s * 80, 30); }
    if (i >= 4) { const inn = i > 4 ? 0 : 1 - part(u, .1, .75); for (const [x, y] of FOOT) screwM4(G, M, s * x, y, 9 + 42 * inn, 16); if (i === 4) G.label(at(M, [s * 18.5, 0, 12 + 42 * inn]), 'M4 × 16', s * 80, 30); }
    if (i === 2) G.label(at(M, [s * (45 + 62 * slide), 0, 25]), 'bracket', s * -40, 60, 'br');
    if (i >= 7) { const b = i > 7 ? 0 : 1 - part(u, .1, .8); tripodScrew(G, M, h, 42 * b); if (i === 7) G.label(at(chain(M, MODEL.tracker[h]), [0, 0, 14 + 42 * b]), '1/4" × 1/2"', s * 70, 26); }
    if (i === 6 && u > .5) { const K = chain(M, MODEL.tracker[h], T(0, 0, -45 * tr)); G.label(at(K, [0, 41, -8]), 'USB-C side', s * -30, 40, 'br'); }
    if (i === 8) { const K = chain(M, MODEL.tracker[h]), g = part(u, .1, .8), pts = [at(K, [0, 40, -9]), at(K, [0, 62, -7]), at(M, [s * 76, -34, 44]), at(M, [s * 72, -14, 43]), at(M, [s * 96, -20, 10]), at(M, [s * 120, -70, -50])]; G.tube(pts.slice(0, 2 + Math.round(g * 4)), 2.2, '#23272b'); if (g > .7) { G.box([s * 70.5, -6.5, 43.5], [7, 14, 9], '#d98b1a', 1, M); G.label(at(M, [s * 70, -6, 40]), 'cable tie', s * 70, 34); } }
    const low = [s * -285, -120, -120], high_ = [s * 300, -140, 150], v = i === 0 ? 1 - part(u, .25, .85) : i < 6 ? 0 : i === 6 ? part(u, 0, .4) : 1;
    G.cam(add(mix(low, high_, v), [0, -900 * v * (1 - v), 0]), mix([s * -30, -6, -30], [s * 34, -8, 36], v), 38);
  }};
function inverse(m) { const r = [m[0], m[4], m[8], 0, m[1], m[5], m[9], 0, m[2], m[6], m[10], 0], p = [m[12], m[13], m[14]]; return [...r, ...[0, 1, 2].map(k => -dot([m[k * 4], m[k * 4 + 1], m[k * 4 + 2]], p)), 1]; }

// the room: stations over 2 m above the floor (floor at -750)
const LEFTFRONT = [-1700, 1500, 1400], RIGHTFRONT = [1700, 1500, 1400], RIGHTREAR = [1700, -1500, 1400];
function station(G, p, to, big = 1) { const K = frame(sub(to, p), Z, p); G.box([0, 0, 0], [78 * big, 84 * big, 66 * big], '#20252a', 1, K); G.put('cyl', chain(K, T(0, 0, 33 * big), S(30 * big, 30 * big, 3)), '#5a2f2b'); return K; }
function room(G, person = [0, -760]) {
  G.box([0, 0, -760], [3700, 3300, 20], '#9aa3a0', .35); G.box([0, 1660, 400], [3700, 20, 2300], '#9aa3a0', .18);
  table(G, {legs: true, board: false, home: false});
  if (person) { const [x, y] = person; G.put('cyl', chain(T(x, y, -740), S(170, 120, 1150)), '#7d8791'); G.put('ball', chain(T(x, y, 560), S(105, 115, 130)), '#7d8791'); }
}
DEFS.stations = {alt: 'Where the base stations go, and why not in opposite corners',
  steps: () => [[4.5, 'One station in each <b>front</b> corner, higher than 2 m, on a wall, a beam or a clamped heavy pole. Front = the wall you look at.'], [4.5, 'Tilt both <b>25 to 35° down</b>, towards the table. Less than 7 m away.'], [5, 'Both stations see both trackers, also when you move. Each station has its own channel.'], [6, '<b>Not like this:</b> with opposite corners your body hides the rear station from the left tracker.']],
  draw(G, i, u, tab, t) {
    room(G); const bad = i === 3, sway = 60 * Math.sin(t * 1.3), hands = [T(-190 + sway, -120, 330), T(190 + sway, -120, 330)];
    hands.forEach((M, k) => gripper(G, chain(M, S(1.6)), {hand: k ? 'right' : 'left'}));
    const sts = bad ? [LEFTFRONT, RIGHTREAR] : [LEFTFRONT, RIGHTFRONT];
    sts.forEach((p, k) => { const drop = i === 0 ? 260 * (1 - part(u, .1 + .25 * k, .45 + .25 * k)) : 0; if (i === 0 && u < .1 + .25 * k) return; station(G, add(p, [0, 0, drop]), [0, 0, 150], 2.6); G.label(p, `station ${k + 1}`, 0, -30, 'br'); });
    if (i === 1) for (const p of sts) { const f = [p[0] * .35, p[1] * .35, p[2]], d = [0, 0, 150], q = add(p, sc(sub(d, p), .65)); G.rod(p, f, 5, '#8a949c', .9, 1); G.rod(p, q, 6, VIVE, .9, 1); if (p[0] > 0) G.label(mix(f, q, .5), '25 to 35°', 30, 0); }
    if (i >= 2) sts.forEach((p, k) => { const a = t * 2.4 + k * 1.5, w = 900 * Math.sin(a), c = [w, p[1] > 0 ? -300 : 300, 200]; G.tri(p, add(c, [-60, 0, 500]), add(c, [60, 0, -500]), VIVE, .16);
      hands.forEach((M, j) => { const d = at(M, [side(j ? 'right' : 'left') * 113, 24, 100]), hid = bad && k === 1 && j === 0, e = hid ? add(p, sc(sub(d, p), .72)) : d; G.rod(p, e, hid ? 7 : 5, hid ? '#d92f1f' : CUBE, .85, 1); if (hid) G.label(e, 'hidden by your body', 60, -40, 'br'); }); });
    if (i === 0) G.label([0, 1640, 900], 'front wall', 0, 0);
    G.label([0, -760, 690], 'you', 0, -16);
    const a = bad ? part(u, 0, .3) : 0; G.cam(mix([3300, -3500, 3300], [-2400, -3900, 3500], a), [0, 150, 200], 42);
  }};

DEFS.tests = {alt: 'The still test and the knock test', tabs: ['Still test', 'Knock test'],
  steps: tab => tab ? [[4, 'Log 30 s. Nobody touches anything.'], [3.5, 'Push <b>one</b> station <b>20 mm</b> sideways.'], [4, 'Log 30 s more.'], [3.5, 'Put it back on its mark. The log ends after 90 s in all.']] : [[5, 'All three trackers lie still on the heavy table, seen by both stations. <b>10 minutes.</b> Nobody touches them.'], [6, 'In the second half somebody walks around the table.']],
  draw(G, i, u, tab, t) {
    if (!tab) {
      const a = i ? lerp(-.2, 1.2, u) * Math.PI * 1.1 - .6 : 0, w = i ? [900 * Math.cos(a), 60 + 900 * Math.sin(a) * (Math.sin(a) > 0 ? .72 : 1)] : null; room(G, w);
      for (const p of [LEFTFRONT, RIGHTFRONT]) { station(G, p, [0, 0, 150], 2.6); for (const x of [-260, 0, 260]) G.rod(p, [x, 0, 60], 3, CUBE, .35, 1); }
      for (const x of [-260, 0, 260]) G.put('tracker', chain(T(x, 0, 4), R(X, 180), S(2.2)), DARK); G.label([0, 0, 90], 'three trackers, do not touch', 0, -46);
      G.note = i ? `${Math.round(5 + 5 * u)} of 10 minutes` : `${Math.round(5 * u)} of 10 minutes`; G.cam([1900, -3700, 2700], [0, 250, 420], 42); return;
    }
    const push = i === 0 ? 0 : i === 1 ? part(u, .25, .7) * 20 : i === 2 ? 20 : 20 * (1 - part(u, .25, .7)), p = [push, 0, 60];
    G.box([0, 20, 6], [330, 150, 12], WOOD); G.box([0, 105, 90], [420, 20, 330], '#9aa3a0', .4); station(G, p, [push, -300, -70]);
    G.box([-39, -52, 12.6], [2, 30, 1], '#d92f1f'); G.label([-39, -60, 12], 'mark', -46, 20); for (let k = 0; k <= 10; k++) G.box([-39 + k * 10, -62, 12.6], [1, k % 5 ? 8 : 16, 1], '#22282c');
    if (i === 1 || i === 3) G.arrow([i === 1 ? -115 : 150, -20, 70], [i === 1 ? -50 + push : 60 + push, -20, 70], 4, '#d98b1a');
    G.label(add(p, [0, 0, 60]), push > .5 ? `${Math.round(push)} mm` : 'station', 0, -26, 'br');
    G.note = `${Math.round([30 * u, 30, 30 + 30 * u, 60 + 30 * u][i])} of 90 s`; G.cam([190, -430, 260], [10, 0, 55], 34);
  }};

/* Stops of the calibration board. The cells of the map fill by the rule of calib_camera.py: 20 corners from 3 pictures. */
const FOCAL = 651, STOPS = (() => {
  const o = [], r = n => { const v = Math.sin(n * 127.1) * 43758.5453; return v - Math.floor(v); };
  for (let k = 0; k < 60; k++) {
    const c = (k < 12 ? [5, 6, 1, 2, 9, 10, 4, 7, 5, 6, 1, 10] : k < 24 ? [0, 3, 11, 8, 0, 3, 11, 8, 0, 3, 11, 8] : [5, 0, 6, 3, 9, 4, 11, 1, 7, 8, 2, 10])[k % 12];   // field of the picture, 4 x 3
    const z = k < 24 ? 330 + 90 * r(k + 3) : 300 + 400 * r(k + 3), tilt = 45 * r(k + 90) * (k < 24 ? .5 : 1), dir = 2 * Math.PI * r(k + 200);
    const x = (c % 4 + .5) * 480 - 960 + 90 * (r(k) - .5), y = 600 - ((c / 4 | 0) + .5) * 400 + 70 * (r(k + 50) - .5);
    o.push(chain(T(x * z / FOCAL, y * z / FOCAL, -z), R([Math.cos(dir), Math.sin(dir), 0], tilt), R(Z, 40 * (r(k + 7) - .5))));
  }
  return o; })();
const CORNERS = Array.from({length: 35}, (_, k) => [(k % 7 - 3) * 30, ((k / 7 | 0) - 2) * 30, 0]);
const CELLS = (() => { let c = Array(12).fill(0), n = Array(12).fill(0); return STOPS.map(s => { const hit = Array(12).fill(0); for (const q of CORNERS) { const p = at(s, q), x = 960 + FOCAL * p[0] / -p[2], y = 600 - FOCAL * p[1] / -p[2]; if (x >= 0 && x < 1920 && y >= 0 && y < 1200) hit[(y / 400 | 0) * 4 + (x / 480 | 0)]++; } c = c.map((v, k) => v + hit[k]); n = n.map((v, k) => v + (hit[k] ? 1 : 0)); return {c, n}; }); })();
DEFS.board = {alt: 'The calibration board moves through the camera picture; a map shows which parts of the picture are covered',
  steps: () => [[7, 'This is the picture of the head camera. Hold the board still for <b>1 second at each place</b>, then go to the next one. Shown faster here.'], [7, 'Go into <b>all four corners</b>. A field turns green when it has enough board corners: 20, from 3 stops.'], [14, 'Also nearer and farther (0.3 to 0.7 m) and <b>tilted up to 45°</b>. At least <b>60 stops</b>.']],
  draw(G, i, u) {
    const k = i === 0 ? 11.99 * u : i === 1 ? 12 + 11.99 * u : 24 + 35.99 * u, n = Math.floor(k), go = part(k - n, 0, .5), a = STOPS[Math.max(0, n - 1)], b = STOPS[n], m = go < 1 ? a.map((v, j) => lerp(v, b[j], go)) : b;
    G.box([0, 0, -3], [297, 210, 4], '#ffffff', 1, m); G.put('board', m, '#15191c'); G.put('dots', m, '#4a5157'); G.view = {eye: [0, 0, 0], to: [0, 0, -1], fov: 85.3, up: Y, asp: 1.6};
    const have = go < 1 ? (n ? CELLS[n - 1] : {c: Array(12).fill(0), n: Array(12).fill(0)}) : CELLS[n], full = have.c.map((c, j) => c >= 20 && have.n[j] >= 3);
    G.note = `stop ${n + 1} of 60, ${full.filter(Boolean).length} of 12 fields full`;
    G.under = (c, w, h) => { c.fillStyle = '#59646a'; c.fillRect(0, 0, w, h); };
    G.over = (c, w, h, px) => { c.lineWidth = px; c.font = `600 ${12 * px}px "Segoe UI",Ubuntu,Arial`; c.textAlign = 'left'; for (let j = 0; j < 12; j++) { const x = (j % 4) * w / 4, y = (j / 4 | 0) * h / 3; c.fillStyle = full[j] ? 'rgba(70,200,160,.30)' : have.c[j] ? 'rgba(230,170,60,.20)' : 'rgba(0,0,0,0)'; c.fillRect(x, y, w / 4, h / 3); c.strokeStyle = 'rgba(255,255,255,.55)'; c.strokeRect(x, y, w / 4, h / 3); c.fillStyle = '#fff'; c.fillText(full[j] ? '✓ full' : `${have.c[j]} corners`, x + 7 * px, y + 17 * px); } };
  }};

const PIP = true;
DEFS.setup = {alt: 'The measuring place: camera on a stand, reference tracker, calibration board, home blocks, gripper',
  steps: () => [[4, 'The head camera on a <b>heavy stand</b>, looking at the table the way a head would.'], [4, 'The third tracker (<code>reference</code>) clamped to the <b>same stand</b>, seen by both stations.'], [4.5, 'The calibration board <b>taped to the table</b>, inside the camera picture. Never touch it again.'], [5, 'Screw blocks on the table as <b>home</b>: the gripper always lands in the same place.'], [5, 'Ready. <b>From now on nobody touches</b> the stations, the stand or the board.']],
  draw(G, i, u, tab, t) {
    const inn = part(u, 0, .6); table(G, {legs: true, board: i > 2 || (i === 2 && u > .15), home: i >= 3}); headCamera(G, {reference: i >= 1, dz: i === 1 ? 160 * (1 - inn) : 0});
    if (i >= 3) gripper(G, i === 3 ? chain(T(0, 0, 170 * (1 - part(u, .3, .8))), HOME) : HOME); if (i === 0) G.label(EYE, 'head camera', 70, -40); if (i === 1) G.label([-180, BAR, 600], 'reference tracker', -20, -50, 'br'); if (i === 2) G.label([-250, 110, 0], 'taped down', 0, -60); if (i === 3) G.label([70, 80, 20], 'home', 60, -90, 'cube');
    if (i === 4) { for (const x of [-1500, 1500]) for (const p of [dome(HOME, 'right'), [-180, BAR, 600]]) G.rod(add(p, sc(sub([x, 1300, 1250], p), .5)), p, 3, CUBE, .5, 1); G.label([-180, BAR, 600], 'do not touch', -20, -40, 'br').label([-250, 110, 0], 'do not touch', -10, -50, 'br'); }
    const a = .35 * Math.sin(t * .25); G.cam([1250 * Math.cos(-.75 + a), -80 + 1250 * Math.sin(-.75 + a) * 1.2, 850], [-60, -120, 120], 40); if (i >= 2) G.inset = CAMERA;
  }};

const TAKE = [[3, 'Start the <b>logger</b> on the PC. Wait 5 s.', 5, 'logger'], [4, 'Start the <b>camera</b>. <b>Wait 20 s.</b> Some recordings have no usable time at the start.', 20, 'wait'], [3, 'Gripper in <b>home</b>. 5 s still.', 5, 'home'], [2.5, '<b>Five quick twists</b> of the wrist, about two per second, cube in view.', 2.5, 'twist'], [4.5, 'The work of this take, first half.', 30, 'work'], [2.5, 'In the middle: <b>five twists</b> again. They test the clock match.', 2.5, 'twist'], [4.5, 'The work, second half.', 30, 'work'], [2.5, '<b>Five twists</b> at the end.', 2.5, 'twist'], [3, 'Back into <b>home</b>. 5 s still.', 5, 'home'], [3, 'Stop the <b>camera</b>. Wait 5 s. Stop the <b>logger</b> with Ctrl-C.', 5, 'logger']];
const wander = u => chain(T(70 + 150 * Math.sin(2 * Math.PI * u), 70 + 70 * Math.sin(4 * Math.PI * u), REST + 75 + 45 * Math.sin(6 * Math.PI * u)), R(Z, 22 * Math.sin(2 * Math.PI * u)), R(X, 14 * Math.sin(4 * Math.PI * u)));
DEFS.take = {alt: 'One recording from start to end: logger, camera, wait, home, twists, work, twists, work, twists, home, stop',
  steps: () => TAKE.map(([s, w]) => [s, w]),
  draw(G, i, u) {
    const up = chain(T(0, 0, 75), HOME), M = i < 3 ? HOME : i === 3 || i === 7 ? (u < .08 ? HOME : twist(up, (u - .08) / .92)) : i === 5 ? twist(up, u) : i === 4 || i === 6 ? (m => m)(wander(u)) : i === 8 ? chain(T(0, 0, 75 * (1 - part(u, 0, .4))), HOME) : HOME;
    const soft = i === 4 || i === 6 ? Math.min(part(u, 0, .12), 1 - part(u, .88, 1)) : 1, N = soft < 1 ? M.map((v, k) => lerp(up[k], v, soft)) : M;
    table(G); headCamera(G); gripper(G, N); G.cam(NEAR.eye, NEAR.to, 40); G.inset = CAMERA;
    const s = seen(N, 'right', EYE); G.note = {logger: i ? 'camera off, logger stops 5 s later' : 'logger on, camera off', wait: `wait ${Math.ceil(20 * (1 - u))} s`, home: `still ${Math.ceil(5 * (1 - u))} s`, twist: `twist ${Math.min(5, 1 + Math.floor(5 * u))} of 5`, work: `markers in view: ${s.join(', ')}`}[TAKE[i][3]];
    const total = TAKE.reduce((a, b) => a + b[0], 0), done = TAKE.slice(0, i).reduce((a, b) => a + b[0], 0) + u * TAKE[i][0];
    G.over = (c, w, h, px) => { const y = h - 20 * px, H = 9 * px; let x = 12 * px; const W = w - 24 * px; for (const [s, , , k] of TAKE) { const q = W * s / total; c.fillStyle = {logger: '#7d8791', wait: '#b7c0bd', home: CUBE, twist: VIVE, work: '#b7c0bd'}[k]; c.fillRect(x, y, q - px, H); x += q; } c.fillStyle = '#d98b1a'; c.fillRect(12 * px + W * done / total - 1.5 * px, y - 6 * px, 3 * px, H + 12 * px); };
  }};

const LENS = add(EYE, [-32, 0, 0]), AWAY = unit([.05, 1, -.72]);
const LAYOUT = [[0, 0], [0, 50], [0, -50], [-75, -45], [-85, 0], [-75, 45], [0, 0]];  // [fingertips up, turned left] in degrees, one after the other
const turnLayout = u => { const n = LAYOUT.length - 1, k = Math.min(n - 1, Math.floor(u * n)); return mix(LAYOUT[k], LAYOUT[k + 1], ease(u * n - k)); };
DEFS.checks = {alt: 'The check takes', tabs: ['layout', 'placements', 'refit and control', 'ruler across', 'ruler away', 'axes'],
  steps: tab => [[[14, '<code>layout</code>: turn the gripper slowly in front of the camera until every pair of neighbouring sides was seen. For the under side point the <b>fingertips down</b>. 1 minute.']],
    [[8, '<code>placements</code>: put the gripper into home <b>ten times</b>, 4 s each. This shows how well "home" repeats.']],
    [[7, '<code>refit</code>: the gripper stays clamped. 5 s still, then <b>five times</b>: tracker off, tracker on, 5 s still.'], [4, '<code>control</code>: the same, 60 s, but <b>do not touch</b> the tracker.']],
    [[8, '<code>ruler_across</code>: along the straight edge <b>across</b> the picture. Stop 2 s at 0, 100, 200 and 300 mm. Do not turn the gripper.'], [2.5, 'Go straight back to 0 <b>without stopping</b>. Do all of it three times.']],
    [[8, '<code>ruler_away</code>: the ruler is propped up so that it <b>points at the left lens, in the middle of the picture</b>. Stop 2 s at 0, 100, 200 and 300 mm.'], [2.5, 'Straight back to 0 without stopping. Three times. Flat on the table does not work.']],
    [[3, '<code>axes</code>: push <b>200 mm to the fingertips</b>. 2 s still between all pushes.'], [2.5, 'Back to the start.'], [3, '200 mm <b>to its right</b>.'], [2.5, 'Back to the start.'], [3, '200 mm <b>up</b>.']]][tab],
  draw(G, i, u, tab) {
    headCamera(G); G.cam(WIDE.eye, WIDE.to, 36); G.inset = CAMERA; let M = HOME;
    if (tab === 0) { table(G, {home: false}); const q = u * 4, v = turnLayout(u); M = chain(T(20, 60, 170), R(Z, v[1]), R(X, v[0])); G.cam([560, -760, 480], [0, -60, 170], 36); gripper(G, M); G.note = `sides the camera sees now: ${seen(M, 'right', EYE).join(' + ')}`; return; }
    if (tab === 1) { table(G); const n = Math.min(9, Math.floor(u * 10)), w = u * 10 - n; M = chain(T(0, 0, 90 * Math.max(0, Math.sin(Math.PI * clamp(w / .45)))), HOME); gripper(G, M); G.cam([420, -380, 300], [70, 20, 90], 36); G.inset = null; G.note = w > .45 ? `placement ${n + 1} of 10: 4 s still` : `placement ${n + 1} of 10`; return; }
    if (tab === 2) { table(G); G.inset = null; G.box([70, 32, 132], [120, 26, 14], '#4d7f73', 0); const n = Math.min(4, Math.floor(u * 5)), w = u * 5 - n, off = i ? 0 : 80 * Math.max(0, Math.sin(Math.PI * clamp(w / .6))), K = MODEL.tracker.right; gripper(G, HOME, {tracker: chain(K, T(0, 0, -off), inverse(K)), loose: true}); for (const [x, y] of FOOT) screwM4(G, HOME, x, y, 9, 16); tripodScrew(G, HOME, 'right', off * .5); G.cam([480, -420, 330], [90, 30, 90], 32); G.note = i ? `control: ${Math.round(60 * u)} of 60 s` : off > 1 ? `tracker off and on, ${n + 1} of 5` : `5 s still, ${n + 1} of 5`; return; }
    if (tab === 3 || tab === 4) {
      const mm = i ? 300 * (1 - part(u, 0, .9)) : (q => 100 * (Math.min(3, Math.floor(q)) === 3 ? 3 : Math.floor(q) + part(q - Math.floor(q), .55, 1)))(u * 4 * .999), away = tab === 4;
      table(G, {home: false, board: !away}); const d = away ? AWAY : X, F = away ? frame(cross(cross(d, Z), d), d, [0, 0, 0]) : I, c = away ? add(LENS, sc(d, 330)) : [-30, 135, 6], p0 = away ? add(c, sc(at(F, Z), REST + 6)) : [-30, 60, REST];
      M = chain(T(...add(p0, sc(d, mm))), F); const mid = add(c, sc(d, 150));
      const B = away ? frame(at(F, Z), d, mid) : frame(Z, X, mid); G.box([0, 0, away ? 0 : 6], [away ? 60 : 14, 400, away ? 8 : 24], '#d9dfe2', 1, B); for (let k = 0; k <= 30; k++) G.box([away ? 32 : 9, k * 10 - 150, away ? 5 : 0], [k % 10 ? 8 : 22, 1.6, 1.5], '#22282c', 1, B);
      if (away) { for (const k of [-120, 170]) { const q = add(mid, sc(d, k)); G.box([q[0], q[1], (q[2] - 4) / 2], [70, 26, Math.max(4, q[2] - 6)], '#8a6f4d'); } G.rod(LENS, c, 1.6, '#d98b1a', .9, 1); G.label(LENS, 'left lens', -40, -40); }
      gripper(G, M); G.note = i ? 'back without stopping' : `stop at ${Math.round(mm / 100) * 100} mm`; if (Math.abs(mm % 100) > 1 && !i) G.note = 'moving'; G.cam(away ? [1050, -420, 560] : [620, -760, 560], away ? [0, 20, 210] : [70, 20, 100], 36); return;
    }
    table(G, {home: false, board: false}); const S0 = T(-40, -20, REST), way = [Y, Y, X, X, Z][i], k = i % 2 ? 1 - part(u, .1, .55) : part(u, .1, .6); M = chain(T(...sc(way, 200 * k)), S0); gripper(G, M); const o = at(S0, [0, 0, -REST + 2]);
    [[Y, 'to the fingertips'], [X, 'to its right'], [Z, 'up']].forEach(([a, n], j) => { const on = j === (i >> 1), f = add(o, sc(a, j === 2 ? 40 : 60)); G.arrow(j === 2 ? add(o, [-110, 0, 0]) : f, add(j === 2 ? add(o, [-110, 0, 0]) : o, sc(a, 300)), on ? 5 : 3, on ? '#d98b1a' : '#8a949c'); if (on) G.label(add(j === 2 ? add(o, [-110, 0, 0]) : o, sc(a, 300)), n, 0, -20, 'warn'); });
    G.note = i % 2 ? 'back' : `${Math.round(200 * k)} of 200 mm`; G.cam([620, -760, 560], [30, 50, 120], 36);
  }};

/* 30 rest poses: tilted up to 30 degrees about all three axes, spread over the picture, at least two markers in view */
const POSES = (() => { const o = [], r = n => { const v = Math.sin(n * 78.233 + 3) * 24634.6345; return v - Math.floor(v); }; for (let k = 0, n = 0; o.length < 30 && n < 4000; n++) { const g = [(o.length % 6) / 5 - .5, ((o.length * 7) % 5) / 4 - .5], M = chain(T(20 + 380 * g[0] + 40 * (r(n) - .5), 80 + 230 * g[1], REST + 45 + 70 * r(n + 9)), R(Z, 60 * (r(n + 1) - .5)), R(X, 60 * (r(n + 2) - .5)), R(Y, 60 * (r(n + 4) - .5))), d = len(sub(cubeAt(M), EYE)); if (d > 300 && d < 650 && seen(M, 'right', EYE).length >= 2) o.push(M); } return o; })();
DEFS.poses = {alt: 'Thirty still poses in different places and directions',
  steps: () => [[4, 'Rest the gripper on a block or cradle. <b>Hold still for 2 s.</b>'], [6, 'Next pose: another place <b>and</b> another direction. Tilt it to the front and back, …'], [6, '… to the left and right, and turn it. About <b>30° each way</b>.'], [15, 'All over the picture, near and far. <b>30 poses</b>, and count them: you must give the real number.']],
  draw(G, i, u) {
    table(G, {home: false}); headCamera(G); let M, n = 0, note; const base = T(40, 60, REST + 70);
    if (i === 0) { M = chain(T(0, 0, 60 * (1 - part(u, 0, .4))), base); note = u > .4 ? `still ${(2 * clamp((u - .4) / .55)).toFixed(1)} of 2 s` : 'put it down'; } else if (i < 3) { const [ax, w] = i === 1 ? [X, ['back', 'front']] : u < .5 ? [Y, ['to the left', 'to the right']] : [Z, ['turned right', 'turned left']], q = i === 1 ? u : (u * 2) % 1, v = 30 * (q < .5 ? part(q, 0, .25) - part(q, .4, .5) : -part(q, .5, .75) + part(q, .9, 1)); M = chain(base, R(ax, -v * (ax === Y ? 1 : ax === Z ? 1 : -1))); note = Math.abs(v) > 1 ? `${Math.round(Math.abs(v))}°` : ''; } else { n = Math.min(29, Math.floor(u * 30)); const w = u * 30 - n, g = part(w, 0, .5), a = n ? POSES[n - 1] : POSES[29]; M = a.map((v, k) => lerp(v, POSES[n][k], g)); note = `pose ${n + 1} of 30, markers in view: ${seen(POSES[n], 'right', EYE).join(', ')}`; }
    const p = at(M, [0, -10, -REST]); G.box([p[0], p[1], Math.max(4, p[2] - 6) / 2], [80, 90, Math.max(4, p[2] - 6)], '#8a6f4d'); gripper(G, M); G.cam(WIDE.eye.map((v, k) => v * [.86, .86, .95][k]), [10, 0, 110], 34); G.inset = CAMERA; G.note = note;
  }};

// ------------------------------------------------------------------ player: tabs, steps, play and pause, drag to turn
const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim(), calm = matchMedia('(prefers-reduced-motion:reduce)').matches;
const players = [];
class Player {
  constructor(el) {
    this.el = el; this.def = DEFS[el.dataset.stage]; this.tab = 0; this.t = 0; this.on = !calm; this.near = false; this.turn = [0, 0]; this.shown = -1;
    const tabs = this.def.tabs ? `<div class="tabs" role="group">${this.def.tabs.map((n, k) => `<button type="button" aria-pressed="${!k}">${n}</button>`).join('')}</div>` : '';
    el.innerHTML = `${tabs}<canvas role="img" aria-label="${this.def.alt}"></canvas><p class="say"></p><div class="ctl"><button type="button" class="play"></button><button type="button" class="prev" aria-label="Step before">‹</button><span class="dots"></span><button type="button" class="next" aria-label="Next step">›</button><span class="hint">drag to turn the picture</span></div>`;
    this.cv = el.querySelector('canvas'); this.c = this.cv.getContext('2d'); this.say = el.querySelector('.say');
    el.querySelectorAll('.tabs button').forEach((b, k, all) => b.onclick = () => { all.forEach((q, j) => q.setAttribute('aria-pressed', j === k)); this.tab = k; this.t = 0; this.turn = [0, 0]; this.build(); });
    el.querySelector('.play').onclick = () => { this.on = !this.on; this.build(); };
    el.querySelector('.prev').onclick = () => this.jump(-1); el.querySelector('.next').onclick = () => this.jump(1);
    if (el.dataset.stage === 'board') el.querySelector('.hint').remove(); else {
      let from = null; this.cv.onpointerdown = e => { from = [e.clientX, e.clientY, ...this.turn]; this.cv.setPointerCapture(e.pointerId); };
      this.cv.onpointermove = e => { if (from) { this.turn = [from[2] - (e.clientX - from[0]) * .4, clamp(from[3] + (e.clientY - from[1]) * .3, -60, 60)]; this.paint(); } };
      this.cv.onpointerup = this.cv.onpointercancel = () => from = null; this.cv.ondblclick = () => { this.turn = [0, 0]; this.paint(); }; }
    this.build();
  }
  build() { this.steps = this.def.steps(this.tab); this.total = this.steps.reduce((a, s) => a + s[0], 0); this.shown = -1; this.el.querySelector('.dots').innerHTML = this.steps.length < 2 ? '' : this.steps.map((_, k) => `<button type="button" aria-label="Step ${k + 1}">${k + 1}</button>`).join(''); this.el.querySelectorAll('.dots button').forEach((b, k) => b.onclick = () => this.to(k)); const p = this.el.querySelector('.play'); p.textContent = this.on ? '❚❚ Pause' : '▶ Play'; this.paint(); }
  where() { let t = this.t % this.total, i = 0; while (i < this.steps.length - 1 && t >= this.steps[i][0]) t -= this.steps[i++][0]; return [i, clamp(t / this.steps[i][0], 0, .9999)]; }
  to(k) { k = (k + this.steps.length) % this.steps.length; const end = this.on ? 0 : .97 * this.steps[k][0]; this.t = this.steps.slice(0, k).reduce((a, s) => a + s[0], 0) + end; this.paint(); }
  jump(d) { this.to(this.where()[0] + d); }
  tick(dt) { if (!this.on || !this.near) return; this.t = (this.t + dt) % this.total; this.paint(); }
  paint() {
    const [i, u] = this.where(), px = Math.min(devicePixelRatio || 1, 2), asp = this.el.clientWidth < 560 ? 1.25 : this.el.dataset.stage === 'board' ? 1.6 : 1.78, w = Math.round(this.el.clientWidth * px), h = Math.round(w / asp); if (!w) return;
    if (this.cv.width !== w || this.cv.height !== h) { this.cv.width = w; this.cv.height = h; }
    if (this.shown !== i) { this.shown = i; this.say.innerHTML = (this.steps.length > 1 ? `<b class="k">${i + 1}/${this.steps.length}</b> ` : '') + this.steps[i][1]; this.el.querySelectorAll('.dots button').forEach((b, k) => b.classList.toggle('on', k === i)); }
    const G = new Scene(), c = this.c; this.def.draw(G, i, u, this.tab, this.t); const v = G.view; let eye = v.eye;
    if (this.turn[0] || this.turn[1]) { const d = sub(eye, v.to), L = len(d), a = Math.atan2(d[1], d[0]) + this.turn[0] * Math.PI / 180, e = clamp(Math.asin(d[2] / L) + this.turn[1] * Math.PI / 180, -1.5, 1.5); eye = add(v.to, [L * Math.cos(e) * Math.cos(a), L * Math.cos(e) * Math.sin(a), L * Math.sin(e)]); }
    const fov = v.asp ? 2 * Math.atan(Math.tan(v.fov * Math.PI / 360) * Math.max(1, v.asp / (w / h))) * 180 / Math.PI : w / h < 1.5 ? v.fov * 1.25 : v.fov, D = len(sub(eye, v.to)), view = {eye, to: v.to, vp: mul(lens(fov, w / h, Math.max(5, D * .04), D * 8 + 500), look(eye, v.to, v.up))};
    c.clearRect(0, 0, w, h); if (G.under) G.under(c, w, h); render(G.list, view, w, h); c.drawImage(glc, 0, glc.height - h, w, h, 0, 0, w, h);
    c.font = `600 ${13.5 * px}px "Segoe UI",Ubuntu,Arial,sans-serif`; c.lineJoin = 'round'; const ink = css('--ink'), bg = css('--bg'), tone = {cube: css('--cube'), br: css('--br'), warn: css('--warnl')};
    for (const q of G.labels) { const m = view.vp, p = q.p, W = m[3] * p[0] + m[7] * p[1] + m[11] * p[2] + m[15]; if (W <= 0) continue; const n = at(m, p), x = (n[0] / W * .5 + .5) * w, y = (.5 - n[1] / W * .5) * h, half = c.measureText(q.text).width / 2 + 6 * px, lx = clamp(x + q.dx * px, half, w - half), ly = clamp(y + q.dy * px, 18 * px, h - 34 * px); c.strokeStyle = tone[q.c] || ink; c.lineWidth = 1.2 * px; c.beginPath(); c.moveTo(x, y); c.lineTo(lx, ly); c.stroke(); c.textAlign = 'center'; c.textBaseline = 'middle'; c.fillStyle = bg; c.globalAlpha = .88; c.fillRect(lx - half, ly - 10 * px, 2 * half, 20 * px); c.globalAlpha = 1; c.fillStyle = tone[q.c] || ink; c.fillText(q.text, lx, ly); }
    c.textBaseline = 'alphabetic';
    if (G.inset) { const iw = Math.round(w * (w / px < 560 ? .36 : .27)), ih = Math.round(iw / 1.6), x = w - iw - 10 * px, y = 10 * px, k = G.inset; render(G.list, {eye: k.eye, to: k.to, vp: mul(lens(k.fov, 1.6, 45, 4000), look(k.eye, k.to, k.up))}, iw, ih); c.fillStyle = '#59646a'; c.fillRect(x, y, iw, ih); c.drawImage(glc, 0, glc.height - ih, iw, ih, x, y, iw, ih); c.strokeStyle = ink; c.lineWidth = px; c.strokeRect(x, y, iw, ih); c.font = `600 ${11 * px}px "Segoe UI",Ubuntu,Arial,sans-serif`; c.textAlign = 'left'; c.fillStyle = '#fff'; c.fillText('what the head camera sees', x + 6 * px, y + ih - 6 * px); }
    if (G.over) G.over(c, w, h, px);
    if (G.note) { c.font = `600 ${14 * px}px "Segoe UI",Ubuntu,Arial,sans-serif`; c.textAlign = 'left'; const m = c.measureText(G.note).width, y = this.el.dataset.stage === 'board' ? h - 34 * px : 10 * px; c.fillStyle = 'rgba(18,32,30,.86)'; c.fillRect(10 * px, y, m + 16 * px, 24 * px); c.fillStyle = '#fff'; c.fillText(G.note, 18 * px, y + 17 * px); }
  }
}
function start() {
  const all = [...document.querySelectorAll('.anim')];
  if (!gl) { all.forEach(e => e.classList.add('off')); return; }      // the words and pictures of the guide are enough on their own
  program(); shapes(); all.forEach(e => players.push(new Player(e)));
  const io = new IntersectionObserver(list => list.forEach(e => { const p = players.find(q => q.el === e.target); p.near = e.isIntersecting; if (p.near) p.paint(); }), {rootMargin: '60px'}); players.forEach(p => io.observe(p.el));
  let last = 0; const loop = now => { if (now - last > 30) { const dt = Math.min(.1, (now - last) / 1000); last = now; players.forEach(p => p.tick(dt)); } requestAnimationFrame(loop); }; requestAnimationFrame(loop);
  addEventListener('resize', () => players.forEach(p => p.paint()));
}
window.GUIDE_ANIM = {players, DEFS, start, layoutPairs: () => { const o = new Set(); for (let u = 0; u < 1; u += .002) { const v = turnLayout(u), s = seen(chain(T(20, 60, 170), R(Z, v[1]), R(X, v[0])), 'right', EYE); s.forEach(a => s.forEach(b => a < b && o.add(a + '-' + b))); } return [...o].sort(); }, posesTwo: () => [POSES.length, Math.min(...POSES.map(m => seen(m, 'right', EYE).length)), Math.min(...POSES.map(m => len(sub(cubeAt(m), EYE)))), Math.max(...POSES.map(m => len(sub(cubeAt(m), EYE))))], boardFull: () => [0, 1].map(k => CELLS[k ? 23 : 59].c.filter((c, j) => c >= 20 && CELLS[k ? 23 : 59].n[j] >= 3).length), homeSeen: () => seen(HOME, 'right', EYE), ruler: () => [X, AWAY].map(d => Math.acos(Math.abs(dot(d, unit(sub(LOOK, EYE))))) * 180 / Math.PI)};      // also used by docs/check_anim.py
start();
})();
