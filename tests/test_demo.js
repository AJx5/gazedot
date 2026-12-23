// The browser code must agree with PyTorch, and the photo-to-input step must agree with the renderer.
const fs = require("fs"), path = require("path"), root = path.join(__dirname, "..");
const G = require(path.join(root, "demo/eye.js"));
const { MAN, BLOB } = new Function(fs.readFileSync(path.join(root, "demo/weights.js"), "utf8") + "return {MAN,BLOB}")();
const R = JSON.parse(fs.readFileSync(path.join(__dirname, "demo_ref.json"))), P = G.load(BLOB, MAN);
let bad = 0; const near = (name, a, b, tol) => { a = [a].flat(9); b = [b].flat(9); const d = Math.max(...a.map((v, i) => Math.abs(v - b[i]))); console.log(name.padEnd(34), d.toExponential(1), d <= tol ? "ok" : "FAIL"); if (!(d <= tol)) bad++; };
const im = R.params.map((p, i) => G.render(p, R.gaze[i], R.head[i])), st = im.map(G.standardise), n = im.length;
near("rendered pixels", im.map(m => Array.from(m).filter((_, i) => i % 37 == 0)), R.image, 1e-3);
const out = st.map((s, i) => G.net(P, s, st[(i + n - 1) % n], R.head[i])); near("network angles", out, R.net, 1e-3);
near("target to angles", R.E.map((E, i) => G.toAngles(E, R.target[i])), R.angles, 1e-4);
near("angles back to target", R.E.map((E, i) => G.toScreen(E, R.angles[i])), R.target, 1e-3);
const M = G.fit(R.net, R.E, R.target); near("calibration", M, R.fit, 2e-3);
near("calibrated point (cm)", R.net.map((a, i) => G.toScreen(R.E[i], G.correct(M, a))), R.point, 5e-2);
// Paste two rendered eyes into a photo, tilted, and read them back through the landmark crop.
const w = 640, h = 480, img = new Uint8ClampedArray(w * h * 4).fill(128), tilt = .12, C = Math.cos(tilt), S = Math.sin(tilt);
const paste = (m, cx, cy, half, mirror) => { for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { let u = ((x + .5 - cx) * C + (y + .5 - cy) * S) / half, v = (-(x + .5 - cx) * S + (y + .5 - cy) * C) / half; if (mirror) u = -u; const j = Math.floor((u + 1) / 2 * 60), i = Math.floor((v / .6 + 1) / 2 * 36); if (i >= 0 && i < 36 && j >= 0 && j < 60) img.fill(m[i * 60 + j] * 255, (y * w + x) * 4, (y * w + x) * 4 + 3); } };
const half = 60, corner = half / 1.6, L = Array.from({ length: 468 }, () => ({ x: 0, y: 0, z: 0 })), put = (k, x, y, z = 0) => L[k] = { x: x / w, y: y / h, z: z / w }, a = [240, 200], b = [240 + 160 * C, 200 + 160 * S];
paste(im[0], ...a, half, false); paste(im[1], ...b, half, true);
put(33, a[0] - corner * C, a[1] - corner * S); put(133, a[0] + corner * C, a[1] + corner * S); put(362, b[0] - corner * C, b[1] - corner * S); put(263, b[0] + corner * C, b[1] + corner * S);
put(10, 300 + 150 * S, 200 - 150 * C); put(152, 300 - 150 * S, 200 + 150 * C);
const f = G.fromLandmarks(L, img, w, h, P), err = (p, q) => { const x = G.standardise(p), y = G.standardise(q); let t = 0; for (let i = 0; i < x.length; i++) t += Math.abs(x[i] - y[i]); return t / x.length; };
near("crop matches image-left eye", err(f.im[0], im[0]), 0, .12); near("crop matches mirrored right eye", err(f.im[1], im[1]), 0, .12);
near("flat face has zero pose", f.pose, [0, 0], 1e-9);
near("distance (cm) from eye corners", f.E[2], .8 * w * 9.3 / (160 + 2 * corner), 1e-6);
process.exit(bad);
