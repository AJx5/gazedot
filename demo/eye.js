// Port of gazedot/render.py and the network's forward pass to plain JavaScript.
// tests/test_demo.js checks both against PyTorch.
const Gaze = (() => {
  const H = 36, W = 60, HALF = 24, sig = x => 1 / (1 + Math.exp(-x)), cl = (x, a, b) => Math.min(b, Math.max(a, x)), { sin, cos, sqrt, exp, abs } = Math;
  function render(e, gaze, head) {
    const o = new Float32Array(H * W), [hy, hp] = head, cy = cos(hy), sy = sin(hy), cp = cos(hp), sp = sin(hp), s = HALF * cy * e.scale, c = cos(e.roll), r = sin(e.roll);
    const Z = [sy * cp, sp, cy * cp], Y = [-sy * sp, cp, -cy * sp], C = Z.map(z => -e.depth * z), g = [sin(gaze[0]) * cos(gaze[1]), sin(gaze[1]), cos(gaze[0]) * cos(gaze[1])], down = g[0] * Y[0] + g[1] * Y[1] + g[2] * Y[2];
    for (let i = 0; i < H; i++) for (let j = 0; j < W; j++) {
      const u0 = (j + .5) / W * 2 - 1, v0 = ((i + .5) / H * 2 - 1) * H / W, u = s * (u0 * c - v0 * r) + e.jx, v = s * (u0 * r + v0 * c) + e.jy, du = u - C[0], dv = v - C[1], dw = sqrt(Math.max(1e-6, e.ball ** 2 - du * du - dv * dv)), w = C[2] + dw;
      const x = u * cy - w * sy, y = u * Y[0] + v * Y[1] + w * Y[2], q = (x + e.peak * Math.max(0, 1 - (x / 15) ** 2)) / 15, arch = Math.max(0, 1 - Math.min(1, abs(q)) ** 2.2), base = e.tilt * x / 15;
      const top = base - cl(e.lid_up - e.follow * e.ball * down, .6, 9.5) * arch, bot = base + cl(e.lid_lo + .25 * e.ball * down, .6, 5) * arch, open = sig((y - top) / .35) * sig((bot - y) / .35) * sig((15 - abs(x)) / .5);
      const ca = cl((du * g[0] + dv * g[1] + dw * g[2]) / e.ball, -1, 1), rho = ca > 0 ? e.ball * sqrt(Math.max(1e-8, 1 - ca * ca)) : 20, iris = sig((e.iris - rho) / .35), pupil = sig((e.pupil - rho) / .3), limbus = 1 - .45 * exp(-(((rho - e.iris + .4) / .7) ** 2));
      const scl = e.sclera * (.62 + .38 * dw / e.ball) * (1 - .18 * sig((abs(x) - 12.5) / .8));
      let b = scl * (1 - iris) + iris * e.iris_lum * (.8 + .4 * rho / e.iris) * limbus * (1 - pupil) + iris * pupil * .03;
      b *= 1 - e.shadow * exp(-Math.max(0, (y - top) / 1.6));
      const gx = C[0] + 5.6 * g[0] + 3.9 * e.light_x, gy = C[1] + 5.6 * g[1] + 3.9 * e.light_y; b += e.glint * exp(-((u - gx) ** 2 + (v - gy) ** 2) / .9);
      let k = e.skin * (1 - e.crease * exp(-(((y - top + e.crease_y) / .7) ** 2)) * arch); k *= 1 - .15 * sig((x - 16) / 2); k *= 1 - e.brow * sig((1.9 - abs(y + e.brow_y + .05 * (x + 4) ** 2 / 4)) / .5);
      const on = arch > 0 ? 1 : 0, lash = 1 - e.lash * exp(-(((y - top + .3) / .65) ** 2)) * on - .35 * e.lash * exp(-(((y - bot - .2) / .5) ** 2)) * on;
      o[i * W + j] = cl((open * b + (1 - open) * k) * Math.max(.05, lash) * (1 + e.shade_x * u0 + e.shade_y * v0 * 1.6), 0, 1.3);
    }
    return o;
  }
  function standardise(a) { let m = 0, s = 0; for (const v of a) m += v; m /= a.length; for (const v of a) s += (v - m) ** 2; s = sqrt(s / (a.length - 1)); return a.map(v => (v - m) / (s + 1e-3)); }
  const f16 = h => { const s = h >> 15 ? -1 : 1, e = (h >> 10) & 31, f = h & 1023; return e ? s * 2 ** (e - 15) * (1 + f / 1024) : s * 2 ** -14 * (f / 1024); };
  function load(b64, man) {
    const b = typeof Buffer !== "undefined" ? Buffer.from(b64, "base64") : Uint8Array.from(atob(b64), c => c.charCodeAt(0)), p = {}; let o = 0;
    for (const [k, n] of man) { p[k] = new Float32Array(n); for (let i = 0; i < n; i++, o += 2) p[k][i] = f16(b[o] | b[o + 1] << 8); } return p;
  }
  // Convolution with zero padding, ReLU and 2x2 max pooling.
  function conv(x, ci, h, w, K, B, co, k) {
    const p = k >> 1, y = new Float32Array(co * h * w);
    for (let o = 0; o < co; o++) { const yo = o * h * w; y.fill(B[o], yo, yo + h * w);
      for (let c = 0; c < ci; c++) for (let a = 0; a < k; a++) for (let b = 0; b < k; b++) { const t = K[((o * ci + c) * k + a) * k + b], di = a - p, dj = b - p, j0 = Math.max(0, -dj), j1 = Math.min(w, w - dj);
        for (let i = Math.max(0, -di); i < Math.min(h, h - di); i++) { const r = yo + i * w, q = (c * h + i + di) * w + dj; for (let j = j0; j < j1; j++) y[r + j] += t * x[q + j]; } } }
    const h2 = h >> 1, w2 = w >> 1, z = new Float32Array(co * h2 * w2);
    for (let o = 0; o < co; o++) for (let i = 0; i < h2; i++) for (let j = 0; j < w2; j++) { const q = (o * h + 2 * i) * w + 2 * j; z[(o * h2 + i) * w2 + j] = Math.max(0, y[q], y[q + 1], y[q + w], y[q + w + 1]); } return z;
  }
  const lin = (x, A, b) => b.map((t, r) => { for (let c = 0, o = r * x.length; c < x.length; c++) t += A[o + c] * x[c]; return t; }), relu = x => x.map(v => Math.max(0, v));
  function eye(p, img) { const w = p["conv.0.bias"].length; let x = conv(img, 1, H, W, p["conv.0.weight"], p["conv.0.bias"], w, 5); x = conv(x, w, 18, 30, p["conv.3.weight"], p["conv.3.bias"], 2 * w, 3); x = conv(x, 2 * w, 9, 15, p["conv.6.weight"], p["conv.6.bias"], 2 * w, 3); return relu(lin(x, p["eye.weight"], p["eye.bias"])); }
  // a, b: standardised patches of the image-left eye and the (mirrored) image-right eye. pose: head yaw, pitch.
  const net = (p, a, b, pose) => Array.from(lin(relu(lin(Float32Array.from([...eye(p, a), ...eye(p, b), pose[0] * 3, pose[1] * 3]), p["mix.weight"], p["mix.bias"])), p["out.weight"], p["out.bias"]), v => v * .3);

  // geometry.py
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]], unit = a => { const n = Math.hypot(...a); return a.map(v => v / n); }, dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const frame = E => { const z = unit(E), x = unit(cross([0, 1, 0], z)); return [x, cross(z, x), z]; };
  const angles = v => { v = unit(v); return [Math.atan2(v[0], -v[2]), Math.asin(cl(v[1], -1, 1))]; };
  const toAngles = (E, s) => { const T = [-s[0] - E[0], s[1] - E[1], -E[2]]; return angles(frame(E).map(r => dot(r, T))); };
  const toScreen = (E, a) => { const d = [sin(a[0]) * cos(a[1]), sin(a[1]), -cos(a[0]) * cos(a[1])], R = frame(E), g = [0, 1, 2].map(i => R[0][i] * d[0] + R[1][i] * d[1] + R[2][i] * d[2]), t = E[2] / Math.max(.05, -g[2]); return [-(E[0] + t * g[0]), E[1] + t * g[1]]; };
  // calibrate.py: ridge regression of the angle error on [1, yaw, pitch].
  function fit(pred, E, dots, ridge = .02) {
    const n = pred.length, A = [[1e-9 * n, 0, 0], [0, ridge * n, 0], [0, 0, ridge * n]], B = [[0, 0], [0, 0], [0, 0]];
    pred.forEach((a, i) => { const x = [1, ...a], t = toAngles(E[i], dots[i]); for (let r = 0; r < 3; r++) { for (let c = 0; c < 3; c++) A[r][c] += x[r] * x[c]; for (let c = 0; c < 2; c++) B[r][c] += x[r] * (t[c] - a[c]); } });
    for (let i = 0; i < 3; i++) for (let r = 0; r < 3; r++) if (r != i) { const f = A[r][i] / A[i][i]; for (let c = 0; c < 3; c++) A[r][c] -= f * A[i][c]; for (let c = 0; c < 2; c++) B[r][c] -= f * B[i][c]; }
    return B.map((b, i) => b.map(v => v / A[i][i]));
  }
  const correct = (M, a) => M ? a.map((v, c) => v + M[0][c] + M[1][c] * a[0] + M[2][c] * a[1]) : a;

  // From a photo to the network's inputs. The patch is centred between the eye corners and 1.6 corner distances wide.
  // im: RGBA bytes. The image-right eye is read mirrored, so both patches have the outer corner on the left.
  function crop(im, w, h, outer, inner, mirror) {
    const dx = inner[0] - outer[0], dy = inner[1] - outer[1], mx = (inner[0] + outer[0]) / 2, my = (inner[1] + outer[1]) / 2, k = .8, a = [dx * k, dy * k], b = mirror ? [dy * k, -dx * k] : [-dy * k, dx * k], n = Math.max(1, Math.ceil(Math.hypot(dx, dy) * 1.6 / W)), o = new Float32Array(H * W);
    for (let i = 0; i < H; i++) for (let j = 0; j < W; j++) { let t = 0;
      for (let p = 0; p < n; p++) for (let q = 0; q < n; q++) { const u = (j + (q + .5) / n) / W * 2 - 1, v = ((i + (p + .5) / n) / H * 2 - 1) * H / W, x = cl(mx + u * a[0] + v * b[0] - .5, 0, w - 1.001), y = cl(my + u * a[1] + v * b[1] - .5, 0, h - 1.001), x0 = x | 0, y0 = y | 0, fx = x - x0, fy = y - y0;
        for (const [r, s, f] of [[0, 0, (1 - fx) * (1 - fy)], [0, 1, fx * (1 - fy)], [1, 0, (1 - fx) * fy], [1, 1, fx * fy]]) { const c = ((y0 + r) * w + x0 + s) * 4; t += f * (.299 * im[c] + .587 * im[c + 1] + .114 * im[c + 2]); } }
      o[i * W + j] = t / (n * n * 255); }
    return o;
  }
  // MediaPipe face mesh points: 33, 133 outer and inner corner of the image-left eye; 263, 362 of the other; 10 forehead, 152 chin.
  // Focal length and eye spacing are typical values; calibration absorbs the error.
  function fromLandmarks(L, im, w, h, p) {
    const at = i => [L[i].x * w, L[i].y * h, L[i].z * w], ol = at(33), il = at(133), or = at(263), ir = at(362), f = .8 * Math.max(w, h);
    const right = [0, 1, 2].map(i => or[i] - ol[i]), down = [0, 1, 2].map(i => at(152)[i] - at(10)[i]), yaw = Math.atan2(right[2], Math.hypot(right[0], right[1])), pitch = Math.atan2(down[2], Math.hypot(down[0], down[1]));
    const Z = f * 9.3 / Math.hypot(...right), c = [0, 1].map(i => (ol[i] + il[i] + or[i] + ir[i]) / 4), E = [(c[0] - w / 2) / f * Z, (c[1] - h / 2) / f * Z, Z], imgs = [crop(im, w, h, ol, il, false), crop(im, w, h, or, ir, true)];
    return { E, pose: [yaw, pitch], im: imgs, a: net(p, ...imgs.map(standardise), [yaw, pitch]) };
  }
  return { H, W, crop, fromLandmarks, render, standardise, load, net, toAngles, toScreen, fit, correct };
})();
if (typeof module !== "undefined") module.exports = Gaze;
