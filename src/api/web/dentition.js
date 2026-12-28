'use strict';
// Generic anatomical dentition (32 teeth, FDI numbering), modelled procedurally and drawn with raw WebGL2.
// It is a reference model used to place findings on teeth, NOT a patient-specific reconstruction
// from a 2D radiograph. Units: millimetres. Used by app.js.
(function (global) {
  // [mesio-distal width, bucco-lingual depth, crown height, root length, type, roots]
  const SIZES = {
    upper: [null, [8.6, 7.0, 10.5, 13, 'incisor', 1], [6.6, 6.2, 9.0, 13, 'incisor', 1], [7.6, 8.0, 10.0, 17, 'canine', 1],
      [7.0, 9.0, 8.5, 14, 'premolar', 2], [6.7, 9.0, 8.0, 14, 'premolar', 1], [10.2, 11.2, 7.5, 13, 'molar', 3],
      [9.2, 11.0, 7.0, 12, 'molar', 3], [8.6, 10.4, 6.5, 11, 'molar', 3]],
    lower: [null, [5.3, 6.0, 9.0, 12.5, 'incisor', 1], [5.9, 6.4, 9.5, 14, 'incisor', 1], [7.0, 7.6, 11.0, 16, 'canine', 1],
      [7.0, 7.6, 8.5, 14, 'premolar', 1], [7.2, 8.2, 8.0, 14.5, 'premolar', 1], [11.2, 10.4, 7.5, 14, 'molar', 2],
      [10.6, 10.0, 7.0, 13, 'molar', 2], [10.2, 9.6, 7.0, 11, 'molar', 2]],
  };
  // crown cross-section: superellipse exponent, [cervical, occlusal] width factors (x = mesio-distal, z = bucco-lingual)
  const TYPES = {
    incisor: { n: 2.4, fa: [0.74, 0.97], fb: [0.92, 0.26], contour: 0.22, cap: 0.6 },
    canine: { n: 2.3, fa: [0.72, 0.50], fb: [0.88, 0.46], contour: 0.3, cap: 2.6 },
    premolar: { n: 2.6, fa: [0.74, 0.84], fb: [0.80, 0.80], contour: 0.35, cap: 1.7 },
    molar: { n: 3.1, fa: [0.82, 0.90], fb: [0.84, 0.84], contour: 0.38, cap: 1.5 },
  };
  const CUSPS = {
    incisor: { base: 0.2, cusps: [] },
    canine: { base: 0.15, cusps: [[0, 0.12, 1, 0.42, 0.75]] },
    premolar: { base: 0.35, cusps: [[0, 0.45, 1, 0.55, 0.4], [0, -0.45, 0.78, 0.55, 0.38]], groove: 0.3 },
    molar: { base: 0.4, cusps: [[-0.45, 0.45, 1, 0.42, 0.42], [0.45, 0.45, 0.9, 0.42, 0.42], [-0.45, -0.45, 0.95, 0.42, 0.42], [0.45, -0.45, 0.85, 0.42, 0.42]], fossa: 0.45, groove: 0.25 },
  };
  const NU = 24; // points per ring: rebuilt at each change, so kept light
  const smooth = (x) => { x = Math.min(1, Math.max(0, x)); return x * x * (3 - 2 * x); };
  const sgnPow = (v, p) => Math.sign(v) * Math.pow(Math.abs(v), p);

  function crownFactor(s, [cerv, top], contour) {
    return s < contour ? cerv + (1 - cerv) * smooth(s / contour) : 1 - (1 - top) * Math.pow(smooth((s - contour) / (1 - contour)), 1.25);
  }
  function topHeight(type, cap, xn, zn) {
    const c = CUSPS[type];
    let h = c.base;
    for (const [x, z, k, sx, sz] of c.cusps) h += k * Math.exp(-(((xn - x) / sx) ** 2 + ((zn - z) / sz) ** 2));
    if (c.fossa) h -= c.fossa * Math.exp(-(xn * xn + zn * zn) / 0.08);
    if (c.groove) h -= c.groove * Math.exp(-(zn * zn) / 0.02) * (1 - xn * xn);
    return cap * h;
  }

  // A tooth = list of grids (rings of NU points, bottom to top). Each point: [x, y, z, region].
  function buildTooth(jaw, pos) {
    const [W, D, H, L, type, roots] = SIZES[jaw][pos];
    const T = TYPES[type], a = W / 2, b = D / 2, n = T.n;
    const ac = a * T.fa[0], bc = b * T.fb[0], cap = T.cap, hRim = H - cap * 0.75;
    const sec = (u, A, B, cx = 0, cz = 0, e = n) => [cx + A * sgnPow(Math.cos(u), 2 / e), cz + B * sgnPow(Math.sin(u), 2 / e)];
    const ring = (fn) => [...Array(NU)].map((_, j) => fn((j / NU) * Math.PI * 2));
    const grids = [];
    const main = [];
    const rootSingle = roots === 1;
    const tf = rootSingle ? 0 : type === 'premolar' ? 0.45 : 0.3; // root trunk, as a fraction of the root length
    if (rootSingle) {
      const nr = 22;
      for (let k = 0; k <= nr; k++) {
        const t = 1 - k / nr, g = Math.pow(Math.cos((t * Math.PI) / 2), 0.55), sx = type === 'incisor' ? 0.82 : 0.9;
        const cx = 0.09 * L * t * t;
        main.push(ring((u) => { const [x, z] = sec(u, ac * sx * g, bc * g, cx, 0, 2.2 + 0.2 * (1 - t)); return [x, -t * L, z, 0.5 * (1 - t)]; }));
      }
    } else {
      const yb = -tf * L;
      for (const r of [0, 0.45, 0.85, 1]) main.push(ring((u) => { const [x, z] = sec(u, ac * 0.88 * r, bc * 0.88 * r, 0, 0, 2.4); return [x, yb, z, 0.5 * (1 - tf)]; }));
      const nt = 8;
      for (let k = 1; k <= nt; k++) {
        const t = tf * (1 - k / nt), g = 1 - 0.12 * (t / tf);
        main.push(ring((u) => { const [x, z] = sec(u, ac * g, bc * g, 0, 0, 2.4 + 0.4 * (1 - t / tf)); return [x, -t * L, z, 0.5 * (1 - t)]; }));
      }
    }
    const nc = 20;
    for (let k = 1; k <= nc; k++) {
      const s = k / nc;
      main.push(ring((u) => { const [x, z] = sec(u, a * crownFactor(s, T.fa, T.contour), b * crownFactor(s, T.fb, T.contour)); return [x, s * hRim, z, 0.5 + 0.4 * s]; }));
    }
    const at = a * T.fa[1], bt = b * T.fb[1], ncap = 16;
    for (let k = 1; k <= ncap; k++) {
      const r = 1 - Math.pow(k / ncap, 1.15);
      main.push(ring((u) => {
        const xn = sgnPow(Math.cos(u), 2 / n) * r, zn = sgnPow(Math.sin(u), 2 / n) * r;
        return [at * xn, hRim + (1 - Math.pow(r, 5)) * topHeight(type, cap, xn, zn) + (type === 'incisor' ? 0.4 * (1 - r) : 0), bt * zn, 0.9 + 0.1 * (1 - r)];
      }));
    }
    grids.push(main);
    if (!rootSingle) {
      const defs = roots === 2 && type === 'molar' ? [[-0.52, 0, 0.42, 0.86, -0.1, 0], [0.52, 0, 0.4, 0.82, 0.12, 0]]
        : roots === 2 ? [[0, 0.45, 0.62, 0.42, 0, 0.06], [0, -0.45, 0.58, 0.4, 0, -0.08]]
          : [[-0.42, 0.42, 0.4, 0.46, -0.06, 0.08], [0.45, 0.42, 0.36, 0.42, 0.1, 0.08], [0, -0.48, 0.46, 0.46, 0, -0.2]];
      for (const [ox, oz, sxr, szr, spx, spz] of defs) {
        const g0 = [], nr = 18, len = L * (1 - tf);
        for (let k = 0; k <= nr + 2; k++) {
          const t = 1 - k / nr, tc = Math.max(0, t), g = t < 0 ? 1 : Math.pow(Math.cos((tc * Math.PI) / 2), 0.55);
          const cx = ox * ac + spx * L * Math.pow(tc, 1.6) + 0.07 * L * tc * tc, cz = oz * bc + spz * L * Math.pow(tc, 1.6);
          g0.push(ring((u) => { const [x, z] = sec(u, ac * sxr * g, bc * szr * g, cx, cz, 2.2); return [x, -tf * L - t * len, z, 0.5 * (1 - tf) * (1 - tc)]; }));
        }
        grids.push(g0);
      }
    }
    const apex = rootSingle ? [0.09 * L, -L, 0] : [0, -L, 0];
    return { grids, size: { a, b, H, L, hRim }, apex };
  }

  // Catmull-Rom half-arch (left side, x >= 0), in mm; z negative toward the back.
  const ARCH = [[-4, -0.8], [0, 0], [4, -0.8], [8.5, -3], [12.5, -7], [15.5, -12], [18, -18], [20, -25], [21.8, -32], [23.3, -39], [24.6, -46], [25.6, -52], [26.5, -58], [27.2, -64]];
  function archSampler(sx, sz, dz) {
    const pts = ARCH.map(([x, z]) => [x * sx, z * sz + dz]), dense = [];
    for (let i = 1; i < pts.length - 2; i++) {
      const [p0, p1, p2, p3] = [pts[i - 1], pts[i], pts[i + 1], pts[i + 2]];
      for (let k = 0; k < 40; k++) {
        const t = k / 40, t2 = t * t, t3 = t2 * t;
        dense.push([0, 1].map((d) => 0.5 * (2 * p1[d] + (p2[d] - p0[d]) * t + (2 * p0[d] - 5 * p1[d] + 4 * p2[d] - p3[d]) * t2 + (3 * p1[d] - p0[d] - 3 * p2[d] + p3[d]) * t3)));
      }
    }
    const acc = [0];
    for (let i = 1; i < dense.length; i++) acc.push(acc[i - 1] + Math.hypot(dense[i][0] - dense[i - 1][0], dense[i][1] - dense[i - 1][1]));
    return (s) => {
      let i = acc.findIndex((v) => v >= s); if (i < 1) i = 1;
      const f = (s - acc[i - 1]) / (acc[i] - acc[i - 1]), p = [0, 1].map((d) => dense[i - 1][d] + f * (dense[i][d] - dense[i - 1][d]));
      const tx = dense[i][0] - dense[i - 1][0], tz = dense[i][1] - dense[i - 1][1], l = Math.hypot(tx, tz);
      return { p, t: [tx / l, tz / l] };
    };
  }

  const INCL = { upper: [0, 16, 13, 8, 4, 3, 2, 2, 2], lower: [0, 8, 7, 5, 2, 0, -2, -3, -4] }; // buccal crown tipping (deg)
  const deg = Math.PI / 180;

  // findings: {fdi: {cls, color}}; options.selected, options.opening (deg)
  function buildScene(findings, options) {
    const verts = [], labels = {}, lesions = [];
    const arches = { lower: archSampler(1, 1, 0), upper: archSampler(1.09, 1.07, 2.6) };
    const hinge = [0, 6, -62], open = (options.opening || 26) * deg;
    for (const jaw of ['upper', 'lower']) {
      let s = 0.12;
      for (let pos = 1; pos <= 8; pos++) {
        const W = SIZES[jaw][pos][0], { p, t } = arches[jaw](s + W / 2);
        s += W + 0.12;
        for (const side of [1, -1]) {
          const q = jaw === 'upper' ? (side === 1 ? 2 : 1) : (side === 1 ? 3 : 4), fdi = q * 10 + pos;
          const f = findings[fdi] || null, sel = options.selected === fdi;
          const tooth = buildTooth(jaw, pos);
          let tip = 0, drop = 0, extraIncl = 0;
          if (f && f.cls === 'Impacted') { tip = 38; drop = 4.5; extraIncl = -6; }
          const th = (INCL[jaw][pos] + extraIncl) * deg, ph = tip * deg;
          const X = [t[0], 0, t[1]], Z = [-t[1], 0, t[0]];
          const toWorld = (lx, ly, lz) => {
            // mesial tipping about local z, then bucco-lingual inclination about local x
            const x1 = lx * Math.cos(ph) - ly * Math.sin(ph), y1 = lx * Math.sin(ph) + ly * Math.cos(ph);
            const y2 = y1 * Math.cos(th) - lz * Math.sin(th), z2 = y1 * Math.sin(th) + lz * Math.cos(th);
            const yv = y2 - tooth.size.H - drop;
            let wx = p[0] + X[0] * x1 + Z[0] * z2, wz = p[1] + X[2] * x1 + Z[2] * z2, wy = yv;
            if (jaw === 'upper') {
              wy = -yv + 0.6;
              const dy = wy - hinge[1], dz = wz - hinge[2];
              wy = hinge[1] + dy * Math.cos(open) + dz * Math.sin(open);
              wz = hinge[2] + dz * Math.cos(open) - dy * Math.sin(open);
            }
            return [side * wx, wy, wz];
          };
          const tint = f && f.cls === 'Impacted' ? [...f.color, 0.42] : [0, 0, 0, 0];
          const spot = f && (f.cls === 'Caries' || f.cls === 'Deep Caries') ? [0.25, 1.02, 0.15, f.cls === 'Deep Caries' ? 0.62 : 0.42] : [0, 0, 0, 0];
          const spotCol = f ? f.color : [0, 0, 0];
          for (const grid of tooth.grids) pushGrid(verts, grid, toWorld, tooth.size, { tint, spot, spotCol, sel: sel ? 1 : 0, emit: 0 });
          if (f && f.cls === 'Periapical Lesion') lesions.push({ c: toWorld(tooth.apex[0], tooth.apex[1] - 1.2, tooth.apex[2]), color: f.color });
          labels[fdi] = { top: toWorld(0, tooth.size.H + 0.5, 0), cervical: toWorld(0, -1, tooth.size.b + 1), jaw };
        }
      }
    }
    for (const l of lesions) pushSphere(verts, l.c, 2.6, l.color);
    return { data: new Float32Array(verts), labels };
  }

  const STRIDE = 23; // pos3 nrm3 loc3 reg1 tint4 spot4 spotCol3 sel1 emit1
  function pushGrid(out, rings, toWorld, size, attr) {
    const R = rings.length, P = rings.map((ring) => ring.map(([x, y, z]) => toWorld(x, y, z)));
    const N = rings.map((ring) => ring.map(() => [0, 0, 0]));
    const sub = (u, v) => [u[0] - v[0], u[1] - v[1], u[2] - v[2]];
    const cross = (u, v) => [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
    const add = (acc, v) => { acc[0] += v[0]; acc[1] += v[1]; acc[2] += v[2]; };
    for (let i = 0; i < R - 1; i++) for (let j = 0; j < NU; j++) {
      const j1 = (j + 1) % NU, a = P[i][j], b = P[i][j1], c = P[i + 1][j1], d = P[i + 1][j];
      const n1 = cross(sub(b, a), sub(c, a)), n2 = cross(sub(c, a), sub(d, a));
      add(N[i][j], n1); add(N[i][j1], n1); add(N[i + 1][j1], n1);
      add(N[i][j], n2); add(N[i + 1][j1], n2); add(N[i + 1][j], n2);
    }
    // orient normals outward (away from the ring centre)
    let score = 0;
    for (let i = 1; i < R - 1; i++) {
      const c = P[i].reduce((m, q) => [m[0] + q[0] / NU, m[1] + q[1] / NU, m[2] + q[2] / NU], [0, 0, 0]);
      for (let j = 0; j < NU; j += 7) { const o = sub(P[i][j], c), nn = N[i][j]; score += o[0] * nn[0] + o[1] * nn[1] + o[2] * nn[2]; }
    }
    const flip = score < 0 ? -1 : 1;
    const vert = (i, j) => {
      const [x, y, z, reg] = rings[i][j], q = P[i][j], nn = N[i][j], l = Math.hypot(...nn) || 1;
      out.push(q[0], q[1], q[2], flip * nn[0] / l, flip * nn[1] / l, flip * nn[2] / l, x / size.a, y / size.H, z / size.b, reg,
        ...attr.tint, ...attr.spot, ...attr.spotCol, attr.sel, attr.emit);
    };
    for (let i = 0; i < R - 1; i++) for (let j = 0; j < NU; j++) {
      const j1 = (j + 1) % NU;
      vert(i, j); vert(i, j1); vert(i + 1, j1);
      vert(i, j); vert(i + 1, j1); vert(i + 1, j);
    }
  }

  function pushSphere(out, c, r, color) {
    const nu = 32, nv = 20, pt = (i, j) => {
      const th = (i / nv) * Math.PI, ph = (j / nu) * Math.PI * 2;
      const n = [Math.sin(th) * Math.cos(ph), Math.cos(th), Math.sin(th) * Math.sin(ph)];
      return [c[0] + r * n[0], c[1] + r * n[1], c[2] + r * n[2], ...n];
    };
    const v = (i, j) => { out.push(...pt(i, j), 0, 0, 0, 0.5, ...color, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0.55); };
    for (let i = 0; i < nv; i++) for (let j = 0; j < nu; j++) { v(i, j); v(i, j + 1); v(i + 1, j + 1); v(i, j); v(i + 1, j + 1); v(i + 1, j); }
  }

  // ---- WebGL2 -------------------------------------------------------------
  const VS = `#version 300 es
  layout(location=0) in vec3 aPos; layout(location=1) in vec3 aNrm; layout(location=2) in vec3 aLoc; layout(location=3) in float aReg;
  layout(location=4) in vec4 aTint; layout(location=5) in vec4 aSpot; layout(location=6) in vec3 aSpotCol; layout(location=7) in float aSel; layout(location=8) in float aEmit;
  uniform mat4 uVP; out vec3 vN; out vec3 vW; out vec3 vL; out float vReg; out vec4 vTint; out vec4 vSpot; out vec3 vSpotCol; out float vSel; out float vEmit;
  void main(){ vN=aNrm; vW=aPos; vL=aLoc; vReg=aReg; vTint=aTint; vSpot=aSpot; vSpotCol=aSpotCol; vSel=aSel; vEmit=aEmit; gl_Position=uVP*vec4(aPos,1.0); }`;
  const FS = `#version 300 es
  precision highp float;
  in vec3 vN; in vec3 vW; in vec3 vL; in float vReg; in vec4 vTint; in vec4 vSpot; in vec3 vSpotCol; in float vSel; in float vEmit;
  uniform vec3 uEye; uniform vec3 uSelCol; out vec4 o;
  void main(){
    vec3 N = normalize(vN); // normals are oriented outward on the CPU (mirrored teeth have reversed winding)
    vec3 V = normalize(uEye - vW);
    float crown = smoothstep(0.47, 0.53, vReg);
    vec3 enamel = vec3(0.94, 0.92, 0.86), dentin = vec3(0.80, 0.72, 0.58);
    vec3 base = mix(dentin, enamel, crown);
    base = mix(base, vTint.rgb, vTint.a);
    if (vSpot.w > 0.0) {
      float d = length((vL - vSpot.xyz) * vec3(1.0, 2.2, 1.0)) / vSpot.w;
      float m = (1.0 - smoothstep(0.55, 1.0, d)) * crown;
      base = mix(base, vSpotCol * (0.75 + 0.25 * smoothstep(0.0, 0.6, d)), m);
    }
    vec3 L1 = normalize(vec3(0.1, 0.75, 0.75)), L2 = normalize(vec3(0.9, 0.25, 0.35)), L4 = normalize(vec3(-0.9, 0.25, 0.35)), L3 = normalize(vec3(0.0, -0.6, 0.6));
    float w1 = max(dot(N, L1) * 0.6 + 0.4, 0.0); w1 *= w1;
    float d2 = max(dot(N, L2), 0.0), d4 = max(dot(N, L4), 0.0), d3 = max(dot(N, L3), 0.0);
    float spec = pow(max(dot(N, normalize(L1 + V)), 0.0), 60.0) * mix(0.04, 0.40, crown) + pow(max(dot(N, normalize(L2 + V)), 0.0), 30.0) * 0.08 * crown;
    float fres = pow(1.0 - max(dot(N, V), 0.0), 3.0);
    float cerv = 1.0 - 0.25 * exp(-pow((vReg - 0.5) / 0.04, 2.0));
    float hemi = 0.5 + 0.5 * N.y;
    vec3 amb = mix(vec3(0.27, 0.30, 0.32), vec3(0.36, 0.36, 0.34), hemi);
    vec3 col = base * (amb + 0.72 * w1 * vec3(1.0, 0.97, 0.92) + 0.30 * (d2 + d4) * vec3(0.84, 0.93, 1.0) + 0.10 * d3 * vec3(0.55, 0.85, 0.85)) * cerv + spec;
    col += fres * 0.08 * vec3(0.55, 0.75, 0.8) * (1.0 - vSel);
    col = mix(col, col * 0.9 + uSelCol * 0.12, vSel);
    col = mix(col, uSelCol * 1.05, vSel * smoothstep(0.55, 0.92, fres) * 0.75);
    col = mix(col, vTint.rgb * (0.55 + 0.6 * w1) + fres * vTint.rgb, vEmit);
    o = vec4(col, 1.0);
  }`;

  const norm = (v) => { const l = Math.hypot(...v); return v.map((c) => c / l); };
  const crs = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  function mat4Persp(fovy, aspect, near, far) {
    const f = 1 / Math.tan(fovy / 2), nf = 1 / (near - far);
    return [f / aspect, 0, 0, 0, 0, f, 0, 0, 0, 0, (far + near) * nf, -1, 0, 0, 2 * far * near * nf, 0];
  }
  function mat4LookAt(e, c, up) {
    const z = norm([e[0] - c[0], e[1] - c[1], e[2] - c[2]]), x = norm(crs(up, z)), y = crs(z, x);
    return [x[0], y[0], z[0], 0, x[1], y[1], z[1], 0, x[2], y[2], z[2], 0, -dot(x, e), -dot(y, e), -dot(z, e), 1];
  }
  function mul(a, b) { const o = new Array(16).fill(0); for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) for (let k = 0; k < 4; k++) o[c * 4 + r] += a[k * 4 + r] * b[c * 4 + k]; return o; }

  function createViewer(canvas, findings, options) {
    const gl = canvas.getContext('webgl2', { antialias: true, premultipliedAlpha: true, alpha: true, preserveDrawingBuffer: true });
    if (!gl) throw new Error('WebGL2 indisponible');
    const sh = (type, src) => { const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s); if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s)); return s; };
    const prog = gl.createProgram();
    gl.attachShader(prog, sh(gl.VERTEX_SHADER, VS)); gl.attachShader(prog, sh(gl.FRAGMENT_SHADER, FS)); gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(prog));
    let scene, count;
    const buf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    function update(newFindings, selected) {
      scene = buildScene(newFindings, { ...options, selected });
      count = scene.data.length / STRIDE;
      gl.bindBuffer(gl.ARRAY_BUFFER, buf); gl.bufferData(gl.ARRAY_BUFFER, scene.data, gl.DYNAMIC_DRAW);
    }
    update(findings, options.selected);
    const vao = gl.createVertexArray(); gl.bindVertexArray(vao);
    let off = 0;
    [3, 3, 3, 1, 4, 4, 3, 1, 1].forEach((size, i) => { gl.enableVertexAttribArray(i); gl.vertexAttribPointer(i, size, gl.FLOAT, false, STRIDE * 4, off * 4); off += size; });
    const state = { yaw: options.yaw ?? 24, pitch: options.pitch ?? 4, dist: options.dist ?? 150, target: options.target || [0, 4, -26] };
    function draw() {
      const w = canvas.width, h = canvas.height, r = state.dist, yw = state.yaw * deg, pt = state.pitch * deg;
      const eye = [state.target[0] + r * Math.sin(yw) * Math.cos(pt), state.target[1] + r * Math.sin(pt), state.target[2] + r * Math.cos(yw) * Math.cos(pt)];
      const vp = mul(mat4Persp((options.fov || 30) * deg, w / h, 10, 600), mat4LookAt(eye, state.target, [0, 1, 0]));
      gl.viewport(0, 0, w, h); gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      gl.enable(gl.DEPTH_TEST); gl.useProgram(prog); gl.bindVertexArray(vao);
      gl.uniformMatrix4fv(gl.getUniformLocation(prog, 'uVP'), false, vp);
      gl.uniform3fv(gl.getUniformLocation(prog, 'uEye'), eye);
      gl.uniform3fv(gl.getUniformLocation(prog, 'uSelCol'), options.selColor || [0.72, 0.89, 0.83]);
      gl.drawArrays(gl.TRIANGLES, 0, count);
      const project = (q) => {
        const x = vp[0] * q[0] + vp[4] * q[1] + vp[8] * q[2] + vp[12], y = vp[1] * q[0] + vp[5] * q[1] + vp[9] * q[2] + vp[13];
        const ww = vp[3] * q[0] + vp[7] * q[1] + vp[11] * q[2] + vp[15];
        return [x / ww * 0.5 + 0.5, 0.5 - y / ww * 0.5];
      };
      const out = {};
      for (const [fdi, l] of Object.entries(scene.labels)) out[fdi] = { top: project(l.top), cervical: project(l.cervical), jaw: l.jaw };
      return out;
    }
    return { draw, update, state };
  }

  global.DentVisionDentition = { createViewer };
})(window);
