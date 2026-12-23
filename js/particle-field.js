// Shared by index.html and products/index.html. The page defines `reduceMotion`.
// ── Particle field ────────────────────────────────────────────────────
// A 2D-canvas port of the particle field on antigravity.google. The
// original is a Three.js GPGPU sim (positions ping-ponged through a
// 256x256 float render target); the maths below is a direct transcription
// of its two shaders, so the motion reads the same without pulling a
// ~600KB WebGL dependency back onto the page.
//
// The shape of the effect:
//   · points are blue-noise scattered (Poisson disc), never a grid;
//   · a ring of radius ~0.175 pulses around a heavily-lagged cursor;
//   · points inside the ring band swell and get pushed outward;
//   · each point draws as a 2.5:1 capsule rotated to FACE the ring -
//     that radial orientation is what makes it read as a shockwave
//     rather than as drifting confetti;
//   · slow simplex noise drives both an organic scale field (so dashes
//     also appear well away from the ring) and the colour ramp.
//
// Units are the original's local space; SCALE converts to CSS pixels.
// Tuning constants are named after the uniforms they came from.
const FIELD = {
  RING_W1: 0.107,   // uRingWidth
  RING_W2: 0.05,    // uRingWidth2
  RING_DISP: 0.15,  // uRingDisplacement
  // Everything below is tuned to match the reference field measured off
  // antigravity.google directly (canvas extracted, ink density / blob
  // count / mean dash length / mean colour compared), rather than by eye.
  SPACING: 0.0132,  // Poisson minDistance
  FOLLOW: 0.02,     // ring lerp toward cursor - theirs trails lazily
  TIME: 1.0,        // multiplier on the shaders' internal clock
  SIZE: 1.72,       // dash length coefficient
  // Their light-theme palette, exactly: Google blue, red, yellow.
  C1: [44, 100, 237],   // #2c64ed
  C2: [248, 66, 66],    // #f84242
  C3: [255, 207, 3],    // #ffcf03
};

// Compact 3D simplex noise (Gustavson). Needed because the whole look
// depends on several octaves of snoise per particle per frame.
const snoise = (() => {
  const grad = [[1,1,0],[-1,1,0],[1,-1,0],[-1,-1,0],[1,0,1],[-1,0,1],[1,0,-1],[-1,0,-1],
                [0,1,1],[0,-1,1],[0,1,-1],[0,-1,-1]];
  const p = new Uint8Array(256);
  let seed = 1337;
  for (let i = 0; i < 256; i++) p[i] = i;
  for (let i = 255; i > 0; i--) {           // deterministic shuffle
    seed = (seed * 1664525 + 1013904223) >>> 0;
    const j = seed % (i + 1);
    const t = p[i]; p[i] = p[j]; p[j] = t;
  }
  const perm = new Uint8Array(512);
  const permMod12 = new Uint8Array(512);
  for (let i = 0; i < 512; i++) { perm[i] = p[i & 255]; permMod12[i] = perm[i] % 12; }

  const F3 = 1 / 3, G3 = 1 / 6;
  return function (xin, yin, zin) {
    const s = (xin + yin + zin) * F3;
    const i = Math.floor(xin + s), j = Math.floor(yin + s), k = Math.floor(zin + s);
    const t = (i + j + k) * G3;
    const x0 = xin - (i - t), y0 = yin - (j - t), z0 = zin - (k - t);
    let i1, j1, k1, i2, j2, k2;
    if (x0 >= y0) {
      if (y0 >= z0)      { i1=1;j1=0;k1=0; i2=1;j2=1;k2=0; }
      else if (x0 >= z0) { i1=1;j1=0;k1=0; i2=1;j2=0;k2=1; }
      else               { i1=0;j1=0;k1=1; i2=1;j2=0;k2=1; }
    } else {
      if (y0 < z0)       { i1=0;j1=0;k1=1; i2=0;j2=1;k2=1; }
      else if (x0 < z0)  { i1=0;j1=1;k1=0; i2=0;j2=1;k2=1; }
      else               { i1=0;j1=1;k1=0; i2=1;j2=1;k2=0; }
    }
    const x1=x0-i1+G3, y1=y0-j1+G3, z1=z0-k1+G3;
    const x2=x0-i2+2*G3, y2=y0-j2+2*G3, z2=z0-k2+2*G3;
    const x3=x0-1+3*G3, y3=y0-1+3*G3, z3=z0-1+3*G3;
    const ii=i&255, jj=j&255, kk=k&255;
    let n = 0;
    let t0 = 0.6 - x0*x0 - y0*y0 - z0*z0;
    if (t0 > 0) { const g = grad[permMod12[ii+perm[jj+perm[kk]]]]; t0*=t0; n += t0*t0*(g[0]*x0+g[1]*y0+g[2]*z0); }
    let t1 = 0.6 - x1*x1 - y1*y1 - z1*z1;
    if (t1 > 0) { const g = grad[permMod12[ii+i1+perm[jj+j1+perm[kk+k1]]]]; t1*=t1; n += t1*t1*(g[0]*x1+g[1]*y1+g[2]*z1); }
    let t2 = 0.6 - x2*x2 - y2*y2 - z2*z2;
    if (t2 > 0) { const g = grad[permMod12[ii+i2+perm[jj+j2+perm[kk+k2]]]]; t2*=t2; n += t2*t2*(g[0]*x2+g[1]*y2+g[2]*z2); }
    let t3 = 0.6 - x3*x3 - y3*y3 - z3*z3;
    if (t3 > 0) { const g = grad[permMod12[ii+1+perm[jj+1+perm[kk+1]]]]; t3*=t3; n += t3*t3*(g[0]*x3+g[1]*y3+g[2]*z3); }
    return 32 * n;
  };
})();

function smoothstep(edge0, edge1, x) {
  const t = Math.min(1, Math.max(0, (x - edge0) / (edge1 - edge0)));
  return t * t * (3 - 2 * t);
}

// Bridson Poisson-disc sampling - blue noise, so the field never shows
// the diagonal banding a jittered grid would.
function poissonDisc(width, height, minDist, k) {
  const cell = minDist / Math.SQRT2;
  const cols = Math.ceil(width / cell), rows = Math.ceil(height / cell);
  const grid = new Int32Array(cols * rows).fill(-1);
  const pts = [], active = [];
  function add(x, y) {
    const idx = pts.length / 2;
    pts.push(x, y); active.push(idx);
    grid[Math.floor(y / cell) * cols + Math.floor(x / cell)] = idx;
  }
  function ok(x, y) {
    if (x < 0 || y < 0 || x >= width || y >= height) return false;
    const cx = Math.floor(x / cell), cy = Math.floor(y / cell);
    for (let yy = Math.max(0, cy - 2); yy <= Math.min(rows - 1, cy + 2); yy++) {
      for (let xx = Math.max(0, cx - 2); xx <= Math.min(cols - 1, cx + 2); xx++) {
        const id = grid[yy * cols + xx];
        if (id === -1) continue;
        const dx = pts[id * 2] - x, dy = pts[id * 2 + 1] - y;
        if (dx * dx + dy * dy < minDist * minDist) return false;
      }
    }
    return true;
  }
  add(Math.random() * width, Math.random() * height);
  while (active.length) {
    const ai = (Math.random() * active.length) | 0;
    const id = active[ai];
    const px = pts[id * 2], py = pts[id * 2 + 1];
    let placed = false;
    for (let i = 0; i < k; i++) {
      const ang = Math.random() * Math.PI * 2;
      const rad = minDist * (1 + Math.random());
      const nx = px + Math.cos(ang) * rad, ny = py + Math.sin(ang) * rad;
      if (ok(nx, ny)) { add(nx, ny); placed = true; break; }
    }
    if (!placed) active.splice(ai, 1);
  }
  return pts;
}

function initParticleField() {
  const canvas = document.getElementById('auraCanvas');
  if (!canvas || reduceMotion) return;
  const ctx = canvas.getContext('2d', { alpha: true });
  if (!ctx) return;

  const coarse = !window.matchMedia('(hover: hover) and (pointer: fine)').matches;
  let W = 0, H = 0, dpr = 1, SCALE = 1;
  let parts = null, n = 0;

  // Per-particle persistent state, kept in flat typed arrays - this is
  // the CPU stand-in for their position render target.
  let refX, refY, stX, stY, stScale, stVel, seedA;

  function build() {
    const rect = canvas.getBoundingClientRect();
    W = Math.max(1, rect.width); H = Math.max(1, rect.height);
    // Cap DPR against a pixel budget: this is a decorative full-screen
    // layer, and painting it at 3x on a phone - or 2x on a 1440p monitor,
    // which is a 3840x2160 clear every frame - is the fastest way to lose
    // the frame budget.
    dpr = Math.min(window.devicePixelRatio || 1, 2);
    const BUDGET = 2_600_000;
    if (W * H * dpr * dpr > BUDGET) {
      dpr = Math.max(1, Math.sqrt(BUDGET / (W * H)));
    }
    canvas.width = Math.round(W * dpr);
    canvas.height = Math.round(H * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    // Their camera maths works out to this many CSS px per local unit.
    SCALE = H * 2.216;

    // Generate over a margin so displaced points never pop in at the edges.
    const marginU = 0.06;
    const wU = W / SCALE + marginU * 2, hU = H / SCALE + marginU * 2;
    const spacing = coarse ? FIELD.SPACING * 1.5 : FIELD.SPACING;
    const raw = poissonDisc(wU, hU, spacing, 12);

    n = raw.length / 2;
    refX = new Float32Array(n); refY = new Float32Array(n);
    stX = new Float32Array(n); stY = new Float32Array(n);
    stScale = new Float32Array(n); stVel = new Float32Array(n);
    seedA = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      const x = raw[i * 2] - marginU - (W / SCALE) / 2;
      const y = raw[i * 2 + 1] - marginU - (H / SCALE) / 2;
      refX[i] = x; refY[i] = y;
      stX[i] = x; stY[i] = y;
      seedA[i] = Math.random();
    }
  }

  // Ring position: lerps toward the cursor when the pointer is on the
  // page, otherwise drifts on its own slow noise path - same fallback the
  // original uses so the field is never frozen.
  let ringX = 0, ringY = 0, curX = 0, curY = 0;
  let hasPointer = false;
  let pointerX = 0, pointerY = 0;
  let t0 = performance.now();
  let live = false;
  let muted = false;
  let muteTimer = 0;

  function frame(now) {
    const time = (now - t0) / 1000;
    const rt = time * FIELD.TIME;

    const driftX = snoise(rt * 0.33, 94.234, 0) * 0.2;
    const driftY = snoise(rt * 0.375, 21.028, 0) * 0.1;
    if (hasPointer) {
      curX = ((pointerX / W) - 0.5) * (W / SCALE) * 1.75 + driftX * 0.1;
      curY = -((pointerY / H) - 0.5) * (H / SCALE) * 1.75 + driftY * 0.1;
    } else {
      curX = driftX; curY = driftY;
    }
    ringX += (curX - ringX) * FIELD.FOLLOW;
    ringY += (curY - ringY) * FIELD.FOLLOW;

    const R = 0.175 + Math.sin(rt) * 0.03 + Math.cos(rt * 3) * 0.02;
    const st = rt * 0.5;   // the shaders' `time`
    const W1 = FIELD.RING_W1, W2 = FIELD.RING_W2;
    const RING_REACH = R + Math.max(W1, W2) + 0.02;

    ctx.clearRect(0, 0, W, H);

    const cx = W / 2, cy = H / 2;
    const sizeK = FIELD.SIZE * (W / 2000);
    const SUBPIXEL = 1.05;  // below this length a dash is mostly coverage-faded

    for (let i = 0; i < n; i++) {
      const rx = refX[i], ry = refY[i];

      const ddx = rx - ringX, ddy = ry - ringY;
      const dist = Math.sqrt(ddx * ddx + ddy * ddy);

      // Outside the ring's reach t1, t2 and t3 are all provably zero, so
      // the two noise lookups feeding them can be skipped outright. The
      // 0.02 guard covers the noise0 jitter, which only displaces by
      // 0.005. Only the ambient nS term survives out here, which takes
      // the common case from three noise evaluations down to one.
      let t1 = 0, t2 = 0, t3 = 0, tt = 0;
      if (dist < RING_REACH) {
        const noise0 = snoise(rx * 0.2 + 18.4924, ry * 0.2 + 72.9744, st * 0.5);
        const ex = rx + noise0 * 0.005 - ringX, ey = ry + noise0 * 0.005 - ringY;
        const dist1 = Math.sqrt(ex * ex + ey * ey);

        t1 = smoothstep(R - W1 * 2, R, dist) - smoothstep(R, R + W1, dist1);
        t2 = smoothstep(R - W2 * 2, R, dist) - smoothstep(R, R + W2, dist1);
        t3 = smoothstep(R + W2, R, dist);

        t1 = t1 * t1;
        t2 = t2 * t2 * t2;

        tt = t1 + t2 * 3 + t3 * 0.4;
        if (t3 > 0) {
          tt += snoise(rx * 30 + 11.4924, ry * 30 + 12.9744, st * 0.5) * t3 * 0.5;
        }
      }
      const nS = snoise(rx * 2 + 18.4924, ry * 2 + 72.9744, st * 0.5);
      const b = (nS + 1.5) * 0.5;
      tt += b * b * 0.6;

      // Scale eases toward the target, which is what makes dashes fade
      // in and out instead of blinking.
      let scale = stScale[i];
      scale += (tt - scale) * 0.2;
      stScale[i] = scale;

      let vel = stVel[i] * 0.5 + scale * 0.25;
      stVel[i] = vel;

      const alpha = smoothstep(0.1, 0.2, scale);
      if (alpha < 0.01) continue;   // discarded in the shader too

      const noise1 = snoise(rx * 4 + 88.494, ry * 4 + 32.4397, st * 0.35);
      const noise2 = snoise(rx * 4 + 50.904, ry * 4 + 120.947, st * 0.35);
      const noise3 = snoise(rx * 20 + 18.4924, ry * 20 + 72.9744, st * 0.5);
      const noise4 = snoise(rx * 20 + 50.904, ry * 20 + 120.947, st * 0.5);

      const clampD = Math.min(1, Math.max(0, dist));
      const dispX = noise1 * 0.03 + noise3 * 0.005 + Math.sin(rx * 20 + st * 4) * 0.02 * clampD;
      const dispY = noise2 * 0.03 + noise4 * 0.005 + Math.cos(ry * 20 + st * 3) * 0.02 * clampD;

      const push = Math.pow(Math.max(0, t2), 0.75) * FIELD.RING_DISP;
      const pxs = stX[i] * 0.8 - (ringX - (rx + dispX)) * push;
      const pys = stY[i] * 0.8 - (ringY - (ry + dispY)) * push;

      const fx = rx + dispX + pxs * 0.25;
      const fy = ry + dispY + pys * 0.25;
      stX[i] = fx; stY[i] = fy;

      // Colour: 3-stop ramp driven by a slow noise field, pivot at 0.8.
      let nc = (snoise(fx * 2 + 74.664, fy * 2 + 91.556, st) + 1) * 0.5;
      const prog = smoothstep(0, 0.75, nc * nc);
      let c0, c1b, m;
      if (prog < 0.8) { c0 = FIELD.C1; c1b = FIELD.C2; m = prog / 0.8; }
      else { c0 = FIELD.C2; c1b = FIELD.C3; m = (prog - 0.8) / 0.2; }
      const vk = Math.min(1, Math.max(0, vel));   // light theme dims by velocity
      const r = ((c0[0] + (c1b[0] - c0[0]) * m) * vk) | 0;
      const g = ((c0[1] + (c1b[1] - c0[1]) * m) * vk) | 0;
      const bl = ((c0[2] + (c1b[2] - c0[2]) * m) * vk) | 0;

      // Dashes face the ring, jittered by noise - the signature detail.
      const ang = Math.atan2(fy - ringY, fx - ringX);
      const noiseAngle = snoise(fx * 10 + 18.4924, fy * 10 + 72.9744, st * 1.7);
      const rot = -(ang + noiseAngle * 0.5);

      // In the original, quiet particles vanish because gl_PointSize
      // falls below a pixel - coverage, not opacity, does the fading.
      // Canvas has no sub-pixel rasterisation, so fold that lost coverage
      // into alpha instead; without this the calm areas end up ~10x too
      // busy and the field reads as confetti rather than a shockwave.
      // Their rounded box is 1.0 x 0.4 of the point quad with a near-binary
      // edge (smoothstep(.1, 0., sd)). Canvas antialiasing is much softer:
      // at 0.4 ratio a ~3px dash is *all* edge pixels, which washes the
      // colour out to roughly half opacity. Drawing it chunkier restores
      // the reference's solidity; SIZE/SPACING below compensate for the
      // extra ink so the measured density still matches.
      const len = scale * sizeK;
      const thick = len * 0.52;
      let a = alpha;
      if (len < SUBPIXEL) { const k = len / SUBPIXEL; a *= k * k; }
      if (a < 0.012) continue;

      const sx = cx + fx * SCALE;
      const sy = cy - fy * SCALE;     // GL y-up -> canvas y-down

      ctx.save();
      ctx.translate(sx, sy);
      ctx.rotate(rot);
      ctx.globalAlpha = a;
      ctx.fillStyle = 'rgb(' + r + ',' + g + ',' + bl + ')';
      ctx.beginPath();
      const dl = Math.max(len, 0.55), dt = Math.max(thick, 0.45);
      const rr = Math.min(dt / 2, dl / 2);
      if (ctx.roundRect) ctx.roundRect(-dl / 2, -dt / 2, dl, dt, rr);
      else ctx.rect(-dl / 2, -dt / 2, dl, dt);
      ctx.fill();
      ctx.restore();
    }

    if (!live) { live = true; canvas.classList.add('is-live'); }
    raf = requestAnimationFrame(frame);
  }

  let raf = 0;

  // Hand the screen over to sections with their own dots (contact's canvas,
  // the SecureVault lock). Muting is not just cosmetic - once faded out we
  // stop simulating entirely, so the field costs nothing while muted.
  const owners = ['contact', 'securevault'].map((id) => document.getElementById(id)).filter(Boolean);
  if (owners.length) {
    const scroller = document.querySelector('.snap-container');
    const over = new Map();
    const io = new IntersectionObserver((entries) => {
      entries.forEach((entry) => over.set(entry.target, entry.intersectionRatio > 0.45));
      muted = [...over.values()].some(Boolean);
      canvas.classList.toggle('is-muted', muted);
      if (muted) {
        // Let the opacity transition finish before we stop painting.
        clearTimeout(muteTimer);
        muteTimer = setTimeout(() => {
          if (muted && raf) { cancelAnimationFrame(raf); raf = 0; ctx.clearRect(0, 0, W, H); }
        }, 700);
      } else {
        clearTimeout(muteTimer);
        if (!raf && !document.hidden) raf = requestAnimationFrame(frame);
      }
    }, { root: scroller || null, threshold: [0, 0.45, 0.8] });
    owners.forEach((el) => io.observe(el));
  }

  window.addEventListener('pointermove', (e) => {
    hasPointer = true; pointerX = e.clientX; pointerY = e.clientY;
  }, { passive: true });
  window.addEventListener('pointerleave', () => { hasPointer = false; }, { passive: true });

  let resizeTimer = 0;
  window.addEventListener('resize', () => {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(build, 200);
  }, { passive: true });

  // Stop burning frames when the tab is hidden.
  document.addEventListener('visibilitychange', () => {
    if (document.hidden) { cancelAnimationFrame(raf); raf = 0; }
    else if (!raf && !muted) { t0 = performance.now() - 1000; raf = requestAnimationFrame(frame); }
  });

  build();
  raf = requestAnimationFrame(frame);
}
