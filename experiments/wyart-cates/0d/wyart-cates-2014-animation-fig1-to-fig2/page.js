// Fig. 1 of Wyart and Cates (2014) evolves into Fig. 2.
//
// One number T gives the full picture: T = 3 is "step 3 is complete", T = 2.4 is 40 % of the way from step 2 to step 3.
//   STEPS      text and target state of each step (edit the presentation here)
//   stateAt(T) target states of two steps, mixed
//   draw(T)    makes the SVG scene from this state
(function () {
  'use strict';

  // ------------------------------------------------------------------ 1. model (units: lambda = 1, P* = 1)
  const PHI0 = 0.64, PHIM = 0.58, DELTA = PHI0 - PHIM;                 // Fig. 1 caption, p. 3
  // Fig. 1 legend, p. 3. The legend is rounded: 0.5536, 0.5608, 0.5752, 0.5776 and 0.592 are fitted to the printed curves.
  const FAMILY = [0.472, 0.508, 0.544, 0.5536, 0.5608, 0.568, 0.5752, 0.5776, 0.58, 0.592];
  const PHI_A = 0.56;                                                 // the curve that we follow
  const phiJ = p => PHIM + DELTA * Math.exp(-p);                       // eq. (4) with f = 1 - exp(-p)
  const rate = (p, phi) => p * (phiJ(p) - phi) ** 2;                   // eq. (3), solved for the strain rate
  const pJam = phi => (phi > PHIM ? -Math.log((phi - PHIM) / DELTA) : Infinity);  // phi_J(p) = phi
  const turnPhi = p => PHIM + DELTA * (1 - 2 * p) * Math.exp(-p);      // phi with a turning point at p (d rate/dp = 0)
  const turnRate = p => p * (2 * DELTA * p * Math.exp(-p)) ** 2;       // its strain rate
  const P_TIP = 1.5, PHI_DST = turnPhi(P_TIP);                         // the tip of the hysteresis zone

  function bisect(f, a, b) {                                           // root of f between a and b
    const sa = Math.sign(f(a));
    for (let i = 0; i < 60; i++) { const m = (a + b) / 2; if (Math.sign(f(m)) === sa) a = m; else b = m; }
    return (a + b) / 2;
  }
  const pPlus = phi => (phi > PHI_DST && phi < PHI0 ? bisect(p => turnPhi(p) - phi, 0, P_TIP) : NaN);
  const pMinus = phi => (phi > PHI_DST && phi < PHIM ? bisect(p => turnPhi(p) - phi, P_TIP, 60) : NaN);

  // ------------------------------------------------------------------ 2. steps
  // img1, img2: original figures. fam: other curves. lin: log (0) to linear axes (1). flip: exchange of the axes.
  // dots: turning points. right: second panel. move: dots go to the second panel. phi: the curve on the left.
  // zone: colours and names of the regions. walk: 0 to 1, up and down at phi = 0.56. sec: duration of the step.
  const g = 'γ<span class="dot">˙</span>', f = '<i>φ</i>', ph = v => `${f} = ${v}`;
  const STEPS = [
    { sec: 1, title: 'Fig. 1 of the paper',
      text: `Each curve is one suspension with a fixed ${f}. It shows the pressure <i>p</i> for each strain rate <i>${g}</i>.`,
      to: { img1: 1, fam: 1, main: 1, phi: PHI_A } },
    { sec: 2, title: 'The same figure, calculated',
      text: `Equations (3) and (4) of the paper give all these curves. We follow one of them: <b>${ph('0.56')}</b>.`,
      to: { img1: 0 } },
    { sec: 3.5, title: 'Look at one curve with linear axes',
      text: 'The other curves go away, and the logarithmic axes become linear. Now the <b>S-shape</b> is clear.',
      to: { fam: 0, lin: 1 } },
    { sec: 2, title: 'The S-shape has two turning points',
      text: `At the <b style="color:var(--up)">blue point</b> the stress jumps up. At the <b style="color:var(--down)">orange point</b> it jumps down. Only these two points go into Fig. 2.`,
      to: { dots: 1 } },
    { sec: 3.5, title: 'Exchange the axes',
      text: `Turn the figure over its diagonal. The curve stays the same, but <i>${g}</i> is now on the <b>vertical</b> axis, as in Fig. 2.`,
      to: { flip: 1 } },
    { sec: 3.5, title: 'Carry the two points to a new figure',
      text: `The new figure has ${f} on the horizontal axis. The two points keep their height <i>${g}</i>, and they go to <b>${ph('0.56')}</b>.`,
      to: { right: 1, move: 1 } },
    { sec: 5, title: `Make ${f} smaller: the two points meet`,
      text: `The S-shape becomes weaker. At <b>${ph('0.553')}</b> the points meet, and then they disappear. This tip is ${f}<sub>DST</sub>: below it there is no S-shape.`,
      to: { phi: 0.548 } },
    { sec: 6, title: `Make ${f} larger: the two points move apart`,
      text: `The points draw two lines. At <b>${f}<sub>m</sub> = 0.58</b> the orange point comes to <i>${g}</i> = 0. The state with friction cannot flow any more.`,
      to: { phi: PHIM } },
    { sec: 6, title: `Above ${f}<sub>m</sub>: the curve jams`,
      text: `Only the blue point stays. At a larger pressure the curve comes back to <i>${g}</i> = 0, and the flow stops. This is <b style="color:var(--jam)">jamming</b>.`,
      to: { phi: 0.592 } },
    { sec: 4, title: `The blue line ends at ${f}<sub>0</sub> = 0.64`,
      text: `Nearer to ${f}<sub>0</sub>, a smaller pressure is sufficient to jam the suspension. At ${f}<sub>0</sub> it jams also without friction.`,
      to: { phi: 0.638 } },
    { sec: 3, title: 'The two lines divide the map into regions',
      text: `<b>A</b>: contacts with friction, flow. <b>B</b>: almost no friction, flow. <b>C</b>: jammed. Between the two lines, A and B are both possible.`,
      to: { zone: 1, phi: PHI_A } },
    { sec: 11, linear: true, title: `Use the map: ${ph('0.56')}, up and down`,
      text: `Increase <i>${g}</i>: the stress jumps at the <b style="color:var(--up)">blue line</b>. Decrease it: the stress jumps back later, at the <b style="color:var(--down)">orange line</b>. This is <b>hysteresis</b>.`,
      to: { walk: 1 } },
    { sec: 3, title: 'This is Fig. 2 of the paper',
      text: 'The original figure has the same two lines and the same regions. Its small inset shows the same map, with <i>p</i> on the vertical axis.',
      to: { img2: 1 } },
  ];
  const LAST = STEPS.length - 1;
  const START = { img1: 0, img2: 0, fam: 0, main: 0, lin: 0, flip: 0, dots: 0, right: 0, move: 0, phi: PHI_A, zone: 0, walk: 0 };
  const TARGET = [];
  STEPS.forEach((s, i) => { TARGET[i] = Object.assign({}, i ? TARGET[i - 1] : START, s.to); });

  const clamp = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x));
  const ease = x => x * x * (3 - 2 * x);
  const mix = (a, b, t) => a + (b - a) * t;
  const part = (x, a, b) => ease(clamp((x - a) / (b - a)));            // progress of a part of a step

  function stateAt(T) {
    const i = Math.min(LAST, Math.ceil(T - 1e-9)), k = Math.max(0, i - 1);
    const t = i === k ? 1 : T - k, e = STEPS[i].linear ? t : ease(t);
    const s = {};
    for (const key in START) s[key] = mix(TARGET[k][key], TARGET[i][key], e);
    // range of phi that the points have drawn in the second figure
    s.lo = T <= 5 ? PHI_A : T <= 6 ? Math.max(PHI_DST, s.phi) : PHI_DST;
    s.hi = T <= 6 ? PHI_A : T <= 9 ? Math.max(PHI_A, s.phi) : PHI0;
    return s;
  }

  // ------------------------------------------------------------------ 3. geometry (SVG units)
  const L = { w: 438, h: 470, y: 36, xMid: 360, xLeft: 70 };           // first panel; it starts in the middle
  const R = { x: 690, w: 416, h: 470, y: 36, f0: 0.53, f1: 0.64, g1: 3 };  // second panel: limits of Fig. 2
  const LOG = { g0: 1.71e-5, g1: 0.866, p0: 0.1, p1: 100 };            // limits of Fig. 1
  const LIN = { g: 3e-3, p: 6 };                                       // linear limits of the first panel
  // frames in the images, in pixels: left, top, width, height, image size
  const PIX1 = { l: 84, t: 24.5, w: 592, h: 635, W: 718, H: 736 };
  const PIX2 = { l: 113, t: 54, w: 699, h: 789.5, W: 865, H: 931 };

  const logU = (v, a, b) => Math.log(Math.max(v, 1e-12) / a) / Math.log(b / a);
  const uG = (v, s) => mix(logU(v, LOG.g0, LOG.g1), v / LIN.g, s.lin);  // position on the strain-rate axis, 0 to 1
  const uP = (v, s) => mix(logU(v, LOG.p0, LOG.p1), v / LIN.p, s.lin);  // position on the pressure axis, 0 to 1
  function xyL(gd, p, s, x0) {                                         // point in the first panel
    const a = uG(gd, s), b = uP(p, s);
    return [x0 + L.w * mix(a, b, s.flip), L.y + L.h * (1 - mix(b, a, s.flip))];
  }
  const xR = phi => R.x + R.w * (phi - R.f0) / (R.f1 - R.f0);
  const yR = gd => R.y + R.h * (1 - 1e3 * gd / R.g1);

  // ------------------------------------------------------------------ 4. drawing helpers
  const svg = document.getElementById('scene');
  const num = v => (Math.abs(v) > 5000 ? Math.sign(v) * 5000 : v).toFixed(1);
  const poly = pts => pts.map((q, i) => (i ? 'L' : 'M') + num(q[0]) + ',' + num(q[1])).join('');
  const line = (x1, y1, x2, y2, a) => `<line x1="${num(x1)}" y1="${num(y1)}" x2="${num(x2)}" y2="${num(y2)}" ${a}/>`;
  const path = (d, a) => `<path d="${d}" fill="none" ${a}/>`;
  const text = (x, y, t, a = '') => `<text x="${num(x)}" y="${num(y)}" ${a}>${t}</text>`;
  const dot = (q, r, c, o = 1) => `<circle cx="${num(q[0])}" cy="${num(q[1])}" r="${r}" fill="${c}" stroke="var(--surface)" stroke-width="1.5" opacity="${o}"/>`;
  const group = (o, body, a = '') => (o > 0.003 ? `<g opacity="${o.toFixed(3)}" ${a}>${body}</g>` : '');
  const pow = e => `10<tspan dy="-6" font-size="11">${String(e).replace('-', '−')}</tspan>`;
  const GD = '<tspan class="i">γ</tspan><tspan class="i" dx="-8">˙</tspan>';              // gamma with a dot, for all fonts
  const sub = (a, b) => `${a}<tspan dy="5" font-size="12">${b}</tspan>`;

  // pressures for one curve: dense where the curve turns; it stops where the suspension jams
  const GRID = [];
  for (let i = 0; i <= 420; i++) GRID.push(10 ** (-3 + 5.1 * i / 420));
  function curve(phi, s, x0) {
    const pj = pJam(phi), pts = [];
    for (const p of GRID) { if (p >= pj) break; pts.push(xyL(rate(p, phi), p, s, x0)); }
    if (pj < 200) pts.push(xyL(s.lin > 0.99 ? 0 : 1e-9, pj, s, x0));
    return poly(pts);
  }

  function axesLeft(s, x0) {
    const y1 = L.y + L.h;
    let logT = '', linT = '', flipT = '';
    for (let e = -4; e <= -1; e++) { const x = x0 + L.w * uG(10 ** e, s); logT += line(x, y1, x, y1 - 6, 'class="tick"') + text(x, y1 + 21, pow(e), 'text-anchor="middle"'); }
    for (let e = -1; e <= 2; e++) { const y = L.y + L.h * (1 - uP(10 ** e, s)); logT += line(x0, y, x0 + 6, y, 'class="tick"') + text(x0 - 8, y + 5, pow(e), 'text-anchor="end"'); }
    for (let v = 0; v <= 3; v += 0.5) {
      const x = x0 + L.w * v / 3, y = L.y + L.h * (1 - v / 3);
      linT += line(x, y1, x, y1 - 6, 'class="tick"') + text(x, y1 + 21, v, 'text-anchor="middle"');
      flipT += line(x0, y, x0 + 6, y, 'class="tick"') + text(x0 - 8, y + 5, v, 'text-anchor="end"');
    }
    for (let v = 0; v <= 6; v++) {
      const x = x0 + L.w * v / 6, y = L.y + L.h * (1 - v / 6);
      linT += line(x0, y, x0 + 6, y, 'class="tick"') + text(x0 - 8, y + 5, v, 'text-anchor="end"');
      flipT += line(x, y1, x, y1 - 6, 'class="tick"') + text(x, y1 + 21, v, 'text-anchor="middle"');
    }
    const xm = x0 + L.w / 2, ym = L.y + L.h / 2;
    const bottom = t => text(xm, y1 + 47, t, 'text-anchor="middle"');
    const side = t => text(x0 - 44, ym, t, `text-anchor="middle" transform="rotate(-90 ${num(x0 - 44)} ${num(ym)})"`);
    const G = 'strain rate ' + GD, G3 = G + ' × 10³', P = 'pressure <tspan class="i">p</tspan>';
    const aLog = 1 - part(s.lin, 0, 0.5), aLin = part(s.lin, 0.5, 1) * (1 - part(s.flip, 0, 0.3)), aFlip = part(s.flip, 0.7, 1);
    return group(aLog, logT + bottom(G) + side(P)) + group(aLin, linT + bottom(G3) + side(P)) + group(aFlip, flipT + bottom(P) + side(G3));
  }

  function axesRight() {
    const y1 = R.y + R.h;
    let t = `<rect x="${R.x}" y="${R.y}" width="${R.w}" height="${R.h}" class="frame"/>`;
    for (let v = 0.54; v < 0.645; v += 0.02) t += line(xR(v), y1, xR(v), y1 - 6, 'class="tick"') + text(xR(v), y1 + 21, v.toFixed(2), 'text-anchor="middle"');
    for (let v = 0; v <= 3; v += 0.5) t += line(R.x, yR(v / 1e3), R.x + 6, yR(v / 1e3), 'class="tick"') + text(R.x - 8, yR(v / 1e3) + 5, v, 'text-anchor="end"');
    const xs = R.x - 44, ym = R.y + R.h / 2;
    return t + text(R.x + R.w / 2, y1 + 47, 'volume fraction <tspan class="i">φ</tspan>', 'text-anchor="middle"') +
      text(xs, ym, 'strain rate ' + GD + ' × 10³', `text-anchor="middle" transform="rotate(-90 ${xs} ${ym})"`);
  }

  // one line of Fig. 2: the turning points for p from a to b, if their phi is in the drawn range
  function boundary(a, b, lo, hi) {
    const pts = [];
    for (let i = 0; i <= 240; i++) {
      const p = mix(a, b, i / 240), phi = turnPhi(p);
      if (phi >= lo - 1e-7 && phi <= hi + 1e-7) pts.push([xR(phi), yR(turnRate(p))]);
    }
    return pts;
  }

  // the walk at phi = 0.56: w = 0 to 1 gives the strain rate, the pressure and the branch
  const WP = pPlus(PHI_A), WM = pMinus(PHI_A), GP = turnRate(WP), GM = turnRate(WM), G_TOP = 2.6e-3, G_END = 3e-4;
  const low = gd => bisect(p => rate(p, PHI_A) - gd, 0, WP), high = gd => bisect(p => rate(p, PHI_A) - gd, WM, 60);
  const WALK = [                                                       // [end of the part, gd from, gd to, p of (gd, t), colour, text]
    [0.30, 0, GP, gd => low(gd), 'var(--ink)', 'increase ' + GD],
    [0.42, GP, GP, (gd, t) => mix(WP, high(GP), ease(t)), 'var(--up)', 'the stress jumps up: DST'],
    [0.54, GP, G_TOP, gd => high(gd), 'var(--fric)', 'friction, and it still flows'],
    [0.76, G_TOP, GM, gd => high(gd), 'var(--fric)', 'decrease ' + GD + ': no jump at the blue line'],
    [0.88, GM, GM, (gd, t) => mix(WM, low(GM), ease(t)), 'var(--down)', 'the stress jumps down'],
    [1.00, GM, G_END, gd => low(gd), 'var(--ink)', 'decrease ' + GD],
  ];
  function walkAt(w) {
    let a = 0;
    for (const [b, g0, g1, pOf, colour, label] of WALK) {
      if (w <= b + 1e-9) { const t = clamp((w - a) / (b - a)), gd = mix(g0, g1, t); return { gd, p: gd > 0 ? pOf(gd, t) : 0, colour, label }; }
      a = b;
    }
  }

  // ------------------------------------------------------------------ 5. the scene
  function draw(T) {
    const s = stateAt(T), x0 = mix(L.xMid, L.xLeft, part(s.right, 0, 0.45)), y1 = L.y + L.h;
    const aR = part(s.right, 0.35, 0.65), move = part(s.move, 0.55, 1);
    const jammed = s.phi > PHIM + 1e-4 && s.lin > 0.99, pj = pJam(s.phi);
    let out = `<defs><clipPath id="cl"><rect x="${num(x0)}" y="${L.y}" width="${L.w}" height="${L.h}"/></clipPath>
      <clipPath id="cr"><rect x="${R.x}" y="${R.y}" width="${R.w}" height="${R.h}"/></clipPath></defs>`;

    // first panel: curves
    let fam = '';
    if (s.fam > 0.003) for (const v of FAMILY) fam += path(curve(v, s, x0), `stroke="var(--muted)" stroke-width="1.3" ${v >= PHIM ? 'stroke-dasharray="2 4"' : ''}`);
    const left = `<rect x="${num(x0)}" y="${L.y}" width="${L.w}" height="${L.h}" class="frame"/>` + axesLeft(s, x0) +
      `<g clip-path="url(#cl)">${group(s.fam, fam)}${path(curve(s.phi, s, x0), 'stroke="var(--curve)" stroke-width="3"')}</g>`;
    out += group(1 - s.img1, left);
    if (s.img1 < 1) {
      const v = s.phi.toFixed(3).replace(/0$/, '');
      out += group(1 - s.img1, text(x0 + L.w / 2, L.y - 12, `one flow curve: <tspan class="i">φ</tspan> = ${s.fam > 0.5 ? '0.56 (grey: the curves of the paper)' : v}`, 'text-anchor="middle" style="fill:var(--curve)"'));
    }
    if (jammed) {
      const a = xyL(0, pj, s, x0), b = xyL(0, LIN.p, s, x0), o = part(s.phi, PHIM, PHIM + 0.006);
      if (pj < LIN.p) out += group(o, line(a[0], a[1], b[0], b[1], 'stroke="var(--jam)" stroke-width="6"') + dot(a, 7, 'var(--jam)') +
        text(Math.min(a[0] + 8, b[0] - 150), a[1] - 16, 'jammed: no flow', 'style="fill:var(--jam)"'));
    }

    // second panel
    if (aR > 0) {
      let r = axesRight();
      const up = boundary(1e-4, P_TIP, s.lo, s.hi), dn = boundary(P_TIP, 14, s.lo, Math.min(s.hi, PHIM));
      if (s.zone > 0) {
        const U = boundary(1e-4, P_TIP, 0, 1), D = boundary(P_TIP, 14, 0, 1), g58 = turnRate(0.5), xm = xR(PHIM);
        const c = [[xm, R.y], [R.x + R.w, R.y], [R.x + R.w, y1], ...U.filter(q => q[0] >= xm), [xm, yR(g58)]];
        r += group(0.16 * s.zone, `<path d="${poly(c)}Z" fill="var(--jam)"/>`) +
          group(0.30 * s.zone, `<path d="${poly([...U.filter(q => q[0] <= xm), ...D])}L${num(xm)},${num(yR(g58))}Z" fill="var(--curve)"/>`) +
          group(s.zone, line(xm, R.y, xm, yR(g58), 'stroke="var(--ink)" stroke-width="2"') +
            text(xR(0.5585), R.y + 30, '<tspan font-weight="700">A</tspan>: friction,', '') + text(xR(0.5585), R.y + 49, 'flow') +
            text(xR(0.5338), yR(0.62e-3), '<tspan font-weight="700">B</tspan>: almost no') + text(xR(0.5338), yR(0.62e-3) + 19, 'friction, flow') +
            text(xR(0.598), yR(1.9e-3), '<tspan font-weight="700">C</tspan>: jammed,') + text(xR(0.598), yR(1.9e-3) + 19, 'no uniform flow') +
            text(xR(0.5835), yR(0.82e-3), 'between the lines:', 'class="small"') + text(xR(0.5835), yR(0.82e-3) + 16, 'hysteresis', 'class="small"'));
      }
      r += `<g clip-path="url(#cr)">${path(poly(up), 'stroke="var(--up)" stroke-width="3"')}${path(poly(dn), 'stroke="var(--down)" stroke-width="3"')}</g>`;
      out += group(aR, r);
    }

    // turning points and their way to the second panel (hidden during the walk)
    if (s.dots > 0) {
      const a = s.dots * (1 - 0.75 * part(s.walk, 0, 0.04));
      for (const [p, colour, name, dy] of [[pPlus(s.phi), 'var(--up)', '+', -14], [pMinus(s.phi), 'var(--down)', '−', 24]]) {
        if (!(p < 200)) continue;
        const gd = turnRate(p), q = xyL(gd, p, s, x0), inside = p <= LIN.p, qx = Math.min(q[0], x0 + L.w);
        if (aR > 0) {
          const xe = mix(qx, xR(s.phi), move);
          out += group(a * aR, line(qx, q[1], xe, q[1], `stroke="${colour}" stroke-width="1.5" stroke-dasharray="6 5"`) + dot([xe, q[1]], 7, colour));
        }
        if (inside) {
          const right = 1 - part(s.flip, 0.3, 0.7);                    // the name is beside the point, then above or below it
          out += group(a, dot(q, 7, colour) + text(q[0] + mix(0, name === '+' ? 16 : -34, right), q[1] + mix(dy, 5, right), sub(GD, name), `text-anchor="${right > 0.5 ? 'start' : 'middle'}" style="fill:${colour}"`));
        }
      }
    }

    // walk at phi = 0.56
    if (s.walk > 0 && s.img2 < 1) {
      const w = walkAt(s.walk), a = part(s.walk, 0, 0.03) * (1 - s.img2), q = xyL(w.gd, w.p, s, x0), r = [xR(PHI_A), yR(w.gd)];
      out += group(a, line(q[0], q[1], r[0], r[1], `stroke="${w.colour}" stroke-width="1.5" stroke-dasharray="2 4"`) + dot(q, 10, w.colour) + dot(r, 10, w.colour) +
        text(x0 + 14, L.y + 26, w.label, `style="fill:${w.colour};font-weight:700"`));
    }

    // the original figures, with their frames on the frames of the panels
    const image = (src, P, x, y, w, h, o) => { const kx = w / P.w, ky = h / P.h;
      return `<image href="${src}" x="${num(x - P.l * kx)}" y="${num(y - P.t * ky)}" width="${num(P.W * kx)}" height="${num(P.H * ky)}" preserveAspectRatio="none" opacity="${o.toFixed(3)}"/>`; };
    if (s.img1 > 0.003) out += image(FIG1, PIX1, x0, L.y, L.w, L.h, s.img1);
    if (s.img2 > 0.003) out += image(FIG2, PIX2, R.x, R.y, R.w, R.h, s.img2);
    svg.innerHTML = out;
  }

  // ------------------------------------------------------------------ 6. controls
  const $ = id => document.getElementById(id);
  const PAUSE = 3.2;                                                   // "Play all": seconds to read after each step
  const still = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  let T = 0, goal = 0, all = false, rest = 0, last = 0, shown = -1;

  function show() {
    const i = clamp(Math.ceil(T - 1e-6), 0, LAST);
    if (i !== shown) { shown = i; $('title').innerHTML = STEPS[i].title; $('text').innerHTML = STEPS[i].text; $('count').textContent = `${i + 1} / ${STEPS.length}`; }
    $('time').value = T;
    $('prev').disabled = T <= 0;
    $('next').disabled = T >= LAST;
    $('play').textContent = all ? 'Pause' : 'Play all';
    draw(T);
  }
  function tick(now) {
    const dt = Math.min(0.05, (now - last) / 1000);
    last = now;
    if (T < goal) {
      T = still ? goal : Math.min(goal, T + dt / STEPS[Math.min(LAST, Math.floor(T + 1e-9) + 1)].sec);
      if (T === goal) rest = PAUSE;
      show();
    } else if (all) {
      rest -= dt;
      if (T >= LAST) { all = false; show(); } else if (rest <= 0) goal = Math.floor(T + 1e-9) + 1;
    }
    if (T < goal || all) requestAnimationFrame(tick); else last = 0;
  }
  const run = () => { if (!last) { last = performance.now(); requestAnimationFrame(tick); } };
  function go(t) { T = goal = clamp(t, 0, LAST); show(); }              // no animation
  function next() { all = false; if (T < goal) go(goal); else if (T < LAST) { goal = Math.floor(T + 1e-9) + 1; run(); } show(); }
  function prev() { all = false; go(Math.ceil(T - 1e-6) - 1); }
  function repeat() { all = false; const i = Math.ceil(T - 1e-6); if (i > 0) { T = i - 1 + 1e-6; goal = i; run(); } }
  function playAll() {
    all = !all;
    if (all) { if (T >= LAST) go(0); rest = T > 0 ? 0 : PAUSE; if (T >= goal && T > 0) goal = Math.floor(T + 1e-9) + 1; run(); } else goal = T;
    show();
  }
  $('time').max = LAST;
  $('time').addEventListener('input', e => { all = false; go(+e.target.value); });
  $('next').addEventListener('click', next);
  $('prev').addEventListener('click', prev);
  $('play').addEventListener('click', playAll);
  document.addEventListener('keydown', e => {
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    if (e.target.tagName === 'BUTTON' && (e.key === ' ' || e.key === 'Enter')) return;   // the button does its own work
    const act = { ArrowRight: next, ' ': next, PageDown: next, ArrowLeft: prev, PageUp: prev, p: playAll, P: playAll, r: repeat, R: repeat }[e.key];
    if (act) { e.preventDefault(); act(); }
  });
  // #t=4.5 in the address opens the page at this position
  const m = /t=([\d.]+)/.exec(location.hash);
  go(m ? +m[1] : 0);
})();
