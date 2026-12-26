/* Outsmart the octopus, playable inside its project pop-up. Same code as github.com/azizjenzri/outsmart-the-octopus, without the camera. */
window.OCTOPUS = (() => {
const calm = { get matches() { return matchMedia('(prefers-reduced-motion: reduce)').matches || document.body.classList.contains('still'); } };
const { MOVES, beats, outcome, predictNext, reason } = (() => {
// The two smart parts of the game. No libraries, no camera code, so it can be tested on its own.
const MOVES = ['rock', 'paper', 'scissors'];
const NONE = 3;                                  // the hand is not showing a move
const beats = m => (m + 1) % 3;                  // the move that beats m
const outcome = (you, ai) => ['draw', 'you', 'ai'][(you - ai + 3) % 3];

// ---- 1. Hand reader: the network trained in train_gestures_v2.ipynb, saved in model.json ----

// 21 hand points -> 42 numbers that ignore where the hand is, its size and its rotation.
// These are the same steps as to_features() in the notebook. Change both or neither.
function features(points, aspect = 1) {
  const p = points.map(q => [(q.x - points[0].x) * aspect, q.y - points[0].y]);        // wrist at (0, 0)
  const turn = -Math.PI / 2 - Math.atan2(p[9][1], p[9][0]);                            // hand points up
  const size = Math.max(...[5, 9, 13, 17].map(i => Math.hypot(...p[i]))) + 1e-6;       // same size for every hand
  const c = Math.cos(turn) / size, s = Math.sin(turn) / size;
  return p.flatMap(([x, y]) => [x * c - y * s, x * s + y * c]);
}

// 42 numbers -> [rock, paper, scissors, none], four probabilities that add up to 1.
function classify(model, x) {
  let v = x.map((n, i) => (n - model.mean[i]) / model.scale[i]);
  model.weights.forEach((w, layer) => {
    v = model.bias[layer].map((b, j) => v.reduce((sum, n, i) => sum + n * w[i][j], b));
    if (layer < model.weights.length - 1) v = v.map(n => Math.max(n, 0));
  });
  const top = Math.max(...v), e = v.map(n => Math.exp(n - top)), all = e.reduce((a, b) => a + b);
  return [...MOVES, 'none'].map(name => e[model.moves.indexOf(name)] / all);
}

const bestOf = probs => probs.indexOf(Math.max(...probs));

// ---- 2. Habit predictor ----

// Looks at what you played after similar recent moves. Longer matches and newer rounds count for more.
function predictNext(history) {
  const n = history.length, score = [0, 0, 0];
  for (let len = 0; len <= 3; len++) {
    for (let i = len; i < n; i++) {
      let same = true;
      for (let j = 1; j <= len && same; j++) same = history[i - j] === history[n - j];
      if (same) score[history[i]] += 4 ** len * .95 ** (n - i);
    }
  }
  const top = Math.max(...score), options = [0, 1, 2].filter(m => score[m] === top);
  return options[Math.floor(Math.random() * options.length)];
}

// One true sentence about your habits that fits the guess, or '' when there is no clear habit yet.
function reason(history, guess) {
  const last = history.at(-1), after = history.filter((_, i) => i > 0 && history[i - 1] === last);
  const hits = list => list.filter(m => m === guess).length, clear = list => hits(list) >= 2 && hits(list) * 2 > list.length;
  if (clear(after)) return `After ${MOVES[last]}, you played ${MOVES[guess]} ${hits(after)} of ${after.length} times.`;
  if (clear(history)) return `You played ${MOVES[guess]} in ${hits(history)} of ${history.length} rounds.`;
  return '';
}

return { MOVES, beats, outcome, predictNext, reason }; })();
const { POSE, INK, place, drawHand, handSVG } = (() => {
// Every hand in the game is drawn from 21 hand points: yours live from the camera, the octopus's from these averages.
// Average rock, paper and scissors hands, computed from 539 real hands (HaGRIDv2). The wrist is (0, 0) and the palm is about 1 long.
const POSE = [
  [[0,0],[-0.35,-0.29],[-0.54,-0.7],[-0.41,-1],[-0.14,-1.05],[-0.28,-0.96],[-0.23,-1.19],[-0.27,-0.93],[-0.28,-0.81],[0,-0.86],[0.05,-1.07],[-0.05,-0.76],[-0.07,-0.68],[0.25,-0.73],[0.3,-0.91],[0.16,-0.62],[0.13,-0.54],[0.51,-0.58],[0.51,-0.73],[0.38,-0.55],[0.34,-0.47]],
  [[0,0],[-0.42,-0.18],[-0.73,-0.47],[-0.98,-0.7],[-1.23,-0.84],[-0.31,-0.94],[-0.42,-1.32],[-0.47,-1.56],[-0.5,-1.76],[0,-0.95],[0.01,-1.37],[0.02,-1.63],[0.04,-1.85],[0.28,-0.87],[0.38,-1.24],[0.43,-1.48],[0.47,-1.68],[0.52,-0.71],[0.74,-0.94],[0.87,-1.1],[0.97,-1.25]],
  [[0,0],[-0.28,-0.21],[-0.33,-0.51],[-0.06,-0.72],[0.22,-0.85],[-0.31,-0.94],[-0.43,-1.33],[-0.5,-1.57],[-0.53,-1.77],[0,-0.94],[0.11,-1.36],[0.2,-1.63],[0.28,-1.85],[0.25,-0.82],[0.36,-1.01],[0.23,-0.79],[0.14,-0.63],[0.45,-0.64],[0.49,-0.78],[0.36,-0.63],[0.26,-0.51]],
];
const INK = '#0f1e2e';
const FINGERS = [[17, 18, 19, 20], [13, 14, 15, 16], [9, 10, 11, 12], [5, 6, 7, 8], [1, 2, 3, 4]];

// 21 points -> strokes from back to front. Each finger gets an ink line, then its colour, which starts inside the palm.
function strokes(p) {
  const size = Math.max(...[5, 9, 13, 17].map(i => Math.hypot(p[i][0] - p[0][0], p[i][1] - p[0][1]))), w = size * .27, ink = w + size * .13;
  const line = list => 'M' + list.map(q => q[0].toFixed(3) + ' ' + q[1].toFixed(3)).join('L');
  const side = [(p[9][1] - p[0][1]) * .17, (p[0][0] - p[9][0]) * .17], wrist = [-1, 1].map(s => [p[0][0] + side[0] * s, p[0][1] + side[1] * s]);
  const near = q => Math.hypot(q[0] - p[1][0], q[1] - p[1][1]); wrist.sort((a, b) => near(b) - near(a));        // the thumb side comes last
  const palm = line([...wrist, ...[1, 5, 9, 13, 17].map(i => p[i])]) + 'Z', out = [[palm, ink, true, true], [palm, w, false, true]];
  for (const f of FINGERS) {
    const root = [0, 1].map(k => p[f[0]][k] * .6 + (p[0][k] + p[9][k]) / 2 * .4), joints = f.map(i => p[i]);
    out.push([line(joints), ink, true], [line([root, ...joints]), w, false]);
  }
  return out;
}

const place = (pose, x, y, scale, turn = 0, flip = 1) => pose.map(([a, b]) => {
  const c = Math.cos(turn), s = Math.sin(turn); a *= flip;
  return [x + (a * c - b * s) * scale, y + (a * s + b * c) * scale];
});

function drawHand(ctx, points, color) {
  ctx.save(); ctx.lineCap = ctx.lineJoin = 'round';
  for (const [d, width, ink, fill] of strokes(points)) {
    const path = new Path2D(d); ctx.lineWidth = width; ctx.strokeStyle = ctx.fillStyle = ink ? INK : color;
    if (fill) ctx.fill(path);
    ctx.stroke(path);
  }
  ctx.restore();
}

function handSVG(points, color) {
  const x = points.map(q => q[0]), y = points.map(q => q[1]), pad = .24, x0 = Math.min(...x) - pad, y0 = Math.min(...y) - pad;
  return `<svg viewBox="${[x0, y0, Math.max(...x) + pad - x0, Math.max(...y) + pad - y0].map(v => v.toFixed(3)).join(' ')}" aria-hidden="true" stroke-linecap="round" stroke-linejoin="round">` +
    strokes(points).map(([d, w, ink, fill]) => `<path d="${d}" stroke-width="${w.toFixed(3)}" stroke="${ink ? INK : color}" fill="${fill ? (ink ? INK : color) : 'none'}"/>`).join('') + '</svg>';
}

return { POSE, INK, place, drawHand, handSVG }; })();
const createOctopus = (() => {
// The octopus, drawn frame by frame. A mood is a set of numbers, and every frame moves a little towards them, so faces melt into each other.

//            skin       eyes open  brow   mouth curve, open  arm curl, wave, speed
const MOOD = {
  idle:     { skin: '#f0563a', open: .82, brow: 0,    curve: .5,  gape: 0,   curl: 1,    wave: .5,  speed: 1.1 },
  think:    { skin: '#7383ea', open: 0,   brow: 0,    curve: .05, gape: 0,   curl: 1.35, wave: .2,  speed: .8 },
  show:     { skin: '#f0563a', open: 1,   brow: 0,    curve: 0,   gape: .45, curl: .8,   wave: .6,  speed: 2 },
  happy:    { skin: '#a3193f', open: .55, brow: -.12, curve: 1,   gape: 1,   curl: 1.2,  wave: 1.1, speed: 4.5 },
  annoyed:  { skin: '#e23427', open: .6,  brow: .42,  curve: -.9, gape: 0,   curl: .45,  wave: .8,  speed: 7 },
  draw:     { skin: '#8e79c4', open: .5,  brow: .06,  curve: -.1, gape: 0,   curl: 1,    wave: .35, speed: 1 },
  beaten:   { skin: '#8fa3b5', open: .4,  brow: -.34, curve: -1,  gape: 0,   curl: .25,  wave: .2,  speed: .7 },
  confused: { skin: '#5f7f9c', open: .95, brow: -.2,  curve: -.3, gape: .2,  curl: .9,   wave: .4,  speed: 1.2 },
};
const YOURS = '#ffc531', HIT = .18, HA = .2;                               // seconds until the hands meet, and seconds per laugh
const rgb = hex => [1, 3, 5].map(i => parseInt(hex.slice(i, i + 2), 16)), css = c => `rgb(${c.map(Math.round).join()})`;
const mix = (a, b, t) => a.map((v, i) => v + (b[i] - v) * t), WHITE = [255, 255, 255], DARK = rgb('#1a1238');

// x of the base, angle, length and curl of each arm lying on the ground. They are drawn in this order.
const ARMS = [[-34, 118, 190, 150], [40, 66, 200, -160], [-62, 158, 330, 215], [66, 24, 330, -215], [-46, 140, 285, 190], [54, 42, 270, -195], [8, 96, 170, 130]];
const HEAD = new Path2D('M-80 66C-116 22-124-62-92-114C-62-162-8-174 36-160C98-140 124-78 110-12C104 24 94 48 80 66C42 90-42 90-80 66Z');

function createOctopus(canvas, tank) {
  const ctx = canvas.getContext('2d'), still = calm;
  const now = { ...MOOD.idle, skin: rgb(MOOD.idle.skin) }, eyes = { x: 0, y: 0, tx: 0, ty: 0 };
  let mood = 'idle', since = 0, last = 0, clock = 0, u = 1, box = null, ox = 0, oy = 0, held = null, hold = 0, beat = -9, yours = null, low = false, pop = 0, ink = [], rain = [], bubbles = [];
  let sad = 0, flag = false, flagUp = 0, crowned = -1;                       // the end of a game: it is sad and waves a flag, or it gets the crown
  let met = -9, winner = null;                                               // when the two hands started to rush at each other, and who wins
  const born = performance.now() / 1000, rand = (a, b) => a + Math.random() * (b - a);

  function measure() {
    const c = canvas.getBoundingClientRect(), t = tank.getBoundingClientRect(), k = Math.min(devicePixelRatio || 1, 2);
    canvas.width = c.width * k; canvas.height = c.height * k; ctx.setTransform(k, 0, 0, k, 0, 0);
    box = { x: t.left - c.left, y: t.top - c.top, w: t.width, h: t.height, W: c.width, H: c.height };
    u = Math.min(box.w / 490, box.h / 500); ox = box.x + box.w * .6; oy = box.y + box.h - 142 * u;
  }
  const sizes = new ResizeObserver(measure); sizes.observe(tank); sizes.observe(canvas); measure();

  // A soft limb along a line of points, thinner towards the end, with suckers on one side.
  function limb(line, w0, w1, skin, side) {
    const n = line.length - 1, left = [], right = [], dots = [];
    line.forEach(([x, y], i) => {
      const a = line[Math.max(0, i - 1)], b = line[Math.min(n, i + 1)], d = Math.hypot(b[0] - a[0], b[1] - a[1]) || 1;
      const w = (w1 + (w0 - w1) * (1 - i / n) ** .9) / 2, nx = -(b[1] - a[1]) / d, ny = (b[0] - a[0]) / d;
      left.push([x + nx * w, y + ny * w]); right.unshift([x - nx * w, y - ny * w]);
      if (i > 3 && i % 2 && i < n) dots.push([x + nx * w * .45 * side, y + ny * w * .45 * side, w * .36]);
    });
    const p = new Path2D(); [...left, ...right].forEach(([x, y], i) => i ? p.lineTo(x, y) : p.moveTo(x, y)); p.closePath();
    const tip = new Path2D(); tip.arc(...line[n], w1 / 2, 0, 7);
    ctx.lineJoin = 'round'; ctx.strokeStyle = INK; ctx.lineWidth = 11 * u; ctx.stroke(p); ctx.stroke(tip);
    ctx.fillStyle = css(skin); ctx.fill(p); ctx.fill(tip);
    ctx.fillStyle = css(mix(skin, WHITE, .55)); for (const [x, y, r] of dots) { ctx.beginPath(); ctx.arc(x, y, r, 0, 7); ctx.fill(); }
  }

  // Bubbles always rise slowly in the tank, and more come out when it is excited.
  function fizz(t, dt) {
    if (still.matches) return;
    if (bubbles.length < 7 && Math.random() < dt * 1.6) bubbles.push({ x: rand(.06, .96) * box.w, y: box.h + 20 * u, r: rand(4, 12), v: rand(45, 95), s: rand(0, 6) });
    ctx.lineWidth = 3.5 * u; ctx.lineCap = 'round'; ctx.strokeStyle = 'rgba(255,255,255,.8)';
    bubbles = bubbles.filter(b => (b.y -= b.v * u * dt) > -20 * u);
    for (const b of bubbles) {
      const x = box.x + Math.max(16 * u, b.x + Math.sin(t * 2 + b.s) * 7 * u); ctx.beginPath(); ctx.arc(x, b.y, b.r * u, 0, 7); ctx.stroke();
      if (b.r > 7) { ctx.beginPath(); ctx.arc(x, b.y, b.r * .5 * u, 3.5, 4.6); ctx.stroke(); }
    }
  }
  // When you win, your winning hand rains on it.
  function shower(t) {
    rain = rain.filter(d => t - d.t < 2.6);
    for (const d of rain) { const a = t - d.t; if (a > 0) drawHand(ctx, place(yours || POSE[0], box.x + d.x * box.w, -60 * u + a * d.v * u + a * a * 90 * u, d.r * u, d.turn + a * d.spin), d.color); }
  }
  // A star where the two hands hit each other.
  function star(x, y, a) {
    if (a < 0 || a > .34) return;
    const r = 118 * u * Math.min(1, a / .07) * (1 - Math.max(0, (a - .2) / .14)); ctx.beginPath();
    for (let k = 0; k < 22; k++) { const q = k / 22 * 6.2832 + a, l = r * (k % 2 ? .56 : 1 + .16 * Math.sin(k * 5)); ctx.lineTo(x + Math.cos(q) * l, y + Math.sin(q) * l); }
    ctx.closePath(); ctx.lineJoin = 'round'; ctx.strokeStyle = INK; ctx.lineWidth = 12 * u; ctx.stroke(); ctx.fillStyle = '#fff'; ctx.fill();
  }

  function whiteFlag([x, y], k, t) {
    const h = 165 * u * k, w = 120 * u * k, top = y - h, wave = f => Math.sin(t * 5 - f * 4) * 9 * u * f * !still.matches, f = [0, .25, .5, .75, 1];
    ctx.lineCap = ctx.lineJoin = 'round'; ctx.strokeStyle = INK; ctx.lineWidth = 15 * u * k; ctx.beginPath(); ctx.moveTo(x, y + 22 * u); ctx.lineTo(x, top); ctx.stroke();
    ctx.beginPath(); for (const q of f) ctx.lineTo(x + w * q, top + wave(q)); for (const q of [...f].reverse()) ctx.lineTo(x + w * q, top + 78 * u * k + wave(q)); ctx.closePath();
    ctx.lineWidth = 11 * u; ctx.stroke(); ctx.fillStyle = '#fff'; ctx.fill();
  }
  function crown(t) {
    const p = still.matches ? 1 : Math.min(1, (t - crowned) / .7), drop = -(1 - p) * 420 - Math.abs(Math.sin(p * Math.PI * 2.5)) * (1 - p) * 60;
    ctx.save(); ctx.translate(30, -157 + drop); ctx.rotate(.16); ctx.beginPath();
    for (const [x, y] of [[-46, 6], [-58, -52], [-26, -28], [0, -70], [26, -28], [58, -52], [46, 6]]) ctx.lineTo(x, y); ctx.closePath();
    ctx.lineJoin = 'round'; ctx.strokeStyle = INK; ctx.lineWidth = 14; ctx.stroke(); ctx.fillStyle = YOURS; ctx.fill();
    ctx.fillStyle = INK; for (const x of [-22, 0, 22]) { ctx.beginPath(); ctx.arc(x, -10, 5, 0, 7); ctx.fill(); }
    ctx.restore();
  }

  function face(skin) {
    const blink = still.matches ? 1 : Math.min(1, Math.abs((clock % 4.2) - 4.1) * 12), open = now.open * (mood === 'think' ? 1 : blink);
    for (const s of [-1, 1]) {
      ctx.save(); ctx.translate(4 + s * 47, -14);
      if (open < .14) {                                                                            // closed: a line with two lashes
        ctx.strokeStyle = INK; ctx.lineWidth = 8; ctx.lineCap = 'round'; ctx.beginPath(); ctx.moveTo(-30, 0); ctx.quadraticCurveTo(0, 24, 30, 0);
        ctx.moveTo(s * 30, 0); ctx.lineTo(s * 40, -5); ctx.moveTo(s * 22, 8); ctx.lineTo(s * 33, 14); ctx.stroke(); ctx.restore(); continue;
      }
      const eye = new Path2D(); eye.ellipse(0, 0, 34, 37, 0, 0, 7);
      ctx.fillStyle = '#fff'; ctx.fill(eye); ctx.save(); ctx.clip(eye);
      ctx.fillStyle = INK; ctx.beginPath(); ctx.roundRect(-18 + eyes.x * 13, -9 + eyes.y * 15, 36, 20, 10); ctx.fill();         // octopuses have flat, wide pupils
      ctx.fillStyle = '#fff'; ctx.beginPath(); ctx.arc(-7 + eyes.x * 13, -4 + eyes.y * 15, 4.5, 0, 7); ctx.fill();
      ctx.rotate(s * -now.brow); ctx.fillStyle = css(mix(skin, DARK, .16)); ctx.strokeStyle = INK; ctx.lineWidth = 7;
      const y = 33 - open * 72; ctx.beginPath(); ctx.moveTo(-60, -80); ctx.lineTo(60, -80); ctx.lineTo(60, y); ctx.quadraticCurveTo(0, y + 12 * (1 - open), -60, y); ctx.closePath(); ctx.fill(); ctx.stroke();
      ctx.restore(); ctx.strokeStyle = INK; ctx.lineWidth = 7; ctx.stroke(eye); ctx.restore();
    }
    const ha = performance.now() / 1000 - since, c = now.curve * 15, o = now.gape * 26 * (mood === 'happy' && ha < HA * 5 && !still.matches ? .25 + .85 * Math.abs(Math.sin(ha / HA * Math.PI)) : 1), y = 41 - c * .4;
    ctx.strokeStyle = ctx.fillStyle = INK; ctx.lineWidth = 7; ctx.lineCap = 'round';
    ctx.beginPath(); ctx.moveTo(-22, y); ctx.quadraticCurveTo(4, y + c * 1.4 - (o ? o * .3 : 0), 30, y); if (o > 1) ctx.quadraticCurveTo(4, y + c * 1.4 + o * 1.7, -22, y);
    if (o > 1) ctx.fill(); ctx.stroke();
    if (sad > .6 && !still.matches) {                                                              // one tear
      const f = performance.now() / 1900 % 1, y = 26 + f * f * 62, r = 9 * Math.min(1, f * 5); ctx.beginPath(); ctx.moveTo(-58, y - r * 1.9); ctx.quadraticCurveTo(-58 + r * 1.5, y, -58, y + r); ctx.quadraticCurveTo(-58 - r * 1.5, y, -58, y - r * 1.9);
      ctx.lineWidth = 8; ctx.stroke(); ctx.fillStyle = '#7fd0f5'; ctx.fill();
    }
  }

  function splash(t) {
    ink = ink.filter(b => t - b.t < 2.1);
    for (const b of ink) {
      const a = t - b.t; if (a < 0) continue;
      const fly = Math.min(1, a / .2), end = Math.max(0, (a - 1) / 1.1), x = b.x0 + (b.x - b.x0) * fly, y = b.y0 + (b.y - b.y0) * fly - Math.sin(fly * 3.14) * 60 * u + end * end * 130 * u;
      const r = b.r * (fly < 1 ? .3 : (1 + .18 * Math.exp(-(a - .2) * 9)) * (1 - end * end));
      ctx.fillStyle = INK; ctx.beginPath();
      for (let k = 0; k <= 60; k++) { const q = k / 60 * 6.2832, l = r * (1 + (fly < 1 ? 0 : .2 * Math.sin(q * 5 + b.s) + .13 * Math.sin(q * 8 + b.s * 3))); ctx.lineTo(x + Math.cos(q) * l, y + Math.sin(q) * l * (1 + end * .5)); }
      ctx.fill();
      if (fly === 1) for (let k = 0; k < 6; k++) { const q = b.s + k * 1.05, l = b.r * (1.5 + .35 * Math.sin(k * 7 + b.s)); ctx.beginPath(); ctx.arc(x + Math.cos(q) * l, y + Math.sin(q) * l, r * (.09 + .05 * (k % 3)), 0, 7); ctx.fill(); }
    }
  }

  function frame() {
    if (!canvas.isConnected) return sizes.disconnect();                     // the pop-up was closed
    const t = performance.now() / 1000, dt = Math.min(.1, t - last), go = still.matches ? 1 : 1 - Math.exp(-dt * 9), to = MOOD[mood]; last = t;
    for (const k in to) now[k] = k === 'skin' ? mix(now.skin, rgb(to.skin), go) : now[k] + (to[k] - now[k]) * go;
    if (!still.matches) clock += dt * now.speed;
    eyes.x += (eyes.tx - eyes.x) * go; eyes.y += (eyes.ty - eyes.y) * go;
    sad += ((mood === 'beaten' ? 1 : 0) - sad) * go * .5; flagUp += ((flag ? 1 : 0) - flagUp) * go * .6;
    hold += ((held === null ? 0 : 1) - hold) * go; pop += ((yours ? 1 : 0) - pop) * go;
    const skin = now.skin, age = t - since, laugh = !still.matches && mood === 'happy' && age < HA * 5 ? Math.abs(Math.sin(age / HA * Math.PI)) : 0, hop = still.matches ? 0 : laugh ? -laugh * 20 * u : Math.sin(clock * 1.3) * 3 * u;
    const shake = !still.matches && mood === 'annoyed' && age < .7 ? Math.sin(age * 70) * 7 * u : 0, p = still.matches ? 0 : Math.min(1, (t - born) / .9) - 1, rise = -(2.7 * p ** 3 + 1.7 * p ** 2) * 430 * u;      // it comes up from below at the start
    const x = ox + shake, y = oy + hop + rise + sad * 34 * u, thump = still.matches ? 0 : Math.sin(Math.min(1, (t - beat) / .4) * Math.PI) * .06 - laugh * .04;
    ctx.clearRect(0, 0, box.W, box.H); fizz(t, dt); shower(t); splash(t);

    ARMS.forEach(([bx, angle, len, curl], i) => {
      const line = [[x + bx * u, y + 48 * u]], N = 26; let px = line[0][0], py = line[0][1];
      for (let k = 1; k <= N; k++) {
        const f = k / N, a = (angle + curl * now.curl * f ** 1.7 + now.wave * 26 * f * Math.sin(clock * 1.5 - k * .28 + i * 1.9)) * Math.PI / 180;
        px += Math.cos(a) * len / N * u; py += Math.sin(a) * len / N * u; line.push([px, py]);
      }
      limb(line, 58 * u, 9 * u, i < 2 ? mix(skin, DARK, .28) : skin, curl > 0 ? 1 : -1);
    });

    // The arm that plays. It pumps with every count, like you do.
    const pump = still.matches ? 0 : Math.sin(Math.min(1, (t - beat) / .5) * Math.PI) * 46 * u;
    const stacked = box.x < 5, both = yours && !(low && box.x < 560);        // stacked: on a phone your side is below the tank
    let hx = box.x + 108 * u + Math.sin(clock) * 5 * u, hy = box.y + box.h * .56 - pump + Math.cos(clock * 1.2) * 5 * u + rise;
    let yx = stacked ? box.W * .5 : box.x - 118 * u, yy = stacked ? box.H - 30 * u : box.h * (low ? .77 : .56) + 6 * u;
    // The hands rush together, hit, and the loser is knocked away.
    const c = t - met, after = Math.max(0, c - HIT), rush = still.matches || !both ? 0 : c < HIT ? (c / HIT) ** 2 : Math.exp(-after * 7) * Math.cos(after * 9), lost = still.matches ? 1 : 1 - Math.exp(-after * 8);
    const mx = (hx + yx) / 2, my = (hy + yy) / 2, near = stacked ? .3 : .5; hx += (mx - hx) * near * rush; hy += (my - hy) * near * rush; yx += (mx - yx) * near * rush; yy += (my - yy) * near * rush;
    const you = winner === 'you' ? 1 : winner === 'ai' ? -1 : 0, size = s => 1 + (s > 0 ? .16 : s < 0 ? -.2 : 0) * lost;
    if (you < 0) yy += (low ? -14 : stacked ? 0 : 30) * u * lost;
    if (both) star(mx, my - 78 * u, still.matches ? -1 : after || -1);
    const base = [x - 66 * u, y + 34 * u];
    const line = Array.from({ length: 25 }, (_, k) => { const f = k / 24, g = 1 - f, c1 = [base[0] - 120 * u, base[1] + 78 * u], c2 = [hx - 4 * u, hy + 150 * u];
      return [0, 1].map(d => g ** 3 * base[d] + 3 * g * g * f * c1[d] + 3 * g * f * f * c2[d] + f ** 3 * [hx, hy][d] + (d ? 0 : Math.sin(clock * 1.6 - k * .3) * 5 * u * f)); });
    limb(line, 58 * u, (12 + 14 * Math.max(hold, flagUp)) * u, skin, -1);
    if (flagUp > .02) whiteFlag(line[24], flagUp, t);
    if (hold > .02) drawHand(ctx, place(POSE[held ?? 0], ...line[24], 78 * u * hold * size(-you), -.04 - .2 * rush + (you > 0 ? .5 * lost : 0), -1), '#fff');
    if (both && pop > .02) drawHand(ctx, place(yours, yx, yy, (stacked ? 105 : 78) * u * pop * size(you), .04 + .2 * rush - (you < 0 ? .5 * lost : 0)), YOURS);

    ctx.save(); ctx.translate(x, y); ctx.scale(u * (1 + thump), u * (1 - thump * 1.2)); ctx.rotate(Math.sin(clock * .9) * .025);
    ctx.lineJoin = 'round'; ctx.strokeStyle = INK; ctx.lineWidth = 14; ctx.stroke(HEAD); ctx.fillStyle = css(skin); ctx.fill(HEAD);
    ctx.save(); ctx.clip(HEAD);
    const shade = new Path2D(); shade.rect(-300, -300, 600, 600); shade.addPath(HEAD, new DOMMatrix().translate(-20, -14)); ctx.fillStyle = css(mix(skin, DARK, .28)); ctx.fill(shade, 'evenodd');
    ctx.fillStyle = css(mix(skin, DARK, .2)); for (const [a, b, r] of [[34, -124, 13], [66, -98, 8], [22, -96, 6], [80, -66, 5]]) { ctx.beginPath(); ctx.arc(a, b, r, 0, 7); ctx.fill(); }
    ctx.fillStyle = css(mix(skin, WHITE, .5)); ctx.beginPath(); ctx.ellipse(-62, -108, 13, 30, .62, 0, 7); ctx.fill();
    ctx.restore(); face(skin); if (crowned >= 0) crown(t); ctx.restore();
    requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);

  return {
    mood(name) { mood = name; since = performance.now() / 1000; },
    crown(yes) { crowned = yes ? performance.now() / 1000 : -1; },           // the champion wears it until the next game ends
    flag(up) { flag = up; },
    hold(move) { held = move; },                                           // 0 rock, 1 paper, 2 scissors, null nothing
    clash(who) {                                                            // 'you', 'ai' or 'draw'. Returns the seconds until the hands meet
      winner = who; met = performance.now() / 1000; return HIT;
    },
    fizz(n) { for (let i = 0; i < n; i++) bubbles.push({ x: rand(.35, .85) * box.w, y: rand(.55, 1) * box.h, r: rand(4, 13), v: rand(150, 330), s: rand(0, 6) }); },
    shower() {
      if (still.matches) return;
      const t = performance.now() / 1000; rain = Array.from({ length: 13 }, (_, i) => ({ x: (i * .39 + .05) % 1, v: rand(120, 230), r: rand(17, 27), turn: rand(-1, 1), spin: rand(-2.5, 2.5), t: t + i * .07, color: i % 3 ? '#fff' : '#f0563a' }));
    },
    yours(points, lower) { if (!points) winner = null; yours = points; low = lower; if (points) pop = 0; },  // lower: leaves room for the text
    beat() { beat = performance.now() / 1000; },
    look(x, y) { eyes.tx = x; eyes.ty = y; },                              // from -1 to 1
    squirt(camera) {
      if (still.matches) return;
      const t = performance.now() / 1000, stacked = box.x < 5, w = stacked ? box.W : box.x, top = stacked ? box.h : 0, h = box.H - top;
      const spots = camera ? [[.26, .32, 92], [.6, .22, 66], [.42, .66, 78], [.78, .58, 48], [.12, .7, 52]] : box.x < 560 ? [] : [[.86, .2, 50], [.7, .47, 26]];
      ink = spots.map(([a, b, r], i) => ({ x: a * w, y: top + b * h, r: r * u, t: t + i * .05, s: i * 2.3, x0: ox - 90 * u, y0: oy + 40 * u }));
    },
  };
}

return createOctopus; })();
const sound = (() => {
// Every sound is made here from simple waves and noise. No audio files.
const LOUD = .45;
let ctx = null, out = null, hiss = null, hum = null, on = true;
try { on = localStorage.getItem('sound') !== 'off'; } catch {}

// Browsers only allow sound after a click or a key press, so the page calls this on the first one.
function wake() {
  if (!ctx) {
    ctx = new AudioContext(); out = ctx.createGain(); out.gain.value = on ? LOUD : 0;
    const soft = ctx.createWaveShaper(); soft.curve = Float32Array.from({ length: 1025 }, (_, i) => Math.tanh((i / 512 - 1) * 2.4) * .9);   // loud moments bend instead of crackling
    out.connect(soft).connect(ctx.destination);
    hiss = ctx.createBuffer(1, ctx.sampleRate, ctx.sampleRate); hiss.getChannelData(0).forEach((_, i, d) => { d[i] = Math.random() * 2 - 1; });
  }
  if (ctx.state === 'suspended') ctx.resume();
}

// Starts at t, lasts d, loudness v. Fast start, soft end.
function shape(node, t, d, v, attack) {
  const g = ctx.createGain(), s = ctx.currentTime + t;
  g.gain.setValueAtTime(0, s); g.gain.linearRampToValueAtTime(v, s + attack); g.gain.setTargetAtTime(0, s + attack, d / 4); g.gain.setTargetAtTime(0, s + d, d / 20);
  node.connect(g).connect(out); return s;
}
function tone(from, to, t, d, v, type = 'sine', attack = .006) {
  if (!ctx || !on) return;
  const o = ctx.createOscillator(), s = shape(o, t, d, v, attack);
  o.type = type; o.frequency.setValueAtTime(from, s); o.frequency.exponentialRampToValueAtTime(to, s + d * .8); o.start(s); o.stop(s + d * 1.3);
}
function noise(from, to, t, d, v, type = 'bandpass', q = 1, attack = .004) {
  if (!ctx || !on) return;
  const n = ctx.createBufferSource(), f = ctx.createBiquadFilter(), s = shape(f, t, d, v, attack);
  n.buffer = hiss; n.loop = true; f.type = type; f.Q.value = q; f.frequency.setValueAtTime(from, s); f.frequency.exponentialRampToValueAtTime(to, s + d); n.connect(f); n.start(s, Math.random() * .5); n.stop(s + d * 1.3);
}
const bell = (f, t, v = .3) => { tone(f, f, t, .5, v); tone(f * 4, f * 4, t, .12, v * .35); };            // like a marimba

const sound = {
  wake,
  get on() { return on; },
  toggle() {
    on = !on; try { localStorage.setItem('sound', on ? 'on' : 'off'); } catch {}
    wake(); out.gain.setTargetAtTime(on ? LOUD : 0, ctx.currentTime, .02); if (on) this.pop();
  },
  pop() { tone(420, 900, 0, .09, .3); },
  count(n) { const f = [330, 392, 494][n]; tone(f * .55, f * 1.5, 0, .16, .5); tone(f, f, .03, .28, .22, 'triangle'); },     // a big bubble, higher each time
  show() { tone(660, 990, 0, .34, .34, 'triangle'); tone(990, 1320, .02, .3, .16); noise(1800, 7000, 0, .3, .16); },
  move(m) {
    if (m === 0) { tone(150, 42, 0, .32, .9); noise(500, 90, 0, .16, .7, 'lowpass'); }                                          // rock: thud
    if (m === 1) { noise(700, 4200, 0, .28, .7, 'bandpass', 1.4, .1); tone(210, 130, .1, .12, .25); }                           // paper: swish
    if (m === 2) for (const t of [0, .1]) { noise(5200, 7800, t, .06, .8, 'bandpass', 3); tone(2700, 3300, t, .05, .12, 'square'); }  // scissors: snip snip
  },
  win() { [523, 659, 784, 1047].forEach((f, i) => bell(f, i * .09)); bell(1319, .42, .22); },
  squirt() { noise(900, 300, 0, .16, .4, 'bandpass', 2); for (const t of [.2, .25, .3, .36]) { noise(1100, 160, t, .15, .55, 'lowpass', 3); tone(240, 70, t, .13, .3); } },
  laugh() { [1, .94, .89, .84, .74].forEach((k, i) => { tone(300 * k, 190 * k, i * .2, .17, .34, 'sawtooth', .02); tone(150 * k, 95 * k, i * .2, .17, .3, 'triangle', .02); noise(900, 500, i * .2, .1, .16); }); },
  draw() { bell(392, 0); bell(392, .17); },
  confused() { tone(230, 250, 0, .16, .3, 'triangle'); tone(250, 470, .17, .32, .3, 'triangle', .03); },
  fanfare() {                                                                                                                      // you win the game
    [[523, 0, .12], [523, .13, .12], [523, .26, .12], [784, .39, .3], [659, .68, .16], [1047, .84, .9]].forEach(([f, t, d]) => { tone(f, f, t, d, .26, 'triangle', .01); tone(f / 2, f / 2, t, d, .2, 'sawtooth', .015); });
    [1319, 1568].forEach(f => tone(f, f, .84, .9, .13)); for (let i = 0; i < 6; i++) bell(1568 * (1 + i % 3 * .25), 1.1 + i * .09, .1);
  },
  lost() { [[330, 318, 0, .28], [311, 300, .32, .28], [294, 283, .64, .28], [277, 190, .96, .9]].forEach(([a, b, t, d]) => { tone(a, b, t, d, .26, 'sawtooth', .03); tone(a / 2, b / 2, t, d, .24, 'triangle', .03); }); },
  camera(start) { (start ? [300, 400, 540, 720] : [540, 400, 300]).forEach((f, i) => tone(f, f * 1.7, i * .07, .11, .28)); },
  charge(x) {                                                                                                                      // 0 to 1: rises while you hold your fist
    if (!ctx || (!hum && !x)) return;
    if (!hum) { const o = ctx.createOscillator(), g = ctx.createGain(); o.type = 'triangle'; g.gain.value = 0; o.connect(g).connect(out); o.start(); hum = { o, g }; }
    hum.o.frequency.setTargetAtTime(130 + 330 * x * x, ctx.currentTime, .03); hum.g.gain.setTargetAtTime(x ? .05 + .17 * x : 0, ctx.currentTime, .04);
  },
};

return sound; })();
// The game inside the project pop-up: you click your moves. The version that reads your real hand is at LIVE.
const LIVE = 'https://azizjenzri.github.io/outsmart-the-octopus/', GOAL = 5;
const YOU = '#ffc531', OCTO = '#f0563a', NAME = ['Rock', 'Paper', 'Scissors'], WINS = ['Rock breaks scissors.', 'Paper covers rock.', 'Scissors cut paper.'];
const SEA = { idle: '#86cdc9', show: '#86cdc9', happy: '#f0563a', annoyed: '#ffc531', beaten: '#ffc531', draw: '#c5d0d6' };
const sleep = ms => new Promise(r => setTimeout(r, ms)), history = [], games = { you: 0, ai: 0 };          // it remembers your habits while the page is open
let guessed = 0;

const html = `<div class="og"><div class="og-bar"><p class="og-score" role="img"><span><b>0</b><i></i></span><span><b>0</b><i></i></span></p><span class="og-goal">First to ${GOAL} wins</span></div>
<div class="og-st"><div class="og-you"><p class="og-hint">Pick a move. The octopus has already chosen its own.</p></div><div class="og-tank"><p class="og-say" aria-live="polite" aria-atomic="true"></p></div><canvas aria-hidden="true"></canvas><p class="og-big" aria-hidden="true"></p></div>
<div class="og-ctl"><div class="og-moves" role="group" aria-label="Your move">${NAME.map((n, m) => `<button type="button" data-m="${m}">${handSVG(POSE[m], '#fff')}<span>${n}</span></button>`).join('')}</div><div class="og-more"><a href="${LIVE}" target="_blank" rel="noopener"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4 7h11v10H4zM15 11l5-3v8l-5-3"/></svg>Play with your real hand</a><button type="button" class="og-snd" aria-label="Sound"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4 9.500v5h3.500L12 18.500v-13L7.500 9.500Z" fill="currentColor"/><path class="on" d="M15.500 9.500a3.600 3.600 0 0 1 0 5M18 7a7.200 7.200 0 0 1 0 10"/><path class="off" d="M16 9.500l5 5M21 9.500l-5 5"/></svg></button></div></div>
<div class="og-over" hidden><h4 tabindex="-1"></h4><p></p><button type="button">Play again</button></div></div>`;

function start(root) {
  const $ = s => root.querySelector(s), tank = $('.og-tank'), sayEl = $('.og-say'), bigEl = $('.og-big'), over = $('.og-over'), boxes = [...$('.og-score').children];
  const octopus = createOctopus($('canvas'), tank), score = { you: 0, ai: 0, draw: 0 };
  let busy = false, sea = SEA.idle, flood = null;
  const move = (el, frames, ms, easing = 'ease-out') => calm.matches ? null : el.animate(frames, { duration: ms, easing });
  const restart = (el, name) => { el.className = name.split(' ')[0]; el.getBoundingClientRect(); el.className = name; };
  const big = (text, kind = '') => { bigEl.textContent = text; restart(bigEl, 'og-big' + (kind && ' og-' + kind)); };
  const say = (text, mood) => { sayEl.textContent = text; restart(sayEl, 'og-say og-new'); if (mood) feel(mood); };

  function feel(mood) {                                                    // the tank takes the colour of the winner
    octopus.mood(mood); if (sea === SEA[mood]) return;
    flood?.remove(); tank.style.background = sea; sea = SEA[mood];
    const at = sea === YOU ? '0% 60%' : '60% 75%'; flood = document.createElement('div'); flood.className = 'og-flood'; flood.style.background = sea; tank.prepend(flood);
    move(flood, [{ clipPath: `circle(0% at ${at})` }, { clipPath: `circle(150% at ${at})` }], 520, 'cubic-bezier(.4, 0, .6, 1)');
  }
  function showScore() {
    ['you', 'ai'].forEach((who, i) => { boxes[i].firstChild.textContent = score[who]; boxes[i].lastChild.style.setProperty('--won', score[who]); });
    $('.og-score').setAttribute('aria-label', `You ${score.you}, octopus ${score.ai}`);
  }
  function newGame() {
    score.you = score.ai = score.draw = 0; showScore(); over.hidden = true; octopus.flag(false); say('New game. I remember how you play.', 'idle');
  }
  function endGame(who) {
    const you = who === 'you'; games[who]++; big(''); octopus.yours(null); octopus.hold(null); octopus.flag(you); octopus.crown(!you);
    $('.og-over h4').textContent = you ? 'You outsmarted the octopus!' : 'The octopus wins the game';
    $('.og-over p').textContent = `${score.you} to ${score.ai}. It guessed ${guessed} of your ${history.length} moves so far. Pure luck is 1 in 3.`;
    over.className = 'og-over' + (you ? '' : ' og-lost'); over.hidden = false; move(over, [{ opacity: 0, translate: '0 24px' }, { opacity: 1, translate: '0 0' }], 320);
    if (you) { say('Fine. You are the champion. For now.', 'beaten'); sound.fanfare(); octopus.shower(); }
    else { say('The crown is mine!', 'happy'); sound.lost(); octopus.fizz(24); }
    $('.og-over button').focus({ preventScroll: true });
  }
  async function play(you) {
    if (busy) return; if (!over.hidden) newGame();
    const guess = predictNext(history), ai = beats(guess), who = outcome(you, ai), habit = reason(history, guess);
    busy = true; $('.og-hint').hidden = true; score[who]++; if (guess === you) guessed++; history.push(you);
    big(''); feel('show'); octopus.crown(false); octopus.hold(ai); octopus.yours(POSE[you], false);
    await sleep(octopus.clash(who) * 1000); if (!root.isConnected) return;
    sound.move(who === 'you' ? you : ai); octopus.fizz(8);
    await sleep(260); if (!root.isConnected) return;
    showScore(); if (who !== 'draw') move(boxes[who === 'you' ? 0 : 1], [{ scale: 1 }, { scale: 1.3 }, { scale: 1 }], 420);
    if (who === 'ai') { big('Got you!', 'lose'); say(`${WINS[ai]} ${habit || 'That was a lucky guess.'}`, 'happy'); sound.laugh(); octopus.fizz(14); }
    else if (who === 'you') { big('You win!', 'win'); say(`${WINS[you]} Argh! I expected ${MOVES[guess]}.`, 'annoyed'); sound.win(); sound.squirt(); octopus.squirt(true); octopus.shower(); }
    else { big('Draw', 'tie'); say(`We both played ${MOVES[you]}. I expected ${MOVES[guess]}.`, 'draw'); sound.draw(); }
    if (who !== 'draw' && score[who] === GOAL) { await sleep(1600); if (!root.isConnected) return; endGame(who); }
    busy = false;
  }

  const snd = $('.og-snd'), showSound = () => snd.setAttribute('aria-pressed', sound.on);
  for (const type of ['pointerdown', 'keydown']) root.addEventListener(type, () => sound.wake(), true);
  $('.og-moves').onclick = e => { const b = e.target.closest('button'); if (b) play(+b.dataset.m); };
  $('.og-over button').onclick = newGame; snd.onclick = () => { sound.toggle(); showSound(); };
  root.onpointermove = e => { const r = root.getBoundingClientRect(), to = v => Math.max(-1, Math.min(1, v)); octopus.look(to(((e.clientX - r.left) / r.width - .8) * 2.5), to(((e.clientY - r.top) / r.height - .5) * 2)); };
  showSound(); showScore(); sayEl.textContent = 'I already know what you will play first. Probably.';
}

return { html, start, cover: 'images/octopus.webp' };
})();
