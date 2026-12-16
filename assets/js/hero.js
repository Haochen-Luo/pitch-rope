// One illustrative pitch plane. A fixed dial of semitone ticks, two notes a fifth apart, and a ribbon whose folds follow
// the notes. Changing key turns everything by whole semitones; the seven ticks between the notes never change.
(function () {
  'use strict';
  const canvas = document.querySelector('#orbit');
  if (!canvas || !canvas.getContext) return;
  const ctx = canvas.getContext('2d');
  const quiet = matchMedia('(prefers-reduced-motion: reduce)');
  const fixedT = parseFloat(new URLSearchParams(location.search).get('heroT')) * 1000;

  // Charts enter independently of the hero's playback and preview state.
  if ('IntersectionObserver' in window && !quiet.matches) {
    const once = new IntersectionObserver(es => es.forEach(e => { if (e.isIntersecting) { e.target.classList.add('enter'); once.unobserve(e.target); } }));
    document.querySelectorAll('.chart').forEach(ch => once.observe(ch));
  }

  const {sin, cos, PI} = Math;
  const tau = 2 * PI, omega = PI / 12, base = -128 * PI / 180;   // 15 degrees per semitone (illustration only)
  const interval = 7, gap = interval * omega;
  const HOLD = 1700, STEP = 170, SNAP = 115;                    // hold per key, ms per semitone  // auto tour, hold per key, ms per semitone
  const RANGE = 36;                                                // drag range: 1.5 turns each way
  const R_NOTE = 86, R_TICK0 = 97, R_TICK1 = 104, R_TICK_LONG = 111;
  const names = ['C', 'C♯', 'D', 'E♭', 'E', 'F', 'F♯', 'G', 'A♭', 'A', 'B♭', 'B'];
  function note(root, offset = 0) {
    const p = root + offset;
    const pc = x => ((x % 12) + 12) % 12;                  // pitch class, also below C3
    const name = offset === 7 && pc(root) === 1 ? 'G♯' : names[pc(p)];
    return name + (4 + Math.floor(p / 12));
  }
  const clamp = (x, a, b) => Math.max(a, Math.min(b, x));
  const ease = u => (1 - cos(PI * clamp(u, 0, 1))) / 2;
  const backOut = u => { u = clamp(u, 0, 1); const s = 1.9; return 1 + (s + 1) * Math.pow(u - 1, 3) + s * Math.pow(u - 1, 2); };

  // ---------------------------------------------------------------- the auto tour as a pure function of time
  // Always forward, by moves of different sizes that add up to one full turn (24 semitones), so the dial comes back
  // to where it started and the labels start again from C4. Whatever the move, the seven ticks stay seven.
  const MOVES = [2, 5, 3, 1, 4, 2, 7];
  const STARTS = MOVES.map((_, i) => MOVES.slice(0, i).reduce((x, y) => x + y, 0));   // 0 2 7 10 11 15 17
  const LEGMS = MOVES.map(n => HOLD + n * STEP);
  const LEG0 = LEGMS.map((_, i) => LEGMS.slice(0, i).reduce((x, y) => x + y, 0));
  const TOUR = LEGMS.reduce((x, y) => x + y, 0);
  const legStart = key => LEG0[STARTS.indexOf(((key % 24) + 24) % 24)];
  function tourAt(ms) {                     // -> {shift, key, step index within the move or -1}
    let t = ((ms % TOUR) + TOUR) % TOUR, i = 0;
    while (t >= LEGMS[i]) { t -= LEGMS[i]; i++; }
    const from = STARTS[i], n = MOVES[i];
    if (t < HOLD) return {shift: from, key: from, moving: -1};
    const k = Math.min(n - 1, Math.floor((t - HOLD) / STEP)), v = ((t - HOLD) - k * STEP) / SNAP;
    return {shift: from + k + backOut(v), key: from + k + 1, moving: k};
  }

  // ---------------------------------------------------------------- sound (off until the reader turns it on)
  let audio = null, soundOn = false;
  const hz = p => 261.6256 * Math.pow(2, p / 12);            // p semitones above C4
  let voices = [];                                            // notes of the phrase now sounding: {g, nodes}
  function tone(freq, at, dur, gain) {                        // synth fallback while the piano samples load
    const o = audio.createOscillator(), o2 = audio.createOscillator(), g = audio.createGain();
    voices.push({g, nodes: [o, o2]});
    o.type = 'triangle'; o2.type = 'sine'; o.frequency.value = freq; o2.frequency.value = 2 * freq;
    const g2 = audio.createGain(); g2.gain.value = 0.18;
    o.connect(g); o2.connect(g2); g2.connect(g); g.connect(audio.destination);
    g.gain.setValueAtTime(0, at);
    g.gain.linearRampToValueAtTime(gain, at + 0.012);
    g.gain.exponentialRampToValueAtTime(0.0008, at + dur);
    o.start(at); o2.start(at); o.stop(at + dur + 0.05); o2.stop(at + dur + 0.05);
  }
  // Piano: Salamander Grand Piano (Alexander Holm, CC BY 3.0), one sample every six semitones (C and F#, C1-C8),
  // repitched by playbackRate; fetched only once the reader turns the sound on.
  const SAMPLES = [];
  for (let m = 24; m <= 108; m += 6) SAMPLES.push(m);
  const piano = {}, pianoLoad = {};
  const sampleName = m => (m % 12 === 0 ? 'C' : 'Fs') + (Math.floor(m / 12) - 1);
  const nearest = midi => SAMPLES.reduce((a, b) => Math.abs(b - midi) < Math.abs(a - midi) ? b : a);
  function loadSample(s) {
    if (!pianoLoad[s]) pianoLoad[s] = fetch('assets/audio/piano/' + sampleName(s) + '.mp3')
      .then(r => r.arrayBuffer()).then(b => new Promise((ok, no) => audio.decodeAudioData(b, ok, no)))
      .then(buf => {                                         // level every sample to the same loudness over its first 0.4 s
        const d = buf.getChannelData(0), n = Math.min(d.length, Math.round(0.4 * buf.sampleRate)); let e = 0;
        for (let i = 0; i < n; i++) e += d[i] * d[i];
        piano[s] = {buf, k: 0.09 / Math.max(1e-4, Math.sqrt(e / n))};
      }).catch(() => {});
    return pianoLoad[s];
  }
  function pianoNote(p, at, dur, gain) {                      // p semitones above C4
    const midi = 60 + p, s = nearest(midi), smp = piano[s];
    if (!smp) { tone(hz(p), at, dur, 0.15); return; }
    const src = audio.createBufferSource(), g = audio.createGain();
    src.buffer = smp.buf; src.playbackRate.value = Math.pow(2, (midi - s) / 12);
    src.connect(g); g.connect(audio.destination);
    g.gain.setValueAtTime(gain * smp.k, at);
    g.gain.setValueAtTime(gain * smp.k, at + dur);
    g.gain.exponentialRampToValueAtTime(0.001, at + dur + 0.25);
    src.start(at); src.stop(at + dur + 0.3);
    voices.push({g, nodes: [src]});
  }
  let hushUntil = 0;                                          // no clicks while the two notes are sounding
  function click() {
    if (!soundOn || !audio || audio.currentTime < hushUntil) return;
    const t = audio.currentTime, o = audio.createOscillator(), g = audio.createGain(), f = audio.createBiquadFilter();
    o.type = 'triangle'; o.frequency.value = 1400;
    f.type = 'lowpass'; f.frequency.value = 2600;
    o.connect(f); f.connect(g); g.connect(audio.destination);
    g.gain.setValueAtTime(0.006, t); g.gain.exponentialRampToValueAtTime(0.0002, t + 0.018);
    o.start(t); o.stop(t + 0.025);
  }
  // The opening of "Twinkle, Twinkle, Little Star": do do sol sol, a perfect fifth that anyone can hum,
  // so a listener hears the same tune in every key. A new phrase fades out the one still sounding.
  function playFifth(root) {
    if (!soundOn || !audio) return;
    const now = audio.currentTime, t = now + 0.03;
    for (const v of voices) {
      v.g.gain.cancelScheduledValues(now);
      v.g.gain.setValueAtTime(v.g.gain.value, now);
      v.g.gain.linearRampToValueAtTime(0, now + 0.04);
      for (const n of v.nodes) { try { n.stop(now + 0.05); } catch (e) {} }
    }
    voices = [];
    const beat = 0.33;
    hushUntil = t + 3 * beat + 0.6;
    [0, 0, interval, interval].forEach((p, i) => pianoNote(root + p, t + i * beat, i === 3 ? 0.75 : 0.42, 1));
  }
  function buzz() { if (drag && navigator.vibrate) navigator.vibrate(6); }
  const soundBtn = document.querySelector('#orbit-sound');
  if (soundBtn) soundBtn.addEventListener('click', () => {
    soundOn = !soundOn;
    soundBtn.setAttribute('aria-checked', String(soundOn));
    const lab = soundBtn.querySelector('.sound-label'); if (lab) lab.textContent = soundOn ? 'Sound on' : 'Play “Twinkle, Twinkle”';
    soundBtn.classList.add('used');
    if (soundOn) {
      audio = audio || new (window.AudioContext || window.webkitAudioContext)();
      audio.resume();
      const root = Math.round(shift);
      const first = [loadSample(nearest(60 + root)), loadSample(nearest(60 + root + interval))];
      SAMPLES.forEach(loadSample);
      Promise.race([Promise.all(first), new Promise(ok => setTimeout(ok, 1200))]).then(() => playFifth(Math.round(shift)));
    }
  });

  // ---------------------------------------------------------------- static ribbon, drawn once per size
  const sheet = document.createElement('canvas');
  let width = 0, fontSize = 20;
  function drawSheet() {
    sheet.width = sheet.height = Math.ceil(canvas.width * 1.25);
    const c = sheet.getContext('2d'), scale = sheet.width / 600;
    c.setTransform(scale, 0, 0, scale, sheet.width / 2, sheet.height / 2);
    const count = Math.max(60, Math.round(width / 8.6));
    const crest = a => Math.exp(20 * (cos(a) - 1));
    const profile = Array.from({length: 720}, (_, j) => {
      const a = j * tau / 720;
      const fold = crest(a - base) + crest(a - base - gap);
      const mid = 184 + 21 * cos(2 * a + 1.46) + 6 * sin(3 * a + .86) - 25 * fold;
      const spread = 52 + 13 * sin(3 * a + .86) + 9 * cos(5 * a + 2.75);
      const bend = 47 * sin(2 * a - .28) + 8 * cos(3 * a + .4);
      return {x: cos(a), y: sin(a), mid, spread: .95 * spread * (1 - .90 * fold), bend: .93 * bend * (1 - .95 * fold)};
    });
    c.lineWidth = Math.max(.92, 300 / width);
    for (let i = 0; i < count; i++) {
      const v = 2 * i / (count - 1) - 1, k = cos(v * PI / 2);
      c.beginPath();
      for (const {x, y, mid, spread, bend} of profile) {
        const r = mid + v * spread + k * bend;
        c.lineTo(r * x, r * y);
      }
      c.closePath();
      c.strokeStyle = 'rgba(38,108,125,' + (.62 + .31 * v * v) + ')';
      c.stroke();
    }
  }

  // ---------------------------------------------------------------- one frame
  let shift = 0, pulse = 0, lastKey = 0;
  function render(s, key) {
    const scale = canvas.width / 600;
    ctx.setTransform(scale, 0, 0, scale, canvas.width / 2, canvas.height / 2);
    ctx.clearRect(-300, -281, 600, 562);
    const rotation = omega * s, start = base + rotation;
    ctx.save(); ctx.rotate(rotation); ctx.drawImage(sheet, -300, -300, 600, 600); ctx.restore();

    // fixed dial: fine ticks, semitone ticks, long ticks every octave; the 7 between the notes in green
    const lw = Math.max(1, 420 / width);
    for (let q = 0; q < 96; q++) {
      const a = base + q * omega / 4, semi = q % 4 === 0, n = Math.round(q / 4);
      if (semi) continue;
      ctx.beginPath(); ctx.moveTo(R_TICK0 * cos(a), R_TICK0 * sin(a)); ctx.lineTo((R_TICK0 + 3) * cos(a), (R_TICK0 + 3) * sin(a));
      ctx.strokeStyle = 'rgba(18,18,18,.10)'; ctx.lineWidth = lw * .7; ctx.stroke();
    }
    for (let n = 0; n < 24; n++) {
      const a = base + n * omega, rel = ((n - s) % 24 + 24) % 24;
      const inside = rel > -0.01 && rel < interval + 0.01, ends = Math.abs(rel) < .02 || Math.abs(rel - interval) < .02;
      const long = n % 12 === 0, r1 = inside ? R_TICK_LONG + 2 : long ? R_TICK_LONG : R_TICK1;
      ctx.beginPath(); ctx.moveTo(R_TICK0 * cos(a), R_TICK0 * sin(a)); ctx.lineTo(r1 * cos(a), r1 * sin(a));
      const glow = inside ? .78 + .22 * pulse : 0;
      ctx.strokeStyle = inside ? `rgba(38,108,125,${glow + (ends ? .1 : 0)})` : 'rgba(18,18,18,.28)';
      ctx.lineWidth = inside ? lw * 2.6 : lw; ctx.lineCap = 'round'; ctx.stroke();
    }

    // the two notes and the arc between them
    ctx.beginPath(); ctx.arc(0, 0, R_NOTE, 0, tau);
    ctx.lineWidth = Math.max(1.2, 480 / width); ctx.strokeStyle = 'rgba(38,108,125,.30)'; ctx.stroke();
    ctx.beginPath(); ctx.moveTo(0, 0); ctx.arc(0, 0, R_NOTE, start, start + gap);
    ctx.fillStyle = `rgba(38,108,125,${.06 + .05 * pulse})`; ctx.fill();
    ctx.beginPath(); ctx.arc(0, 0, R_NOTE, start, start + gap);
    ctx.strokeStyle = '#266c7d'; ctx.lineWidth = 2.2; ctx.stroke();
    ctx.font = '600 ' + fontSize + 'px Inter, "Segoe UI Symbol", "Apple Symbols", "Noto Sans Symbols 2", "Segoe UI", Arial, sans-serif';
    ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
    const settled = Math.abs(s - key) < 0.04;
    for (const pitch of [0, interval]) {
      const a = start + pitch * omega, x = cos(a), y = sin(a);
      if (pulse > 0) {
        ctx.beginPath(); ctx.arc(R_NOTE * x, R_NOTE * y, 6.5 + 9 * (1 - pulse), 0, tau);
        ctx.strokeStyle = `rgba(38,108,125,${.45 * pulse})`; ctx.lineWidth = 1.2; ctx.stroke();
      }
      ctx.beginPath(); ctx.arc(R_NOTE * x, R_NOTE * y, 6.5, 0, tau); ctx.fillStyle = '#185c6b'; ctx.fill();
      ctx.globalAlpha = settled ? 1 : 0.35;
      ctx.fillStyle = '#143f46';
      ctx.fillText(pitch ? 'sol' : 'do', 50 * x, 50 * y + 1);          // solfege: the same two syllables in every key
      ctx.globalAlpha = 1;
    }
    // the current key in the centre: a small 'key' over the root's letter name
    const kname = names[((Math.round(s) % 12) + 12) % 12];
    ctx.globalAlpha = settled ? 1 : 0.35;
    ctx.fillStyle = 'rgba(20,63,70,.55)'; ctx.font = '500 ' + Math.round(fontSize * 0.62) + 'px Inter, "Segoe UI", Arial, sans-serif';
    ctx.fillText('key', 0, -fontSize * 0.78);
    ctx.fillStyle = '#143f46'; ctx.font = '650 ' + Math.round(fontSize * 1.5) + 'px Inter, "Segoe UI Symbol", "Apple Symbols", "Segoe UI", Arial, sans-serif';
    ctx.fillText(kname, 0, fontSize * 0.42);
    ctx.globalAlpha = 1;
    if (canvas.getAttribute('aria-valuenow') !== String(key)) {
      canvas.setAttribute('aria-valuenow', key);
      canvas.setAttribute('aria-valuetext', note(key) + ' to ' + note(key, interval));
    }
  }

  // ---------------------------------------------------------------- playback: auto tour, dragging, or returning
  let clock = 0, lastNow = null, frameId = 0, visible = false;
  let drag = null;        // {id, mode: 'angle'|'x', start, ...}: the dial follows the pointer continuously
  let manual = null;      // after release: the semitone it settled on
  let back = null;        // {from, to, t}: stepping back to the nearest tour key
  let resumeAt = 0, lastStep = -1, lastTick = 0, turn = 0;   // turn: whole turns (24 semitones) the tour is offset by
  function arrive(key, landedOnKey) {
    pulse = 1; click(); buzz();
    if (landedOnKey) playFifth(key);
  }
  function ratchet(from, to, t) {          // same stepping as the tour: -> {shift, step}
    const n = Math.abs(to - from), dir = Math.sign(to - from);
    if (n === 0) return {shift: from, step: -1, done: true};
    const k = Math.min(n - 1, Math.floor(t / STEP)), u = (t - k * STEP) / SNAP;
    return {shift: from + dir * (k + backOut(u)), step: k, done: t >= n * STEP};
  }
  function frame(now) {
    const dt = lastNow === null ? 16 : Math.min(64, now - lastNow);
    lastNow = now;
    pulse = Math.max(0, pulse - dt / 260);
    if (drag) {                                             // follow the pointer; click at every semitone crossed
      shift = drag.value;
      const tick = Math.round(shift);
      if (tick !== lastTick) { lastTick = tick; arrive(tick, false); }
      render(shift, clamp(tick, -RANGE, RANGE));
    } else if (manual !== null) {                           // settle on the semitone, then wait
      shift += (manual - shift) * (1 - Math.exp(-dt / 55));
      if (now > resumeAt) {
        turn = 24 * Math.floor(manual / 24);                 // the next tour key ahead (never step backwards)
        const near = STARTS.concat(24).map(k => k + turn).find(k => k >= manual);
        if (near - turn === 24) turn += 24;
        back = {from: manual, to: near, t: 0}; manual = null; lastStep = -1;
      }
      render(shift, manual === null ? back.from : manual);
    } else if (back) {                                      // step back to the tour, as the tour itself steps
      back.t += dt;
      const r = ratchet(back.from, back.to, back.t);
      if (r.step !== lastStep) { if (r.step >= 0) arrive(back.from + Math.sign(back.to - back.from) * (r.step + 1), false); lastStep = r.step; }
      shift = r.shift;
      if (r.done) { shift = back.to; lastKey = back.to; clock = legStart(back.to - turn); lastStep = -1; back = null; playFifth(lastKey); }
      render(shift, back ? back.from : lastKey);
    } else {
      const before = clock % TOUR;
      clock += dt;
      if (clock % TOUR < before) turn = 0;                 // a full turn completed: back to the home octaves (same angle)
      const st = tourAt(clock), key = st.key + turn;
      if (st.moving !== lastStep) { if (st.moving >= 0) arrive(key, false); lastStep = st.moving; }
      if (st.moving === -1 && key !== lastKey) { lastKey = key; playFifth(key); }
      shift = st.shift + turn;
      render(shift, key);
    }
    frameId = requestAnimationFrame(frame);
  }
  function sync() {
    cancelAnimationFrame(frameId); lastNow = null;
    if (Number.isFinite(fixedT)) return;
    if (quiet.matches && !drag && manual === null) { render(shift, Math.round(shift)); return; }
    if (visible && !document.hidden) frameId = requestAnimationFrame(frame);
  }
  function resize() {
    if (!canvas.clientWidth || width === canvas.clientWidth) return;
    width = canvas.clientWidth;
    canvas.width = width * 2;
    canvas.height = Math.round(canvas.width * 560 / 600);
    fontSize = Math.max(20, 13.5 * 600 / width);
    drawSheet();
    if (Number.isFinite(fixedT)) { const st = tourAt(Math.max(0, fixedT)); render(st.shift, st.key); }
    else render(shift, lastKey);
  }

  // Mouse and pen turn the dial like a knob (15 degrees per semitone, exactly what the ticks show). Touch drags
  // sideways so that vertical scrolling stays free. Arrow keys step by one semitone.
  function angleAt(e) {
    const b = canvas.getBoundingClientRect();
    return Math.atan2(e.clientY - (b.top + b.height / 2), e.clientX - (b.left + b.width / 2));
  }
  function settle(v) {
    manual = clamp(Math.round(v), -RANGE, RANGE);
    back = null;
    resumeAt = performance.now() + 2600;
    playFifth(manual);
    if (quiet.matches) shift = manual;
    render(shift, manual);
  }
  if (!Number.isFinite(fixedT)) {
    canvas.addEventListener('pointerdown', e => {
      if (drag || !e.isPrimary || e.button !== 0) return;
      canvas.setPointerCapture(e.pointerId);
      const mode = e.pointerType === 'touch' ? 'x' : 'angle';
      drag = {id: e.pointerId, mode, start: shift, value: shift, x: e.clientX, a: angleAt(e), turned: 0};
      lastTick = Math.round(shift); manual = null; back = null;
      if (audio && soundOn) audio.resume();
      sync();
    });
    canvas.addEventListener('pointermove', e => {
      if (!drag || drag.id !== e.pointerId) return;
      if (drag.mode === 'angle') {
        const a = angleAt(e);
        let d = a - drag.a;
        if (d > PI) d -= tau; else if (d < -PI) d += tau;
        drag.a = a; drag.turned += d;
        drag.value = clamp(drag.start + drag.turned / omega, -RANGE - .4, RANGE + .4);
      } else {
        drag.value = clamp(drag.start + (e.clientX - drag.x) * 24 / width, -RANGE - .4, RANGE + .4);
      }
      shift = drag.value;                                  // draw now: no wait for the next frame
      const tick = Math.round(shift);
      if (tick !== lastTick) { lastTick = tick; arrive(tick, false); }
      render(shift, clamp(tick, -RANGE, RANGE));
    });
    const release = e => {
      if (!drag || drag.id !== e.pointerId) return;
      const v = drag.value;
      drag = null;
      settle(v);
      sync();
    };
    canvas.addEventListener('pointerup', release);
    canvas.addEventListener('pointercancel', release);
    canvas.addEventListener('lostpointercapture', release);
    canvas.addEventListener('keydown', e => {
      const cur = manual !== null ? manual : Math.round(shift);
      const keys = {ArrowLeft: cur - 1, ArrowDown: cur - 1, ArrowRight: cur + 1, ArrowUp: cur + 1, Home: 0, End: 0};
      if (!Object.hasOwn(keys, e.key)) return;
      e.preventDefault();
      arrive(keys[e.key], false);
      settle(keys[e.key]);
      sync();
    });
  }

  resize();
  if ('ResizeObserver' in window) new ResizeObserver(resize).observe(canvas);
  else window.addEventListener('resize', resize);
  if ('IntersectionObserver' in window) new IntersectionObserver(([e]) => { visible = e.isIntersecting; sync(); }).observe(canvas);
  else { visible = true; sync(); }
  document.addEventListener('visibilitychange', sync);
  quiet.addEventListener('change', sync);
})();
