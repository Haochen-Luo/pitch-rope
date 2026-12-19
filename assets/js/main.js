/* Pitch-RoPE project page: audio players, the question switch, two geometry widgets, result charts. No dependencies. */
(function () {
  "use strict";
  var NS = "http://www.w3.org/2000/svg";
  var C = { ours: "#266C7D", ours2: "#918F87", ours3: "#A9A69E", red: "#8C8880", orange: "#E0481C", ink: "#121212",
            ink2: "#55534E", ink3: "#686660", line: "#D7D5CC", chance: "#E5E3DB", base: "#D9D6CE" };

  function el(tag, attrs, parent, text) {
    var e = document.createElementNS(NS, tag);
    for (var k in attrs) e.setAttribute(k, attrs[k]);
    if (text !== undefined) e.textContent = text;
    if (parent) parent.appendChild(e);
    return e;
  }
  function clear(svg) { while (svg.firstChild) svg.removeChild(svg.firstChild); }
  function isNarrow() { return window.innerWidth < 640; }

  /* ---------------- audio: one clip at a time, tap to play (iOS Safari: play() inside the tap handler) ---------- */
var peaks={"chord_g_major.mp3":[2.5,[55,100,83,97,72,64,71,55,64,48,55,44,45,49,26,43,33,36,37,28,33,33,29,30,29,28,27,28,21,28,25,20,26,16,24,23,16,21,17,20,18,16,16,17,16,14,16,13,14,15,10,15,11,13,14,9,13,12,11,12,11,12,11,11,9,12,10,9,11,7,11,10,7,10,8,9,9,8,8,9,8,8,8,7,8,8,6,8,7,7,8,5,7,7,6,6,6,6,6,6]],"chord_g_minor.mp3":[1.0,[24,70,79,71,78,78,79,69,70,63,69,69,76,69,67,65,77,69,76,69,72,74,80,76,74,76,81,76,86,73,83,77,88,87,75,88,83,86,93,85,88,87,90,92,81,91,97,76,100,87,79,95,91,83,92,82,99,80,82,82,90,88,89,65,86,90,90,83,67,91,90,77,91,78,79,93,72,86,79,85,93,61,84,84,76,83,60,67,62,50,55,43,45,47,40,37,28,24,17,7]],"contour_3_notes.mp3":[3.5,[91,99,98,99,97,97,95,98,97,98,97,98,98,99,99,96,98,96,99,98,100,98,97,97,97,99,97,99,69,0,0,0,0,0,0,49,97,97,100,98,96,99,99,97,98,100,98,98,98,99,96,99,99,97,98,100,99,97,99,99,97,99,100,96,42,0,0,0,0,0,0,71,98,97,98,98,97,97,98,97,96,97,97,98,97,97,96,99,97,99,99,99,96,100,99,98,98,99,99,91]],"contour_8_notes.mp3":[4.875,[77,76,79,80,77,77,68,64,55,32,5,0,32,80,78,82,80,79,71,65,61,49,27,2,0,50,78,77,80,78,78,73,67,62,47,21,0,0,60,78,80,82,81,75,69,62,60,41,15,0,0,67,100,94,90,92,91,89,89,81,58,18,0,0,79,100,89,90,89,83,83,80,72,47,10,0,5,82,93,89,84,80,77,74,70,57,32,3,0,31,87,92,85,80,79,75,71,69,54,27]],"guitar_harmony.mp3":[5.0,[36,43,66,100,81,69,60,58,73,77,69,62,80,86,82,77,73,70,70,71,73,69,62,51,55,63,61,61,58,57,62,98,94,82,71,73,58,78,77,73,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,8,37,42,67,100,81,68,59,58,74,77,69,62,80,85,82,77,73,70,70,71,73,69,62,51,54,64,61,60,59,56,62,97,96,82,71,73,59,78,77,73]],"guitar_melody.mp3":[6.0,[100,86,76,68,62,56,48,43,38,21,39,43,37,31,18,38,40,35,32,30,25,7,25,26,27,24,23,22,20,16,18,16,15,17,15,15,14,13,13,12,12,10,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,90,91,79,70,63,57,51,44,40,27,29,45,39,33,23,29,42,37,33,30,28,11,22,26,27,26,23,22,21,17,17,17,15,16,16,15,14,13,13,12,12,11]],"interval_nine_semitones.mp3":[11.0,[90,91,93,92,92,89,87,85,83,81,79,76,74,72,68,64,61,57,54,51,48,46,43,41,39,37,35,33,31,29,27,25,24,22,21,20,19,18,15,5,3,2,2,2,1,0,0,0,0,0,0,0,0,0,78,100,95,96,93,88,80,74,67,60,53,47,42,38,35,32,29,26,24,22,21,20,19,18,16,15,14,13,13,12,11,10,10,9,8,8,8,7,7,4,2,1,1,1,1,1]],"train_sawtooth_melody.mp3":[2.507,[0,0,0,0,89,98,99,99,99,98,98,98,98,98,99,98,98,98,98,98,96,21,81,89,90,89,90,88,90,89,89,89,90,90,66,54,84,84,83,83,84,84,84,84,83,84,84,81,12,81,87,88,88,88,89,87,86,16,92,99,99,100,100,100,99,97,20,89,94,96,96,96,96,96,97,95,96,95,96,72,47,75,74,74,74,74,74,74,73,74,74,75,73,19,0,0,0,0,0,0]],"train_sine_dyad.mp3":[1.316,[0,0,0,0,0,0,0,34,91,99,98,99,99,99,100,100,100,100,100,100,99,99,98,97,99,97,97,98,96,98,97,96,99,98,98,99,99,100,100,100,100,100,99,100,99,98,99,97,98,98,96,98,97,97,98,97,98,99,99,100,100,100,100,100,100,100,99,99,99,97,98,97,96,98,96,97,98,96,98,98,98,99,99,99,100,100,85,2,0,0,0,0,0,0,0,0,0,0,0,0]]};
  var current=null, film=document.querySelector('#film video');
  function halt(){
    if(current){ current.pause(); current=null; }
  }
  film.addEventListener("play",halt);
  // At the end, provide tap targets for the email address and the QR destination.
  function updateFilmCaption() {
    document.querySelector('#film .film-info').hidden = film.ended;
    document.querySelector('#film .film-contact').hidden = !film.ended;
  }
  ['ended','play','seeked'].forEach(function(event) {
    film.addEventListener(event, updateFilmCaption);
  });

  // Python's basic localhost server returns 200 for byte ranges. Reuse that
  // full response as a seekable Blob. Normal hosts keep native MP4 streaming.
  if (['127.0.0.1', 'localhost', '[::1]'].includes(location.hostname)) {
    const source = film.querySelector('source[type="video/mp4"]');
    async function prepareLocalFilm() {
      if (!source || new URL(source.src).origin !== location.origin) return;
      try {
        const response = await fetch(source.src, {headers: {Range: 'bytes=0-0'}});
        if (response.status !== 200) return;
        const data = await response.blob();
        if (!data.size || film.ended || film.error) return;
        const position = film.currentTime;
        const playing = !film.paused;
        const localURL = URL.createObjectURL(data);
        film.src = localURL;
        if (position) film.currentTime = position;
        if (playing) film.play().catch(function () {});
        window.addEventListener('pagehide', function (event) {
          if (!event.persisted) URL.revokeObjectURL(localURL);
        });
      } catch (_) {
        // Leave the original source available if the local preview request fails.
      }
    }
    if ('IntersectionObserver' in window) {
      const nearby = new IntersectionObserver(function (entries) {
        if (!entries[0].isIntersecting) return;
        nearby.disconnect();
        prepareLocalFilm();
      }, {rootMargin: '300px 0px'});
      nearby.observe(film);
    } else prepareLocalFilm();
  }
  function fmt(t) { t=Math.max(0,Math.round(t));return Math.floor(t/60)+":"+("0"+t%60).slice(-2) }
  document.querySelectorAll('.player').forEach(function(p){
    var btn=p.querySelector("button"), time=p.querySelector(".time"), src=p.dataset.src;
    var bar=p.querySelector(".bar"),audio=new Audio(),data=peaks[src.split("/").pop()];
    var duration=data[0],key=p.parentElement.querySelector(".cap")||p.closest("article").querySelector("h3");
    var label=key.textContent.trim();
    if (p.nextElementSibling && p.nextElementSibling.classList.contains("cap")) label=p.nextElementSibling.textContent.trim();
    // Pool nearby peaks so the compact players still show individual strokes.
    var stride=p.closest('.duo')?4:p.closest('.side')?2:1;
    var levels=[];
    for(var i=0;i<data[1].length;i+=stride)levels.push(Math.max.apply(null,data[1].slice(i,i+stride)));
    var wave=el('svg',{viewBox:'0 0 '+(levels.length*4)+' 48',preserveAspectRatio:'none','aria-hidden':'true'},null);
    var d=levels.map(function(y,i){return 'M'+(i*4+2)+' '+(24-y*.207)+'v'+(y*.414+.5)}).join('');
    el('path',{d:d,stroke:'currentColor','stroke-linecap':'round','stroke-width':2.15},wave);
    bar.replaceChildren(wave,wave.cloneNode(true));
    var seek=document.createElement('input');
    seek.type='range';seek.min=0;seek.max=1000;seek.value=0;seek.setAttribute('aria-label','Seek · '+label); bar.append(seek);
    btn.textContent=''; audio.preload='none';audio.src=src;
    function sync(){
      var playing=!audio.paused&&!audio.ended, at=audio.ended?0:audio.currentTime;
      btn.classList.toggle('playing',playing);
      btn.setAttribute('aria-label',(playing?'Pause':'Play')+' · '+label);
      if (time)time.textContent=fmt(duration-at);
      seek.value=Math.round(at/duration*1000)||0;
      seek.setAttribute("aria-valuetext",fmt(at)+" / "+fmt(duration));
      bar.style.setProperty('--at',100*at/duration+'%');
    }
    function play(){
      if(current!==audio)halt();
      film.pause();current=audio;
      audio.play().catch(function(e){sync();if(e.name!=='AbortError')btn.setAttribute("aria-label","Retry · "+label)});
    }
    btn.addEventListener('click',function(){if(audio.paused)play();else audio.pause()});
    seek.addEventListener('input',function(){
      var at=Number(seek.value)/1000;
      if(audio.readyState)audio.currentTime=at*duration;
      else {audio.addEventListener("loadedmetadata",function(){audio.currentTime=at*duration},{once:true});play()}
    });
    audio.addEventListener("loadedmetadata",function(){if(isFinite(audio.duration))duration=audio.duration;sync()});
    ['play','ended','pause','timeupdate','seeked','error'].forEach(function(name){audio.addEventListener(name,sync)});
    sync();
  });
// Each diagram plays its own test item. Cue times follow the two phrases.
  document.querySelectorAll('.tune').forEach(function (panel) {
    var button=panel.querySelector('.tune-play'), status=button.querySelector('.tune-status');
    var notes=button.querySelectorAll('.pitch-dot'), labels=Array.from(status.childNodes);
    // optional second view of the same notes (the pitch circle): it mirrors the play state of this diagram
    var mirror=panel.dataset.echo?document.querySelector('.tune-echo[data-echo="'+panel.dataset.echo+'"]'):null;
    var echoes=mirror?mirror.querySelectorAll('[data-note]'):[];
    function reflect(){if(mirror)['first-active','repeat-active','lifted'].forEach(function(c){mirror.classList.toggle(c,panel.classList.contains(c))})}
    var cues=panel.dataset.times.split(',').map(Number), stops=panel.dataset.stops.split(',').map(Number);
    var half=cues.length/2, audio=new Audio(), frame=0, last=-2;
    audio.preload='none';
    audio.src=panel.dataset.audio;
    audio.volume=Number(panel.dataset.volume);
    function paint(){
      var t=audio.currentTime, i=-1;
      while(i+1<cues.length && t>=cues[i+1]) i++;
      var repeat=i>=half;
      if(t>=stops[repeat?1:0]) i=-1;
      if(i!==last){
        last=i;
        panel.classList.toggle('first-active',!repeat && i>=0);
        panel.classList.toggle('repeat-active',repeat && i>=0);
        notes.forEach(function(note,j){note.classList.toggle('sounding',i===j)});
        echoes.forEach(function(e){e.classList.toggle('sounding',Number(e.dataset.note)===i)});
      }
      panel.classList.toggle('lifted',t>=cues[half]-.44);
      reflect();
      frame=requestAnimationFrame(paint);
    }
    function stop(){
      last=-2;
      cancelAnimationFrame(frame);
      panel.classList.remove('first-active','repeat-active','lifted');
      notes.forEach(function(note){note.classList.remove('sounding')});
      echoes.forEach(function(e){e.classList.remove('sounding')});
      reflect(); if(mirror)mirror.classList.remove('playing');
      button.setAttribute('aria-pressed','false');
    }
    audio.addEventListener('play',function(){
      if(current!==audio){audio.pause();return}
      if(!status.childElementCount) status.replaceChildren(...labels);
      button.setAttribute('aria-pressed','true');
      if(mirror)mirror.classList.add('playing');
      cancelAnimationFrame(frame);
      paint();
    });
    audio.addEventListener('pause',stop);
    audio.addEventListener('ended',stop);
    audio.addEventListener('error',function(){stop();status.textContent='Tap to retry'});
    button.addEventListener('click',function(){
      if(!audio.paused){audio.pause();return}
      if(current!==audio){halt();audio.currentTime=0}
      film.pause(); current=audio;
      audio.play().catch(function(e){if(e.name!=='AbortError'){stop();status.textContent='Tap to retry'}});
    });
  });
  var shortDialog=document.querySelector('.short-dialog'), shortFilm=shortDialog.querySelector('video');
  var shortOpen=document.querySelector('.short-open');   // the hero button was removed on 12-19; the dialog stays
  if(shortOpen) shortOpen.addEventListener('click',function(){
    halt(); film.pause();
    shortDialog.showModal(); shortFilm.currentTime=0;
    shortFilm.play().catch(function(){ /* Native controls remain available. */ });
  });
  shortDialog.querySelector('button').addEventListener('click',function(){shortDialog.close()});
  shortDialog.addEventListener('click',function(e){if(e.target===shortDialog)shortDialog.close()});
  shortDialog.addEventListener('close',function(){shortFilm.pause()});

  var menu=document.querySelector('.menu'),nav=document.querySelector('.topnav');
  function toggleNav(show){menu.setAttribute("aria-expanded",String(show));nav.classList.toggle('open',show)}
  menu.onclick=function(){toggleNav(!nav.classList.contains('open'))};
  document.addEventListener('click',function(e){if(!menu.contains(e.target))toggleNav(false)});
  document.addEventListener('keydown',function(e){if(e.key==='Escape'&&nav.classList.contains('open')){toggleNav(false);menu.focus()}});
  var links=Array.from(nav.querySelectorAll('a[href^="#"]'));
  var queued=false;
  function highlight(){
    queued=false;
    var id='';
    links.forEach(function(l){if(document.querySelector(l.hash).getBoundingClientRect().top<=145)id=l.hash});
    if(window.scrollY+window.innerHeight>=document.documentElement.scrollHeight-5)id='#bibtex';
    links.forEach(function(l){if(l.hash===id)l.setAttribute('aria-current','location');else l.removeAttribute('aria-current')});
  }
  window.addEventListener('scroll',function(){if(!queued){queued=true;requestAnimationFrame(highlight)}},{passive:true}); highlight();
  /* ---------------- question switch ---------------- */
  function setSwitch(b) {
    document.querySelectorAll(".qbtn").forEach(function (x) { x.classList.toggle("active", x === b); x.setAttribute("aria-pressed", String(x===b)); });
    document.getElementById("lamp-rel").classList.toggle("on", b.getAttribute("data-rel") === "1");
    document.getElementById("lamp-abs").classList.toggle("on", b.getAttribute("data-abs") === "1");
    document.getElementById("switch-say").textContent = b.getAttribute("data-say");
  }
  document.querySelectorAll(".qbtn").forEach(function (b) { b.addEventListener("click", function () { setSwitch(b); }); });
  var first = document.querySelector(".qbtn.active");
  if (first) setSwitch(first);

  /* ---------------- BibTeX copy ---------------- */
  var cb = document.getElementById("copy-bib");
  if (cb) cb.addEventListener("click", function () {
    var t = document.getElementById("bib-text").textContent;
    (navigator.clipboard ? navigator.clipboard.writeText(t) : Promise.reject()).then(function () {
      cb.textContent = "Copied"; setTimeout(function () { cb.textContent = "Copy"; }, 1500);
    }).catch(function () { var range=document.createRange();range.selectNodeContents(document.getElementById("bib-text"));var sel=window.getSelection();sel.removeAllRanges();sel.addRange(range);cb.textContent="Select and copy"; });
  });

  /* ---------------- widget A: transposition ---------------- */
  var MEL = [0, 5, 2, 9, 4];              // C F D A E, semitones above C4 (steps +5 -3 +7 -5)
  var NAMES = ["C", "C♯", "D", "E♭", "E", "F", "F♯", "G", "A♭", "A", "B♭", "B"];
  var DEG = 15;                           // rotation per semitone in the picture
  function arrow(svg, x1, y1, x2, y2, color, width) {   // a line with a small head at (x2, y2)
    var dx = x2 - x1, dy = y2 - y1, L = Math.sqrt(dx * dx + dy * dy);
    if (L < 6) return;
    var ux = dx / L, uy = dy / L, h = 6.5;
    el("line", { x1: x1, y1: y1, x2: x2 - ux * h * 0.7, y2: y2 - uy * h * 0.7, stroke: color, "stroke-width": width, "stroke-linecap": "round" }, svg);
    el("path", { d: "M" + x2 + "," + y2 + " L" + (x2 - ux * h - uy * h * 0.55) + "," + (y2 - uy * h + ux * h * 0.55) +
      " L" + (x2 - ux * h + uy * h * 0.55) + "," + (y2 - uy * h - ux * h * 0.55) + " Z", fill: color }, svg);
  }
  var SHIFT = "#D4703F";                  // the shift every note receives (equivariance)
  function drawTranspose(delta) {
    var svg = document.getElementById("w-transpose");
    if (!svg) return;
    clear(svg);
    var nw = isNarrow();
    svg.setAttribute("viewBox", nw ? "0 0 320 425" : "0 0 520 240");
    var x0 = 64, w = nw ? 246 : 258, y0 = nw ? 214 : 210, u = 6.9;   // u px per semitone, pitch range -7..16
    var top = y0 - u * 23;
    for (var s = -7; s <= 16; s++) {
      var pc = ((s % 12) + 12) % 12;
      if ([1, 3, 6, 8, 10].indexOf(pc) >= 0) el("rect", { x: x0, y: y0 - u * (s + 7) - u / 2, width: w, height: u, fill: "#F3F1EA" }, svg);
    }
    el("line", { x1: x0, y1: y0 + u / 2, x2: x0 + w, y2: y0 + u / 2, stroke: C.line }, svg);
    el("line", { x1: x0, y1: top - u / 2, x2: x0, y2: y0 + u / 2, stroke: C.line }, svg);
    el("text", { x: x0 - 8, y: top + 4, "text-anchor": "end", "font-size": 11, fill: C.ink3 }, svg, "pitch");
    el("text", { x: x0 + w, y: y0 + 20, "text-anchor": "end", "font-size": 11, fill: C.ink3 }, svg, "time");
    var step = w / MEL.length, moved = Math.abs(delta) > 0.25, I = 0, J = 3, gap = MEL[J] - MEL[I];
    var pts = MEL.map(function (m, i) { return [x0 + step * (i + 0.5), y0 - u * (m + delta + 7)]; });
    var ghost = MEL.map(function (m, i) { return [x0 + step * (i + 0.5), y0 - u * (m + 7)]; });
    var line = function (P) { return P.map(function (p) { return p.join(","); }).join(" "); };
    // the original melody stays as a grey shadow; an orange band shows how far each note moved (the same for all);
    // green arrows join neighbouring notes and carry each step, which does not change
    el("polyline", { points: line(ghost), fill: "none", stroke: "#CFCBC1", "stroke-width": 1.2, "stroke-dasharray": "3 3" }, svg);
    if (moved) {
      ghost.forEach(function (g, k) {
        var yA = Math.min(g[1], pts[k][1]), yB = Math.max(g[1], pts[k][1]);
        el("rect", { x: g[0] - 11, y: yA, width: 22, height: yB - yA, fill: "rgba(212,112,63,0.16)" }, svg);
      });
      ghost.forEach(function (p) { el("rect", { x: p[0] - 11, y: p[1] - 3.6, width: 22, height: 7.2, rx: 3.6, fill: "#DEDAD1" }, svg); });
      arrow(svg, ghost[I][0] - 16, ghost[I][1], pts[I][0] - 16, pts[I][1], SHIFT, 1.8);
      var lab = (delta >= 0 ? "+" : "−") + Math.abs(delta).toFixed(2), my = (ghost[I][1] + pts[I][1]) / 2;
      el("text", { x: ghost[I][0] - 22, y: my - 1, "text-anchor": "end", "font-size": 11.5, "font-weight": 600, fill: SHIFT }, svg, lab);
      el("text", { x: ghost[I][0] - 22, y: my + 12, "text-anchor": "end", "font-size": 10, fill: SHIFT }, svg, "every note");
    }
    for (var k = 0; k + 1 < pts.length; k++) {
      var a0 = pts[k], a1 = pts[k + 1], st = MEL[k + 1] - MEL[k];
      arrow(svg, a0[0] + 12, a0[1], a1[0] - 12, a1[1], C.ours, 1.6);
      var dx = a1[0] - a0[0], dy = a1[1] - a0[1], L = Math.sqrt(dx * dx + dy * dy), nx = dy / L, ny = -dx / L;   // left-hand normal
      if (ny > 0) { nx = -nx; ny = -ny; }                                                                         // always the upper side
      el("text", { x: (a0[0] + a1[0]) / 2 + nx * 6, y: (a0[1] + a1[1]) / 2 + ny * 6 + 4, "text-anchor": nx < 0 ? "end" : "start",
        "font-size": 11, "font-weight": 600, fill: C.ours }, svg, (st > 0 ? "+" : "−") + Math.abs(st));
    }
    pts.forEach(function (p, i) {
      el("rect", { x: p[0] - 11, y: p[1] - 3.6, width: 22, height: 7.2, rx: 3.6, fill: (i === I || i === J) ? C.ours : "#8ec3cd" }, svg);
    });
    el("text", { x: x0 + w, y: top - 21, "text-anchor": "end", "font-size": 11.5, "font-weight": 600, fill: C.ours }, svg, "every step: unchanged");
    el("text", { x: pts[I][0], y: delta > 0.25 ? pts[I][1] - 9 : pts[I][1] + 19, "text-anchor": "middle", "font-size": 13, "font-style": "italic", fill: C.ink }, svg, "i");
    el("text", { x: pts[J][0], y: pts[J][1] - 9, "text-anchor": "middle", "font-size": 13, "font-style": "italic", fill: C.ink }, svg, "j");
    var key = NAMES[((Math.round(delta) % 12) + 12) % 12];
    var cents = Math.round((delta - Math.round(delta)) * 100);
    el("text", { x: x0 + 6, y: top - 21, "font-size": 12, fill: C.ink2 }, svg,
      "melody in " + key + (cents ? (cents > 0 ? " +" : " ") + cents + " cents" : ""));

    // the circle: each note turns by the same angle (orange arcs); the angle between i and j does not change (green)
    var cx = nw ? 168 : 420, cy = nw ? 306 : 108, R = nw ? 56 : 62;
    el("circle", { cx: cx, cy: cy, r: R, fill: "#faf9f4", stroke: C.line, "stroke-width": 1.2 }, svg);
    var a0i = -MEL[I] * DEG + 20, a0j = -MEL[J] * DEG + 20, ai = a0i - delta * DEG, aj = a0j - delta * DEG;
    function pt(a, r) { var t = a * Math.PI / 180; return [cx + r * Math.cos(t), cy + r * Math.sin(t)]; }
    function arcPath(a1, a2, r) {
      var p1 = pt(a1, r), p2 = pt(a2, r), large = Math.abs(a2 - a1) > 180 ? 1 : 0, sweep = a2 > a1 ? 1 : 0;
      return "M" + p1.join(",") + " A" + r + "," + r + " 0 " + large + " " + sweep + " " + p2.join(",");
    }
    var r0 = 30;
    el("path", { d: "M" + cx + "," + cy + " L" + pt(ai, r0).join(",") + arcPath(ai, aj, r0).replace(/^M[^A]*/, " ") + " Z", fill: "rgba(38,108,125,0.12)" }, svg);
    el("path", { d: arcPath(ai, aj, r0), fill: "none", stroke: C.ours, "stroke-width": 3 }, svg);
    if (moved) {
      [a0i, a0j].forEach(function (a) {
        var e = pt(a, R - 4);
        el("line", { x1: cx, y1: cy, x2: e[0], y2: e[1], stroke: "#CFCBC1", "stroke-width": 1.6, "stroke-dasharray": "3 2.5", "stroke-linecap": "round" }, svg);
      });
      [[a0i, ai], [a0j, aj]].forEach(function (pa) {
        el("path", { d: arcPath(pa[0], pa[1], R + 6), fill: "none", stroke: SHIFT, "stroke-width": 2.2, "stroke-linecap": "round" }, svg);
      });
    }
    [[ai, "i"], [aj, "j"]].forEach(function (a) {
      var e = pt(a[0], R - 4), l = pt(a[0], R + 18);
      el("line", { x1: cx, y1: cy, x2: e[0], y2: e[1], stroke: C.ink, "stroke-width": 2, "stroke-linecap": "round" }, svg);
      el("circle", { cx: e[0], cy: e[1], r: 3.2, fill: C.ink }, svg);
      el("text", { x: l[0], y: l[1] + 4, "text-anchor": "middle", "font-size": 13, "font-style": "italic", fill: C.ink }, svg, a[1]);
    });
    el("circle", { cx: cx, cy: cy, r: 3, fill: C.ink }, svg);
    if (moved) el("text", { x: cx, y: cy + R + 30, "text-anchor": "middle", "font-size": 12.5, fill: SHIFT, "font-weight": 600 }, svg,
      "same turn for every note");
    el("text", { x: cx, y: cy + R + 47, "text-anchor": "middle", "font-size": 12.5, fill: C.ours, "font-weight": 600 }, svg,
      "angle i to j: unchanged");
  }
  var slider = document.getElementById("delta"), out = document.getElementById("delta-out");
  if (slider) {
    var upd = function () { var d = parseFloat(slider.value); out.textContent = (d >= 0 ? "+" : "−") + Math.abs(d).toFixed(2) + " semitones"; drawTranspose(d); };
    slider.addEventListener("input", upd);
    upd();
  }

  /* ---------------- widget B: major / minor ---------------- */
  var CHORDS = { major: [0, 4, 7], minor: [0, 3, 7] };
  function bispec(pcs, k1, k2) {   // Im of c_k1 c_k2 conj(c_{k1+k2}), c_k = sum_b exp(2 pi i k pc / 12)
    function c(k) { var re = 0, im = 0; pcs.forEach(function (p) { var a = 2 * Math.PI * k * p / 12; re += Math.cos(a); im += Math.sin(a); }); return [re, im]; }
    var a = c(k1), b = c(k2), d = c(k1 + k2);
    var re = a[0] * b[0] - a[1] * b[1], im = a[0] * b[1] + a[1] * b[0];
    return im * d[0] - re * d[1];
  }
  // Major and minor as mirror images. The dial is turned so the mirror axis (halfway between E-flat and E) is vertical:
  // C major (C E G) flipped left to right is C minor (C E-flat G). Pair gaps are written on the arcs; the 3-note pattern
  // (Im B, computed with bispec) flips sign in every entry. Clicking a circle plays the chord.
  var chordAudio = null;
  function playChord(pcs) {
    try {
      chordAudio = chordAudio || new (window.AudioContext || window.webkitAudioContext)();
      var t0 = chordAudio.currentTime + 0.02, out = chordAudio.createGain();
      out.gain.value = 0.18; out.connect(chordAudio.destination);
      pcs.forEach(function (pc) {
        var f = 440 * Math.pow(2, (60 + pc - 69) / 12);
        [[1, 1], [2, 0.35], [3, 0.12]].forEach(function (h) {
          var o = chordAudio.createOscillator(), g = chordAudio.createGain();
          o.type = "sine"; o.frequency.value = f * h[0];
          g.gain.setValueAtTime(0, t0); g.gain.linearRampToValueAtTime(h[1], t0 + 0.012);
          g.gain.exponentialRampToValueAtTime(0.0008, t0 + 2.2);
          o.connect(g); g.connect(out); o.start(t0); o.stop(t0 + 2.3);
        });
      });
    } catch (e) { /* no audio available */ }
  }
  function hand(parent, x, y, flip) {
    // an open hand, palm toward the reader: thumb splayed up and out on the left; flip gives the mirror-image right hand
    var g = el("g", { transform: "translate(" + x + "," + y + ") scale(" + (flip ? -1 : 1) + ",1)" }, parent);
    var st = { fill: "#f3efe6", stroke: C.ink2, "stroke-width": 1.3, "stroke-linejoin": "round" };
    el("rect", Object.assign({ x: -8.25, y: 2, width: 4.5, height: 15, rx: 2.25, transform: "rotate(-42 -6 16)" }, st), g);
    el("rect", Object.assign({ x: -8, y: 0, width: 18, height: 19, rx: 6 }, st), g);
    [[-7, -14], [-2.5, -17], [2, -16], [6.5, -12]].forEach(function (f) { el("rect", Object.assign({ x: f[0], y: f[1] + 2, width: 4, height: -f[1], rx: 2 }, st), g); });
  }
  function drawChord(q) {
    var svg = document.getElementById("w-chord");
    if (!svg) return;
    clear(svg);
    var W = 520, H = 404;
    svg.setAttribute("viewBox", "0 0 " + W + " " + H);
    var NM = ["C", "C\u266f", "D", "E\u266d", "E", "F", "F\u266f", "G", "A\u266d", "A", "B\u266d", "B"];
    var GAPCOL = { 4: C.ours, 3: "#c98a2b", 5: "#9b978e" };
    var panels = [{ name: "C major", pcs: [0, 4, 7] }, { name: "C minor", pcs: [0, 3, 7] }];
    var mats = [];
    panels.forEach(function (P, i) {
      var cx = i ? 400 : 120, cy = 158, R = 56, g = el("g", { style: "cursor:pointer" }, svg);
      g.addEventListener("click", function () { playChord(P.pcs); });
      el("text", { x: cx, y: 24, "text-anchor": "middle", "font-size": 18, "font-weight": 650, fill: C.ink }, g, P.name);
      el("text", { x: cx, y: 42, "text-anchor": "middle", "font-size": 12.5, fill: C.ours }, g, "\u25b6 click to hear");
      var tilt = i ? -20 : 20;   // opposite turns keep the two dials exact mirror images and tilt the C-G base
      function ang(p) { return ((p - 3.5) * 30 - 90 + tilt) * Math.PI / 180; }
      function pt(p, r) { return [cx + r * Math.cos(ang(p)), cy + r * Math.sin(ang(p))]; }
      el("circle", { cx: cx, cy: cy, r: R, fill: "#faf9f4", stroke: C.line, "stroke-width": 1.2 }, g);
      for (var k = 0; k < 12; k++) { var d = pt(k, R); el("circle", { cx: d[0], cy: d[1], r: 1.7, fill: C.ink3 }, g); }
      // the three gaps as arcs around the circle, labelled outside
      var seq = P.pcs.concat([P.pcs[0] + 12]);
      for (var j = 0; j < 3; j++) {
        var p0 = seq[j], p1 = seq[j + 1], gap = p1 - p0, a0 = ang(p0), a1 = ang(p1), rr = R + 7;
        var large = gap > 6 ? 1 : 0;
        el("path", { d: "M" + (cx + rr * Math.cos(a0)) + "," + (cy + rr * Math.sin(a0)) + " A" + rr + "," + rr + " 0 " + large + " 1 " + (cx + rr * Math.cos(a1)) + "," + (cy + rr * Math.sin(a1)),
          fill: "none", stroke: GAPCOL[gap], "stroke-width": gap === 5 ? 2 : 3.2, "stroke-linecap": "round" }, g);
        var lp = pt((p0 + p1) / 2, R + 31), side = Math.cos(ang((p0 + p1) / 2)), anchor = "middle";
        // a label beside the dial starts just outside the arc, so its text never runs back over the circle
        if (Math.abs(side) > 0.8) { anchor = side > 0 ? "start" : "end"; lp[0] = cx + (side > 0 ? 1 : -1) * (R + 13); }
        el("text", { x: lp[0], y: lp[1] + 2, "text-anchor": anchor, "font-size": 17, "font-weight": 700, fill: GAPCOL[gap] }, g, String(gap));
        el("text", { x: lp[0], y: lp[1] + 15, "text-anchor": anchor, "font-size": 10.5, fill: GAPCOL[gap] }, g, "semitones");
      }
      el("polygon", { points: P.pcs.map(function (p) { return pt(p, R).join(","); }).join(" "), fill: "rgba(38,108,125,0.09)", stroke: "none" }, g);
      for (var e = 0; e < 3; e++) {   // each side coloured by its gap, like its arc: the colours swap sides in the mirror
        var q0 = seq[e], q1 = seq[e + 1], ga = pt(q0, R), gb = pt(q1, R), gp = q1 - q0;
        el("line", { x1: ga[0], y1: ga[1], x2: gb[0], y2: gb[1], stroke: GAPCOL[gp], "stroke-width": gp === 5 ? 2.2 : 4, "stroke-linecap": "round" }, g);
      }
      P.pcs.forEach(function (p) {
        var d = pt(p, R), l = pt(p, R - 15);
        el("circle", { cx: d[0], cy: d[1], r: 4.5, fill: C.ours }, g);
        var acc = NM[p].length > 1;
        el("text", { x: l[0] - (acc ? 3.5 : 0), y: l[1] + 5, "text-anchor": "middle", "font-size": 14.5, "font-weight": 650, fill: C.ink }, g, NM[p].charAt(0));
        // the flat is drawn, not typed: symbol fonts differ per system and left a gap or an overlap
        if (acc) el("path", { d: "M0,-11V0.4C2.4,-0.6 4.6,-2.4 4.6,-4.3C4.6,-6.6 1.6,-6.6 0,-4.4", transform: "translate(" + (l[0] + 3.4) + "," + (l[1] + 4.6) + ")", fill: "none", stroke: C.ink, "stroke-width": 1.45, "stroke-linecap": "round", "stroke-linejoin": "round" }, g);
      });
      mats.push({ cx: cx, pcs: P.pcs });
    });
    el("text", { x: 260, y: 258, "text-anchor": "middle", "font-size": 13, fill: C.ink3 }, svg, "12 semitones around the circle");
    // mirror: a pane with hatching, a left and a right hand, and a double arrow
    var mx = 260, mg = el("g", {}, svg);
    el("line", { x1: mx, y1: 100, x2: mx, y2: 210, stroke: C.ink2, "stroke-width": 2.2, "stroke-linecap": "round" }, mg);
    for (var yy = 104; yy <= 208; yy += 8) el("line", { x1: mx, y1: yy, x2: mx + 7, y2: yy - 7, stroke: C.ink3, "stroke-width": 1.1 }, mg);
    hand(mg, mx - 28, 126, false);
    hand(mg, mx + 28, 126, true);
    el("line", { x1: mx - 40, y1: 174, x2: mx + 40, y2: 174, stroke: C.ours, "stroke-width": 1.8 }, mg);
    el("path", { d: "M" + (mx - 40) + ",174 l9,-5 v10 z", fill: C.ours }, mg);
    el("path", { d: "M" + (mx + 40) + ",174 l-9,-5 v10 z", fill: C.ours }, mg);
    el("text", { x: mx, y: 230, "text-anchor": "middle", "font-size": 15, "font-weight": 600, fill: C.ink2 }, svg, "mirror");
    // the 3-note pattern: every entry flips sign
    el("text", { x: 260, y: 288, "text-anchor": "middle", "font-size": 14, "font-weight": 600, fill: C.ink2 }, svg, "3-note pattern (bispectrum)");
    var sz = 15;
    mats.forEach(function (M) {
      var hx = M.cx - 2 * sz, hy = 300;
      for (var k1 = 1; k1 <= 4; k1++) for (var k2 = 1; k2 <= 4; k2++) {
        var val = bispec(M.pcs, k1, k2), m = Math.min(1, Math.abs(val) / 4);
        var col = Math.abs(val) < 1e-6 ? "#F3F1EA" : (val > 0 ? "rgba(38,108,125," + (0.25 + 0.75 * m) + ")" : "rgba(224,72,28," + (0.25 + 0.75 * m) + ")");
        el("rect", { x: hx + (k2 - 1) * sz, y: hy + (k1 - 1) * sz, width: sz - 2, height: sz - 2, rx: 2, fill: col }, svg);
      }
    });
    el("text", { x: 260, y: 336, "text-anchor": "middle", "font-size": 15, "font-weight": 650, fill: C.ink2 }, svg, "every entry flips sign");
    var ly = 378;
    el("rect", { x: 196, y: ly - 10, width: 12, height: 12, rx: 2, fill: C.ours }, svg);
    el("text", { x: 213, y: ly, "font-size": 13, fill: C.ink3 }, svg, "positive");
    el("rect", { x: 272, y: ly - 10, width: 12, height: 12, rx: 2, fill: C.orange }, svg);
    el("text", { x: 289, y: ly, "font-size": 13, fill: C.ink3 }, svg, "negative");
  }
  document.querySelectorAll(".tbtn").forEach(function (b) {
    b.addEventListener("click", function () {
      document.querySelectorAll(".tbtn").forEach(function (x) { x.classList.toggle("active", x === b); x.setAttribute("aria-pressed", String(x===b)); });
      chordQ = b.getAttribute("data-q"); drawChord(chordQ);
    });
  });
  document.querySelectorAll(".tbtn").forEach(function(x){x.setAttribute("aria-pressed",String(x.classList.contains("active")))});
  var chordQ = "major";
  drawChord(chordQ);

  /* ---------------- charts ---------------- */
  // groups: [{title, sub, chance, bars: [[label, value, kind, bold]]}], kind: red | base | sft | nogeo | ours
  function add(tag,cls,parent,content){
    var node=document.createElement(tag);node.className=cls;
    if(content!==undefined)node.textContent=content;parent.append(node);return node
  }
  function meter(host,b,g){
    var cell=add('div','measure '+b[2]+(b[3]?' strong':''),host);
    cell.setAttribute("aria-label",b[0]+' · '+g.title+' '+g.sub+' · '+b[1].toFixed(1)+'%');
    var track=add('div','rail',cell);
    if(g.chance)track.style.setProperty('--guess',g.chance+'%');
    var bar=add('i','fill',track);bar.style.width=b[1]+'%';
    add('span','value',cell,b[1].toFixed(1));
  }
  function title(host,g){
    var label=add('div','measure-title',host);
    add('strong','',label,g.title);
    if(g.sub)add('span','',label,g.sub);
  }
  // Paper styling. Wide screens: the three tasks side by side, one row per model (compact). Narrow screens: one block
  // per task. Random guessing is a dashed line behind the bars, named in the legend and above each axis.
  function pcBar(row,b,g){
    var tr=add('div','pc-track'+(g.chance?'':' nog'),row);if(g.chance)tr.style.setProperty('--guess',g.chance+'%');
    tr.setAttribute('aria-label',b[0]+' · '+g.title+' · '+b[1].toFixed(1)+'%');
    var bar=add('i','pc-bar',tr);bar.style.width=b[1]+'%';
    var v=add('span','pc-val',tr,b[1].toFixed(1));v.style.left='calc('+b[1]+'% + 6px)';
  }
  function pcScale(row,g){
    var lt=add('div','pc-track'+(g.chance?'':' nog'),row);if(!g.chance)return;lt.style.setProperty('--guess',g.chance+'%');
    add('span','pc-guess-label',lt,'random guess '+g.chance+'%');
  }
  function teaserChart(id,groups,keys){
    var host=document.getElementById(id);if(!host)return;host.replaceChildren();host.classList.add('pc');host._groups=groups;host._keys=keys;host._wide=window.innerWidth>=760;host.style.setProperty('--n',groups.length);
    var legend=add('div','pc-legend',host);
    (keys||[['red','Frontier models'],['base','Qwen2.5-Omni-7B as released'],['sft','+ fine-tuning'],['ours','+ Pitch-RoPE (ours)']]).forEach(function(k){
      var it=add('span','pc-key '+k[0],legend);add('i','',it);add('span','',it,k[1]);
    });
    var gk=add('span','pc-key guess',legend);add('i','',gk);add('span','',gk,'Random guessing');
    if(window.innerWidth>=760){
      host.classList.add('pc-cols');host.classList.remove('pc-stack');
      var head=add('div','pc-row pc-colhead',host);add('span','pc-name',head,'');
      groups.forEach(function(g){var h=add('div','pc-head',head);add('strong','',h,g.title);if(g.sub)add('span','',h,g.sub)});
      var sc=add('div','pc-row pc-scale',host);add('span','pc-name',sc,'');groups.forEach(function(g){pcScale(sc,g)});
      groups[0].bars.forEach(function(b0,i){
        var row=add('div','pc-row '+b0[2]+(b0[3]?' strong':''),host);add('span','pc-name',row,b0[0]);
        groups.forEach(function(g){pcBar(row,g.bars[i],g)});
      });
      return;
    }
    host.classList.add('pc-stack');host.classList.remove('pc-cols');
    groups.forEach(function(g){
      var block=add('div','pc-group',host);
      var hd=add('div','pc-head',block);add('strong','',hd,g.title);if(g.sub)add('span','',hd,g.sub);
      var lab=add('div','pc-row pc-scale',block);add('span','pc-name',lab,'');pcScale(lab,g);
      g.bars.forEach(function(b){var row=add('div','pc-row '+b[2]+(b[3]?' strong':''),block);add('span','pc-name',row,b[0]);pcBar(row,b,g)});
    });
  }
  function transferChart(id,models){
    var host=add('table','cross',document.getElementById(id));
    host.setAttribute('aria-label','Accuracy on full PitchBench tasks, standard SFT to Pitch-RoPE');
    var header=host.createTHead().insertRow();
    ['Task','NVIDIA Audio Flamingo 3','Google Gemma 4 E4B'].forEach(function(name,i){
      var th=add('th','',header,name);th.scope='col';
      if(i)add('span','thsub',th,'fine-tuning → Pitch-RoPE');   // both columns compare against same-data fine-tuning
    });
    var body=host.createTBody();
    ['Melodic interval','Harmonic interval','Chord quality'].forEach(function(task,i){
      var row=body.insertRow();
      add('th','',row,task).scope='row';
      models.forEach(function(scores){
        var start=scores[2*i], end=scores[2*i+1], cell=row.insertCell();
        add('span','',cell,start.toFixed(1)+' → ');
        add('b','',cell,end.toFixed(1));
        add('span','gain',cell,'+'+(end-start).toFixed(1)+' pts');
      });
    });
  }
  function fr(t, sub, ch, v) {
    return { title: t, sub: sub, chance: ch, bars: [
      ["GPT-6.3 Astra", v[0], "red", 1], ["Gemini 3.1 Pro †", v[1], "red"], ["Qwen-3.5 Omni Plus †", v[2], "red"],
      ["Qwen2.5-Omni-7B", v[3], "base"], ["+ fine-tuning", v[4], "sft"], ["+ Pitch-RoPE (ours)", v[5], "ours", 1]] };
  }
  function drawCharts() {
  teaserChart("chart-frontier", [
    fr("Melodic interval", "two notes in a row", 4, [13.3, 19.5, 15.7, 7.6, 46.3, 93.6]),
    fr("Harmonic interval", "two notes at once", 8.3, [11.7, 6.9, 9.1, 5.6, 24.5, 58.9]),
    fr("Chord quality", "ten kinds", 10, [10.0, 13.0, 13.0, 10.4, 12.9, 57.8])
  ]);
  function ab(t, sub, ch, v) {
    return { title: t, sub: sub, chance: ch, bars: [["Fine-tuning", v[0], "sft"], ["No geometry", v[1], "nogeo"], ["Pitch-RoPE", v[2], "ours", 1]] };
  }
  teaserChart("chart-ablation", [
    ab("Melodic interval", "two notes in a row", 4, [46.3, 55.4, 93.5]),
    ab("Harmonic interval", "two notes at once", 8.3, [24.5, 20.4, 57.9]),
    ab("Chord quality", "ten kinds", 10, [12.9, 14.6, 56.1]),
    ab("34 unseen instruments", "eight relational tasks", 0, [54.5, 57.2, 85.5]),
    ab("Chord matching", "real guitar recordings", 50, [56.4, 57.8, 83.1])
  ], [['sft','Standard SFT'],['nogeo','Side stream without geometry'],['ours','Pitch-RoPE']]);
  transferChart("chart-backbones", [
    [5.1, 67.4, 12.5, 66.4, 12.5, 56.2],
    [10.6, 95.3, 13.4, 80.6, 10.4, 56.2]
  ]);
  }
  drawCharts();
  var wasNarrow = isNarrow(), lastW = window.innerWidth, rt = null;
  window.addEventListener("resize", function () {
    clearTimeout(rt);
    rt = setTimeout(function () {
      if (window.innerWidth === lastW) return;
      lastW = window.innerWidth;
      /* CSS tracks adapt without redrawing the charts. */
      if (isNarrow() !== wasNarrow) { wasNarrow = isNarrow(); drawChord(chordQ); if (slider) upd(); }
      var tc = document.getElementById("chart-frontier");
      if (tc && tc._groups && (window.innerWidth >= 760) !== tc._wide) teaserChart("chart-frontier", tc._groups);
      var ta = document.getElementById("chart-ablation");
      if (ta && ta._groups && (window.innerWidth >= 760) !== ta._wide) teaserChart("chart-ablation", ta._groups, ta._keys);
    }, 150);
  });

  // general benchmarks: a quiet two-column table
  var gen = [["LibriSpeech clean, WER ↓", "17.5", "3.7", "3.1"], ["LibriSpeech other, WER ↓", "23.7", "6.5", "6.5"], ["FLEURS English, WER ↓", "12.6", "7.2", "7.1"],
             ["FLEURS Chinese, CER ↓", "8.7", "8.7", "8.8"], ["MMAU", "72.3", "76.9", "75.9"], ["VoiceBench OBQA", "80.2", "84.2", "83.5"],
             ["VoiceBench MMSU", "56.0", "56.6", "57.1"], ["VoiceBench refusal", "95.2", "96.3", "96.1"], ["VoiceBench IFEval", "38.5", "44.1", "43.1"]];
  var g = document.getElementById("chart-general");
  if (g) {
    // 12-17: grouped into three abilities, in the same table style as the transfer table above
    var groups = [["Speech recognition", "word / character error, lower is better", [0, 1, 2, 3]],
                  ["Audio understanding", "accuracy, higher is better", [4]],
                  ["Spoken assistant", "VoiceBench, higher is better", [5, 6, 7, 8]]];
    var short = ["LibriSpeech clean", "LibriSpeech other", "FLEURS English", "FLEURS Chinese", "MMAU", "OBQA", "MMSU", "Refusal", "IFEval"];
    var html = '<table class="cross gen-table"><thead><tr><th>Ability</th><th>Released Qwen2.5-Omni-7B <span class="garrow">→</span> <b>with Pitch-RoPE</b></th></tr></thead><tbody>';
    groups.forEach(function (gr) {
      html += '<tr><th>' + gr[0] + '<span class="gdir">' + gr[1] + '</span></th><td>';
      gr[2].forEach(function (i) {
        html += '<span class="gi"><span class="gn">' + short[i] + '</span> ' + gen[i][1] + ' <span class="garrow">→</span> <b>' + gen[i][3] + '</b></span>';
      });
      html += '</td></tr>';
    });
    g.innerHTML = html + '</tbody></table>';
  }
})();

// "Test your ears" is folded by default; the button opens or closes it.
(function () {
  var t = document.querySelector('.peek-toggle');
  if (!t) return;
  var box = document.getElementById(t.getAttribute('aria-controls')), label = t.querySelector('span');
  t.addEventListener('click', function () {
    var open = t.getAttribute('aria-expanded') !== 'true';
    t.setAttribute('aria-expanded', String(open));
    box.classList.toggle('open', open);
    label.textContent = open ? 'Show fewer clips' : 'Show all clips';
    if (!open) box.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
  });
})();
