(function () {
  'use strict';
  const quiet = matchMedia('(prefers-reduced-motion: reduce)');
  // Charts enter independently of the hero's playback and preview state.
  if ('IntersectionObserver' in window && !quiet.matches) {
    const once = new IntersectionObserver(es => es.forEach(e => { if (e.isIntersecting) { e.target.classList.add('enter'); once.unobserve(e.target); } }));
    document.querySelectorAll('.chart').forEach(ch => once.observe(ch));
  }
})();
