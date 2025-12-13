// UI polish: ripple + reveal + subtle tilt + cursor glow.
// No external deps. Respects prefers-reduced-motion.

(function () {
  const root = document.documentElement;
  const reduceMotion = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  // Cursor glow (CSS uses --mx/--my)
  if (!reduceMotion) {
    window.addEventListener('pointermove', (e) => {
      const x = Math.max(0, Math.min(1, e.clientX / Math.max(1, window.innerWidth)));
      const y = Math.max(0, Math.min(1, e.clientY / Math.max(1, window.innerHeight)));
      root.style.setProperty('--mx', (x * 100).toFixed(2) + '%');
      root.style.setProperty('--my', (y * 100).toFixed(2) + '%');
    }, { passive: true });
  }

  // Reveal on scroll
  try {
    const els = Array.from(document.querySelectorAll('.reveal, .card, .book, .messages > div'));
    if (!reduceMotion && 'IntersectionObserver' in window) {
      els.forEach(el => el.classList.add('reveal'));
      const io = new IntersectionObserver((entries) => {
        for (const ent of entries) {
          if (ent.isIntersecting) {
            ent.target.classList.add('in');
            io.unobserve(ent.target);
          }
        }
      }, { rootMargin: '0px 0px -10% 0px', threshold: 0.08 });
      els.forEach(el => io.observe(el));
    } else {
      els.forEach(el => el.classList.add('in'));
    }
  } catch (e) {}

  // Ripple effect
  function addRipple(el, x, y) {
    if (reduceMotion) return;
    if (!el || el.closest('input[type="range"]')) return;
    const rect = el.getBoundingClientRect();
    const ink = document.createElement('span');
    ink.className = 'ripple-ink';
    const size = Math.ceil(Math.max(rect.width, rect.height) * 1.15);
    ink.style.width = ink.style.height = size + 'px';
    ink.style.left = (x - rect.left - size / 2) + 'px';
    ink.style.top = (y - rect.top - size / 2) + 'px';
    el.classList.add('ripple');
    el.appendChild(ink);
    ink.addEventListener('animationend', () => ink.remove(), { once: true });
  }

  document.addEventListener('pointerdown', (e) => {
    const t = e.target;
    if (!(t instanceof Element)) return;
    const el =
      t.closest('button') ||
      t.closest('a') ||
      t.closest('.icon-btn') ||
      t.closest('.music-btn');
    if (!el) return;
    if (el.getAttribute('data-ripple') === '0') return;
    addRipple(el, e.clientX, e.clientY);
  }, { passive: true });

  // Subtle card tilt
  if (!reduceMotion) {
    const cards = Array.from(document.querySelectorAll('.card'));
    for (const card of cards) {
      let raf = 0;
      let lastX = 0;
      let lastY = 0;
      function update() {
        raf = 0;
        const r = card.getBoundingClientRect();
        const cx = r.left + r.width / 2;
        const cy = r.top + r.height / 2;
        const dx = (lastX - cx) / Math.max(1, r.width / 2);
        const dy = (lastY - cy) / Math.max(1, r.height / 2);
        const rx = Math.max(-1, Math.min(1, -dy)) * 5.5;
        const ry = Math.max(-1, Math.min(1, dx)) * 6.5;
        card.style.setProperty('--tilt-x', rx.toFixed(2) + 'deg');
        card.style.setProperty('--tilt-y', ry.toFixed(2) + 'deg');
        card.style.setProperty('--tilt-s', '1.00');
      }
      card.addEventListener('pointermove', (e) => {
        lastX = e.clientX;
        lastY = e.clientY;
        if (!raf) raf = requestAnimationFrame(update);
      }, { passive: true });
      card.addEventListener('pointerleave', () => {
        card.style.setProperty('--tilt-x', '0deg');
        card.style.setProperty('--tilt-y', '0deg');
        card.style.setProperty('--tilt-s', '1.00');
      }, { passive: true });
    }
  }
})();


