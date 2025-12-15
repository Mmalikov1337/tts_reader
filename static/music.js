// Global background music player (tracks from ./music folder)
// Visible on every page via templates/base.html

(function () {
  const audio = document.getElementById('bgm');
  const sel = document.getElementById('musicSelect');
  const titleEl = document.getElementById('musicTitle');
  const subEl = document.getElementById('musicSub');
  const btnPlay = document.getElementById('musicPlay');
  const btnPrev = document.getElementById('musicPrev');
  const btnNext = document.getElementById('musicNext');
  const btnLoop = document.getElementById('musicLoop');
  const btnMore = document.getElementById('musicMoreToggle');
  const more = document.getElementById('musicMore');
  const vol = document.getElementById('musicVol');
  const prog = document.getElementById('musicProgress');
  const timeEl = document.getElementById('musicTime');
  const durEl = document.getElementById('musicDur');

  if (!audio || !sel || !titleEl || !btnPlay || !btnPrev || !btnNext || !btnLoop || !btnMore || !more || !vol || !prog || !timeEl || !durEl) return;

  const STATE_KEY = 'bgm_state_v1';
  let tracks = [];
  let currentIdx = -1;
  let restoring = false;
  let isSeeking = false;
  let loopOne = false;

  // Volume tuning:
  // - Default music volume should be quiet enough to sit under TTS.
  // - Use a quadratic curve so the slider has more precision at low volumes.
  // - Cap music max volume to avoid overpowering audiobook playback.
  // Slider value is [0..1], actual audio.volume becomes slider^2 * VOL_MAX.
  const VOL_MAX = 0.40; // at slider=1, audio.volume will be 0.40
  const VOL_DEFAULT_SLIDER = 0.50; // ~0.10 actual volume with the cap
  function clamp01(x) {
    x = Number(x);
    if (!Number.isFinite(x)) return 0;
    return Math.max(0, Math.min(1, x));
  }
  function sliderToVolume(slider) {
    const s = clamp01(slider);
    return (s * s) * VOL_MAX;
  }
  function volumeToSlider(volume) {
    const v = clamp01(volume);
    return clamp01(Math.sqrt(v / VOL_MAX));
  }
  function applyVolumeFromSlider(slider) {
    audio.volume = sliderToVolume(slider);
  }

  function fmtTime(sec) {
    sec = Number.isFinite(sec) ? Math.max(0, sec) : 0;
    const m = Math.floor(sec / 60);
    const s = Math.floor(sec % 60);
    return `${m}:${String(s).padStart(2, '0')}`;
  }

  function loadState() {
    try {
      const raw = localStorage.getItem(STATE_KEY);
      return raw ? JSON.parse(raw) : {};
    } catch (e) {
      return {};
    }
  }

  function saveState(patch) {
    try {
      const cur = loadState();
      const next = Object.assign({}, cur, patch, { updated_at: Date.now() });
      localStorage.setItem(STATE_KEY, JSON.stringify(next));
    } catch (e) {}
  }

  function setTitle() {
    const t = tracks[currentIdx];
    titleEl.textContent = t ? `Музыка: ${t.name}` : 'Музыка: —';
  }

  function setPlayIcon() {
    btnPlay.textContent = audio.paused ? '▶' : '⏸';
  }

  function setLoopUI() {
    btnLoop.classList.toggle('active', loopOne);
  }

  function setMoreOpen(open) {
    more.classList.toggle('open', !!open);
    btnMore.classList.toggle('active', !!open);
    saveState({ expanded: !!open });
  }

  function setTrackByIndex(idx, autoplay) {
    if (!tracks.length) return;
    idx = ((idx % tracks.length) + tracks.length) % tracks.length;
    currentIdx = idx;
    const t = tracks[currentIdx];
    sel.value = String(currentIdx);
    audio.src = t.url;
    setTitle();
    saveState({ filename: t.filename, idx: currentIdx });
    if (autoplay) {
      audio.play().catch(() => {});
    }
  }

  function next(autoplay) { setTrackByIndex(currentIdx + 1, autoplay); }
  function prev(autoplay) { setTrackByIndex(currentIdx - 1, autoplay); }

  async function loadTracks() {
    const r = await fetch('/music/tracks');
    const data = await r.json();
    tracks = (data.tracks || []);
    sel.innerHTML = '';
    if (!tracks.length) {
      titleEl.textContent = 'Музыка: (папка music/ пуста)';
      subEl.textContent = 'Положите .mp3/.wav/.ogg в папку music/';
      return;
    }
    tracks.forEach((t, i) => {
      const opt = document.createElement('option');
      opt.value = String(i);
      opt.textContent = t.name;
      sel.appendChild(opt);
    });

    const st = loadState();
    const idxFromState = Number.isFinite(st.idx) ? parseInt(st.idx, 10) : -1;
    let idx = idxFromState;
    if (idx < 0 || idx >= tracks.length) {
      if (st.filename) {
        const found = tracks.findIndex(x => x.filename === st.filename);
        idx = found >= 0 ? found : 0;
      } else {
        idx = 0;
      }
    }
    setTrackByIndex(idx, false);

    // Restore volume + position
    // Migration:
    // - Old versions stored actual audio.volume in st.vol (linear).
    // - New version stores slider position in st.vol with st.vol_curve === 'sq'.
    let slider = VOL_DEFAULT_SLIDER;
    if (typeof st.vol === 'number') {
      slider = st.vol_curve === 'sq' ? clamp01(st.vol) : volumeToSlider(st.vol);
    }
    vol.value = String(slider);
    applyVolumeFromSlider(slider);
    loopOne = !!st.loop_one;
    audio.loop = loopOne;
    setLoopUI();
    setMoreOpen(!!st.expanded);
    if (typeof st.t === 'number' && st.t > 0) {
      restoring = true;
      audio.addEventListener('loadedmetadata', () => {
        try { audio.currentTime = Math.min(audio.duration || st.t, st.t); } catch (e) {}
        restoring = false;
      }, { once: true });
    }

    // Autoplay only if it was playing before reload
    if (st.playing) {
      audio.play().catch(() => {});
    }
  }

  btnPlay.addEventListener('click', () => {
    if (!tracks.length) return;
    if (audio.paused) {
      audio.play().catch(() => {});
    } else {
      audio.pause();
    }
  });
  btnNext.addEventListener('click', () => next(true));
  btnPrev.addEventListener('click', () => prev(true));
  btnLoop.addEventListener('click', () => {
    loopOne = !loopOne;
    audio.loop = loopOne;
    setLoopUI();
    saveState({ loop_one: loopOne });
  });
  btnMore.addEventListener('click', () => setMoreOpen(!more.classList.contains('open')));
  sel.addEventListener('change', () => setTrackByIndex(parseInt(sel.value, 10), true));

  vol.addEventListener('input', () => {
    const slider = clamp01(vol.value || VOL_DEFAULT_SLIDER);
    applyVolumeFromSlider(slider);
    saveState({ vol: slider, vol_curve: 'sq' });
  });

  // Allow adjusting music volume with mouse wheel when hovering the slider.
  // This is much faster than dragging when you want fine tweaks.
  vol.addEventListener('wheel', (e) => {
    // Prevent page scroll while adjusting volume.
    e.preventDefault();

    // Natural direction: wheel up -> louder, wheel down -> quieter.
    // deltaY > 0 means scrolling down.
    const dir = e.deltaY > 0 ? -1 : 1;

    // Use a small step; quadratic curve already gives more low-end precision.
    const step = e.shiftKey ? 0.01 : 0.03;
    const cur = clamp01(parseFloat(vol.value || String(VOL_DEFAULT_SLIDER)));
    const next = clamp01(cur + dir * step);

    vol.value = String(next);
    applyVolumeFromSlider(next);
    saveState({ vol: next, vol_curve: 'sq' });
  }, { passive: false });

  // Progress / seeking
  prog.addEventListener('input', () => { isSeeking = true; });
  prog.addEventListener('change', () => {
    const d = audio.duration || 0;
    if (d > 0) {
      const t = (parseInt(prog.value, 10) / 1000) * d;
      try { audio.currentTime = t; } catch (e) {}
      saveState({ t: audio.currentTime });
    }
    isSeeking = false;
  });

  audio.addEventListener('play', () => { setPlayIcon(); saveState({ playing: true }); });
  audio.addEventListener('pause', () => { setPlayIcon(); saveState({ playing: false, t: audio.currentTime }); });
  audio.addEventListener('loadedmetadata', () => {
    durEl.textContent = fmtTime(audio.duration || 0);
  });
  audio.addEventListener('timeupdate', () => {
    // Store occasionally; avoid too frequent writes.
    if (restoring) return;
    timeEl.textContent = fmtTime(audio.currentTime || 0);
    if (!isSeeking) {
      const d = audio.duration || 0;
      const p = d > 0 ? Math.round((audio.currentTime / d) * 1000) : 0;
      prog.value = String(Math.max(0, Math.min(1000, p)));
    }
    if (Math.floor(audio.currentTime) % 5 === 0) saveState({ t: audio.currentTime });
  });
  audio.addEventListener('ended', () => {
    // If loop is enabled, the browser handles looping.
    if (audio.loop) return;
    next(true);
  });

  setPlayIcon();
  timeEl.textContent = fmtTime(0);
  durEl.textContent = fmtTime(0);
  loadTracks().catch(() => {});
})();


