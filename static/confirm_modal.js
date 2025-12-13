// Global confirm modal to replace window.confirm()
// Usage: add data-confirm="message" to a <button type="submit"> or <form>.
// Optional: data-confirm-title, data-confirm-ok, data-confirm-cancel.

(function () {
  const modal = document.getElementById('confirmModal');
  if (!modal) return;
  const backdrop = modal.querySelector('.cmodal-backdrop');
  const panel = modal.querySelector('.cmodal');
  const titleEl = modal.querySelector('#cmodalTitle');
  const msgEl = modal.querySelector('#cmodalMsg');
  const btnOk = modal.querySelector('#cmodalOk');
  const btnCancel = modal.querySelector('#cmodalCancel');

  if (!backdrop || !panel || !titleEl || !msgEl || !btnOk || !btnCancel) return;

  let pending = null; // { form, submitter, ... }

  function isOpen() {
    return modal.classList.contains('open');
  }

  function open(opts) {
    pending = opts;
    titleEl.textContent = opts.title || 'Подтвердите действие';
    msgEl.textContent = opts.message || 'Вы уверены?';
    btnOk.textContent = opts.okText || 'Да, продолжить';
    btnCancel.textContent = opts.cancelText || 'Отмена';
    // Make it visible even if CSS is stale/cached.
    modal.style.display = 'block';
    modal.classList.add('open');
    modal.setAttribute('aria-hidden', 'false');
    try { document.body.style.overflow = 'hidden'; } catch (e) {}
    // Focus cancel by default (safer)
    setTimeout(() => btnCancel.focus(), 0);
  }

  function close() {
    modal.classList.remove('open');
    modal.setAttribute('aria-hidden', 'true');
    modal.style.display = 'none';
    try { document.body.style.overflow = ''; } catch (e) {}
    pending = null;
  }

  function submitPending(p) {
    const cur = p || pending;
    if (!cur || !cur.form) return;
    const form = cur.form;
    const submitter = cur.submitter;

    // prevent re-entry (submit handlers)
    form.dataset.confirmBypass = '1';
    try {
      if (typeof form.requestSubmit === 'function') {
        if (submitter) form.requestSubmit(submitter);
        else form.requestSubmit();
      } else {
        form.submit();
      }
    } finally {
      // allow future confirms
      delete form.dataset.confirmBypass;
    }
  }

  function findConfirmTarget(el) {
    if (!el) return null;
    const btn = el.closest('button[data-confirm], input[type="submit"][data-confirm]');
    if (btn) return btn;
    const form = el.closest('form[data-confirm]');
    if (form) return form;
    return null;
  }

  document.addEventListener('click', (e) => {
    const t = e.target;
    if (!(t instanceof Element)) return;
    const target = findConfirmTarget(t);
    if (!target) return;

    const form = target.tagName === 'FORM' ? target : target.form;
    if (!form) return;

    // Only intercept submits (buttons or forms)
    if (target.tagName !== 'FORM') {
      const type = (target.getAttribute('type') || '').toLowerCase();
      if (type && type !== 'submit') return;
    }

    const msg = target.getAttribute('data-confirm') || form.getAttribute('data-confirm');
    if (!msg) return;

    const title = target.getAttribute('data-confirm-title') || form.getAttribute('data-confirm-title') || '';
    const okText = target.getAttribute('data-confirm-ok') || form.getAttribute('data-confirm-ok') || '';
    const cancelText = target.getAttribute('data-confirm-cancel') || form.getAttribute('data-confirm-cancel') || '';
    try {
      open({
        form,
        submitter: target.tagName === 'FORM' ? null : target,
        message: msg,
        title,
        okText,
        cancelText,
      });
      e.preventDefault();
    } catch (err) {
      // If something goes wrong, don't block the default submit.
    }
  }, true);

  document.addEventListener('submit', (e) => {
    const form = e.target;
    if (!(form instanceof HTMLFormElement)) return;
    if (form.dataset.confirmBypass === '1') return;
    if (!form.hasAttribute('data-confirm')) return;
    if (isOpen()) return;

    const msg = form.getAttribute('data-confirm') || '';
    if (!msg) return;
    e.preventDefault();
    open({ form, submitter: null, message: msg });
  }, true);

  btnCancel.addEventListener('click', () => close());
  btnOk.addEventListener('click', () => {
    // Important: submit BEFORE we clear `pending` in close().
    const p = pending;
    close();
    submitPending(p);
  });

  backdrop.addEventListener('click', () => close());
  document.addEventListener('keydown', (e) => {
    if (!isOpen()) return;
    if (e.key === 'Escape') close();
    if (e.key === 'Enter' && (document.activeElement === btnOk)) {
      e.preventDefault();
      const p = pending;
      close();
      submitPending(p);
    }
  });
})();


