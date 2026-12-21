(function () {
  const $ = (id) => document.getElementById(id);
  const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const ACTIVE = 'inline-flex items-center gap-gutter-sm rounded-full bg-light-surface-container-lowest text-light-primary px-gutter-md py-gutter-xs font-label text-label-lg shadow-sm transition-colors duration-state-change ease-state-change';
  const INACTIVE = 'inline-flex items-center gap-gutter-sm rounded-full text-light-on-surface-variant px-gutter-md py-gutter-xs font-label text-label-lg transition-colors duration-state-change ease-state-change hover:text-light-on-surface';
  const CARD = 'rounded-md bg-light-surface-container-lowest p-gutter-lg shadow-[0_2px_12px_rgba(28,28,25,0.05)]';
  const BTN = 'inline-flex items-center justify-center gap-gutter-sm rounded-full px-gutter-lg py-gutter-sm font-label text-label-lg';

  const tab = document.querySelector('a[href*="DocumentProcessing"]');
  const main = document.querySelector('main');
  if (!tab || !main) return;
  tab.removeAttribute('href');
  tab.setAttribute('role', 'tab');
  tab.style.cursor = 'pointer';

  const panel = document.createElement('section');
  panel.id = 'panel-doc';
  panel.hidden = true;
  panel.className = 'flex flex-col gap-gutter-lg';
  panel.innerHTML = `
    <div>
      <h2 class="font-headline text-headline-lg text-light-on-surface">Document Processing</h2>
      <p class="font-body text-body-md text-light-on-surface-variant mt-gutter-xs">Upload a multi-line page. It is cleaned, split into lines, and each line is recognised separately.</p>
    </div>
    <div class="grid grid-cols-1 lg:grid-cols-12 gap-gutter-lg items-start">
      <article class="lg:col-span-5 ${CARD} flex flex-col gap-gutter-md">
        <input id="doc-file" type="file" accept="image/*" class="font-body text-body-sm">
        <img id="doc-preview" alt="" class="max-h-[260px] w-auto rounded object-contain bg-light-surface-container-low" hidden>
        <label class="flex items-center gap-gutter-sm font-body text-body-md"><input id="doc-red" type="checkbox" checked class="rounded"> Remove red annotations</label>
        <label class="flex items-center gap-gutter-sm font-body text-body-md"><input id="doc-pp" type="checkbox" checked class="rounded"> Post-processing</label>
        <label class="flex items-center gap-gutter-sm font-body text-body-md">Number of lines
          <input id="doc-lines" type="number" min="0" max="60" value="0" class="w-20 rounded bg-light-surface-container-low border border-light-outline-variant px-gutter-sm py-gutter-xs font-mono text-mono-sm">
          <span class="text-light-on-surface-variant text-body-sm">0 = auto-detect</span></label>
        <div class="flex items-center justify-between gap-gutter-md">
          <span id="doc-status" class="font-body text-body-sm text-light-on-surface-variant">Choose an image</span>
          <button id="doc-run" type="button" class="${BTN} bg-light-primary text-light-on-primary shadow-sm">Recognise page</button>
        </div>
      </article>
      <article class="lg:col-span-7 ${CARD} flex flex-col gap-gutter-md">
        <img id="doc-overlay" alt="Detected lines" class="max-h-[320px] w-auto rounded object-contain bg-light-surface-container-low" hidden>
        <div id="doc-lines-out" class="flex flex-col gap-gutter-sm"></div>
        <div id="doc-full" hidden class="rounded bg-light-surface-container-low p-gutter-md">
          <pre id="doc-text" class="font-mono text-mono-md text-light-on-surface whitespace-pre-wrap select-all"></pre>
          <button id="doc-copy" type="button" class="${BTN} bg-light-surface-container-high text-light-on-surface mt-gutter-sm">Copy text</button>
        </div>
      </article>
    </div>`;
  main.appendChild(panel);

  const tabs = [$('tab-single'), $('tab-batch')];
  const panels = [$('panel-single'), $('panel-batch')];
  tab.addEventListener('click', (e) => {
    e.preventDefault();
    tabs.forEach((t) => { t.className = INACTIVE; t.setAttribute('aria-selected', 'false'); });
    panels.forEach((p) => { p.hidden = true; });
    tab.className = ACTIVE;
    panel.hidden = false;
  });
  tabs.forEach((t) => t.addEventListener('click', () => { tab.className = INACTIVE; panel.hidden = true; }));
  tab.className = INACTIVE;

  $('doc-file').addEventListener('change', (e) => {
    const f = e.target.files[0];
    if (!f) return;
    $('doc-preview').src = URL.createObjectURL(f);
    $('doc-preview').hidden = false;
    $('doc-status').textContent = f.name;
  });

  $('doc-run').addEventListener('click', async () => {
    const f = $('doc-file').files[0];
    const st = $('doc-status');
    if (!f) { st.textContent = 'Choose an image first'; return; }
    const btn = $('doc-run');
    btn.disabled = true; st.textContent = 'Cleaning, splitting and recognising…';
    const fd = new FormData();
    fd.append('image', f);
    fd.append('pp', $('doc-pp').checked ? '1' : '0');
    fd.append('drop_red', $('doc-red').checked ? '1' : '0');
    fd.append('lines', $('doc-lines').value || '0');
    try {
      const r = await fetch('/api/document', { method: 'POST', body: fd });
      const j = await r.json();
      if (!r.ok) throw new Error(j.error || r.status);
      $('doc-overlay').src = j.overlay;
      $('doc-overlay').hidden = false;
      $('doc-lines-out').innerHTML = j.lines.map((l) => `
        <div class="rounded bg-light-surface-container-low p-gutter-sm flex flex-col gap-gutter-xs">
          <img src="${l.thumb}" alt="Line ${l.n}" class="max-h-[56px] w-auto self-start rounded bg-white">
          <p class="font-mono text-mono-md text-light-on-surface"><span class="text-light-on-surface-variant">${l.n}.</span> ${esc(l.text)}</p>
          ${j.postprocessed && l.raw !== l.text ? `<p class="font-mono text-mono-sm text-light-on-surface-variant">raw: ${esc(l.raw)}</p>` : ''}
        </div>`).join('');
      $('doc-text').textContent = j.text;
      $('doc-full').hidden = false;
      st.textContent = `${j.lines.length} line(s) · model ${j.model_ms} ms + post ${j.post_ms} ms. Wrong count? Set "Number of lines".`;
    } catch (err) { st.textContent = 'Error: ' + err.message; }
    finally { btn.disabled = false; }
  });

  $('doc-copy').addEventListener('click', () => {
    if (navigator.clipboard) navigator.clipboard.writeText($('doc-text').textContent).catch(() => {});
    $('doc-copy').textContent = 'Copied';
    setTimeout(() => { $('doc-copy').textContent = 'Copy text'; }, 1400);
  });
})();
