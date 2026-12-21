(function () {
  const $ = (id) => document.getElementById(id);
  const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const fmt = (v) => (v === null || v === undefined ? '—' : v.toFixed(4));
  let currentFile = null;
  let lastRows = [];

  const fileInput = $('file-input');
  fileInput.addEventListener('change', (e) => { currentFile = e.target.files[0] || null; });
  $('dropzone').addEventListener('drop', (e) => { if (e.dataTransfer.files[0]) currentFile = e.dataTransfer.files[0]; }, true);

  // Intercept the demo handlers (capture phase on document runs first)
  document.addEventListener('click', (e) => {
    const t = e.target;
    if (t.closest('#run-inference-btn')) { e.stopPropagation(); e.preventDefault(); runSingle(); }
    else if (t.closest('#run-batch-btn')) { e.stopPropagation(); runBatch(); }
    else if (t.closest('#reset-input-btn')) { currentFile = null; }
    else if (t.closest('.sample-preset-btn')) { e.stopPropagation(); }
  }, true);
  document.addEventListener('change', (e) => { if (e.target.id === 'limit-select') e.stopPropagation(); }, true);
  document.addEventListener('input', (e) => {
    if (e.target.id === 'batch-search-input') { e.stopPropagation(); renderTable(); }
  }, true);

  function cropCanvas() {
    return new Promise((res) => {
      const c = $('draw-canvas'), w = c.width, h = c.height;
      const d = c.getContext('2d').getImageData(0, 0, w, h).data;
      let x0 = w, y0 = h, x1 = -1, y1 = -1;
      for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
        if (d[(y * w + x) * 4] < 200) { if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y; }
      }
      if (x1 < 0) return res(null);
      const p = 12;
      x0 = Math.max(0, x0 - p); y0 = Math.max(0, y0 - p); x1 = Math.min(w - 1, x1 + p); y1 = Math.min(h - 1, y1 + p);
      const o = document.createElement('canvas');
      o.width = x1 - x0 + 1; o.height = y1 - y0 + 1;
      const ox = o.getContext('2d');
      ox.fillStyle = '#fff'; ox.fillRect(0, 0, o.width, o.height);
      ox.drawImage(c, x0, y0, o.width, o.height, 0, 0, o.width, o.height);
      o.toBlob(res, 'image/png');
    });
  }

  async function runSingle() {
    const st = $('input-status-text');
    const draw = $('tab-draw').getAttribute('aria-selected') === 'true';
    const blob = draw ? await cropCanvas() : currentFile;
    if (!blob) { st.textContent = draw ? 'Draw a sentence first' : 'Upload an image first'; return; }
    st.textContent = 'Running…';
    const fd = new FormData();
    fd.append('image', blob, 'input.png');
    fd.append('pp', $('pp-toggle').checked ? '1' : '0');
    try {
      const r = await fetch('/api/predict', { method: 'POST', body: fd });
      const j = await r.json();
      if (!r.ok) throw new Error(j.error || r.status);
      $('decoded-output-text').textContent = j.text;
      $('raw-output-text').textContent = j.postprocessed && j.raw !== j.text ? 'raw model output: ' + j.raw : '';
      const badge = $('inference-latency-badge');
      badge.querySelector('span').textContent = j.latency_ms + ' ms';
      badge.title = `model ${j.model_ms} ms + post-processing ${j.post_ms} ms`;
      $('ground-truth-input').dispatchEvent(new Event('input')); // refreshes counts + live CER/WER
      st.textContent = 'Done';
    } catch (err) { st.textContent = 'Error: ' + err.message; }
  }

  function renderTable() {
    const q = $('batch-search-input').value.trim().toLowerCase();
    const rows = lastRows.filter((r) => !q || r.file.toLowerCase().includes(q) || r.label.toLowerCase().includes(q) || r.pred.toLowerCase().includes(q) || r.raw.toLowerCase().includes(q));
    $('batch-visible-count').textContent = `Showing ${rows.length} of ${lastRows.length} worst rows (sorted by CER)`;
    $('batch-table-body').innerHTML = rows.map((r) => `
      <tr class="hover:bg-light-surface-container-low">
        <td class="px-gutter-md py-gutter-md font-mono text-mono-sm text-light-on-surface-variant whitespace-nowrap">${esc(r.file)}</td>
        <td class="px-gutter-md py-gutter-md font-body text-body-md text-light-on-surface">${esc(r.label)}</td>
        <td class="px-gutter-md py-gutter-md font-mono text-mono-sm text-light-on-surface">${esc(r.pred)}${r.raw !== r.pred ? `<div class="text-light-on-surface-variant">raw: ${esc(r.raw)}</div>` : ''}</td>
        <td class="px-gutter-md py-gutter-md font-mono text-mono-sm tabular-nums text-light-primary text-right">${r.cer.toFixed(4)}</td>
        <td class="px-gutter-md py-gutter-md font-mono text-mono-sm tabular-nums text-light-primary text-right">${r.wer.toFixed(4)}</td>
        <td class="px-gutter-md py-gutter-md text-right"><button type="button" data-file="${esc(r.file)}" data-label="${esc(r.label)}" class="inspect-live rounded-full bg-light-surface-container-high px-gutter-sm py-gutter-xs font-label text-label-sm">Inspect</button></td>
      </tr>`).join('');
  }

  $('batch-table-body').addEventListener('click', async (e) => {
    const b = e.target.closest('.inspect-live');
    if (!b) return;
    const res = await fetch('/api/image?name=' + encodeURIComponent(b.dataset.file));
    if (!res.ok) return;
    const blob = await res.blob();
    currentFile = new File([blob], b.dataset.file, { type: 'image/png' });
    $('upload-preview-img').src = URL.createObjectURL(blob);
    $('upload-empty').hidden = true;
    $('upload-preview-wrap').hidden = false;
    $('upload-file-meta').textContent = b.dataset.file;
    $('ground-truth-input').value = b.dataset.label;
    $('tab-single').click();
    $('tab-upload').click();
    runSingle();
  });

  async function runBatch() {
    const btn = $('run-batch-btn');
    const label = btn.querySelector('span:last-child');
    const old = label.textContent;
    btn.disabled = true; label.textContent = 'Evaluating…';
    try {
      const r = await fetch('/api/batch', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ split: $('split-select').value, limit: Number($('limit-select').value) }),
      });
      const j = await r.json();
      if (!r.ok) throw new Error(j.error || r.status);
      const o = j.overall;
      const useCer = j.pp_used ? o.pp_cer : o.raw_cer, useWer = j.pp_used ? o.pp_wer : o.raw_wer;
      $('avg-cer-metric').textContent = fmt(useCer);
      $('avg-wer-metric').textContent = fmt(useWer);
      $('samples-count-metric').textContent = `${o.n}` + (j.skipped ? ` (${j.skipped} skipped)` : '');
      $('avg-latency-metric').textContent = j.model_ms === null ? '—' : `${j.model_ms} ms` + (j.pp_used ? ` + ${j.post_ms}` : '');
      const row = (name, a) => `<tr><td class="py-1 pr-6">${name}</td><td class="pr-6 tabular-nums">${a.n}</td>
        <td class="pr-6 tabular-nums">${fmt(a.raw_cer)}</td><td class="pr-6 tabular-nums">${fmt(a.raw_wer)}</td>
        ${j.pp_used ? `<td class="pr-6 tabular-nums">${fmt(a.pp_cer)}</td><td class="pr-6 tabular-nums">${fmt(a.pp_wer)}</td>
        <td class="tabular-nums">${a.changed} (+${a.improved} / −${a.worsened})</td>` : ''}</tr>`;
      const warn = j.warnings.map((w) => `<p class="font-label text-label-md text-light-error mb-1">${esc(w)}</p>`).join('');
      $('batch-breakdown').innerHTML = `
        <p class="font-label text-label-md ${j.split === 'val' ? 'text-light-secondary' : 'text-light-error'} mb-2">${esc(j.split_label)}</p>${warn}
        <div class="overflow-x-auto"><table class="font-mono text-mono-sm text-light-on-surface"><thead><tr class="text-light-on-surface-variant text-left">
          <th class="pr-6">Subset</th><th class="pr-6">Rows</th><th class="pr-6">Raw CER</th><th class="pr-6">Raw WER</th>
          ${j.pp_used ? '<th class="pr-6">+PP CER</th><th class="pr-6">+PP WER</th><th>Rows changed (better / worse)</th>' : ''}</tr></thead>
        <tbody>${row('All rows', j.overall)}${row('Numeric-only labels', j.numeric)}${row('No digits', j.no_digits)}</tbody></table></div>
        <p class="font-body text-body-sm text-light-on-surface-variant mt-2">Top cards show ${j.pp_used ? 'post-processed' : 'raw'} scores. Full per-row results saved to eval_results.csv</p>`;
      lastRows = j.rows;
      renderTable();
    } catch (err) {
      $('batch-breakdown').textContent = 'Error: ' + err.message;
    } finally { btn.disabled = false; label.textContent = old; }
  }

  async function init() {
    // Clear demo data
    $('ground-truth-input').value = '';
    $('decoded-output-text').textContent = '';
    $('inference-latency-badge').querySelector('span').textContent = '—';
    $('ground-truth-input').dispatchEvent(new Event('input'));
    ['avg-cer-metric', 'avg-wer-metric', 'samples-count-metric', 'avg-latency-metric'].forEach((id) => { $(id).textContent = '—'; });
    $('batch-table-body').innerHTML = '';
    $('batch-visible-count').textContent = 'Run an evaluation to see results';
    const presets = document.querySelector('.sample-preset-btn');
    if (presets) presets.parentElement.parentElement.hidden = true;

    // Raw-output line + post-processing toggle
    const raw = document.createElement('p');
    raw.id = 'raw-output-text';
    raw.className = 'font-mono text-mono-sm text-light-on-surface-variant';
    $('decoded-output-text').insertAdjacentElement('afterend', raw);
    const tog = document.createElement('label');
    tog.className = 'inline-flex items-center gap-gutter-sm font-label text-label-md text-light-on-surface-variant mr-auto';
    tog.innerHTML = '<input id="pp-toggle" type="checkbox" checked class="rounded"> Post-processing';
    $('copy-output-btn').insertAdjacentElement('beforebegin', tog);
    $('copy-output-btn').parentElement.classList.add('w-full');

    // Batch controls
    const limit = $('limit-select');
    limit.innerHTML = '<option value="50">50 rows</option><option value="200" selected>200 rows</option><option value="500">500 rows</option><option value="0">All rows (slow)</option>';
    const split = document.createElement('select');
    split.id = 'split-select';
    split.className = limit.className;
    split.innerHTML = '<option value="val">Held-out (val.csv)</option><option value="all">All rows (includes training)</option>';
    limit.insertAdjacentElement('beforebegin', split);
    const box = document.createElement('div');
    box.id = 'batch-breakdown';
    box.className = 'rounded-md bg-light-surface-container-lowest p-gutter-lg shadow-[0_2px_12px_rgba(28,28,25,0.05)]';
    $('avg-cer-metric').closest('.grid').insertAdjacentElement('afterend', box);
    $('avg-cer-metric').closest('article').querySelector('p').textContent = 'Mean CER (deployed pipeline)';
    $('avg-wer-metric').closest('article').querySelector('p').textContent = 'Mean WER (deployed pipeline)';

    try {
      const s = await (await fetch('/api/status')).json();
      document.querySelector('[data-component-id="badge-status"] span').textContent = 'model.onnx ready';
      document.querySelector('header p.font-mono').textContent = 'ImageToWordModel · ' + s.model_dir + (s.pp_enabled ? ' · +postprocess' : '');
      if (!s.pp_enabled) { $('pp-toggle').checked = false; $('pp-toggle').disabled = true; }
      if (!s.has_val) {
        split.value = 'all';
        split.querySelector('option[value="val"]').disabled = true;
        box.textContent = 'No val.csv in the model folder yet, so only the training-contaminated "All rows" evaluation is available.';
      }
    } catch (e) {
      document.querySelector('[data-component-id="badge-status"] span').textContent = 'server offline';
    }
  }
  init();
})();