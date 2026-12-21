const statusEl = document.querySelector('#status');
const warningEl = document.querySelector('#model-warning');
const input = document.querySelector('#file-input');
const dropZone = document.querySelector('#drop-zone');
const preview = document.querySelector('#preview');
const emptyState = document.querySelector('#empty-state');
const verdict = document.querySelector('#verdict');
const chooseButton = document.querySelector('#choose-button');
const cameraButton = document.querySelector('#camera-button');
const cameraView = document.querySelector('#camera-view');
const video = document.querySelector('#camera-video');
let previewUrl = null;
let cameraStream = null;
let metricsLoaded = false;
let metricData = null;
let chartMode = 'loss';

function setStatus(text, state) {
  statusEl.className = `status ${state}`;
  statusEl.lastElementChild.textContent = text;
}

async function checkHealth() {
  try {
    const response = await fetch('/api/health');
    const health = await response.json();
    if (health.model_ready) setStatus('Sẵn sàng', 'ready');
    else {
      setStatus('Thiếu model', 'missing');
      warningEl.hidden = false;
    }
  } catch {
    setStatus('Không kết nối', 'missing');
  }
}

function setPreview(blob) {
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = URL.createObjectURL(blob);
  preview.src = previewUrl;
  preview.hidden = false;
  emptyState.hidden = true;
}

function showEmpty(message = 'Chưa có ảnh') {
  verdict.replaceChildren();
  const empty = document.createElement('div');
  empty.className = 'verdict-empty';
  const kicker = document.createElement('span');
  kicker.className = 'verdict-kicker';
  kicker.textContent = 'KẾT QUẢ';
  const title = document.createElement('h1');
  title.textContent = message;
  const detail = document.createElement('p');
  detail.textContent = 'Chọn một hình ảnh để bắt đầu phân loại.';
  empty.append(kicker, title, detail);
  verdict.append(empty);
}

function renderResult(data) {
  const card = document.createElement('div');
  card.className = `result-card${data.label === 'R' ? ' recyclable' : ''}${data.low_confidence ? ' low-confidence' : ''}`;
  const kicker = document.createElement('span');
  kicker.className = 'verdict-kicker';
  kicker.textContent = 'KẾT QUẢ';
  const title = document.createElement('h1');
  title.className = 'result-title';
  title.textContent = data.class_name;
  const confidence = document.createElement('p');
  confidence.className = 'result-confidence';
  confidence.textContent = `${(data.confidence * 100).toFixed(1)}%`;
  const rows = document.createElement('div');
  rows.className = 'confidence-rows';
  for (const [label, name, cls] of [['R', 'Tái chế', 'recyclable'], ['O', 'Hữu cơ', 'organic']]) {
    const row = document.createElement('div');
    const meta = document.createElement('div');
    meta.className = 'confidence-label';
    const text = document.createElement('span');
    text.textContent = name;
    const pct = document.createElement('span');
    pct.textContent = `${(data.probs[label] * 100).toFixed(1)}%`;
    const track = document.createElement('div');
    track.className = 'track';
    track.setAttribute('role', 'meter');
    track.setAttribute('aria-label', `${name} xác suất`);
    track.setAttribute('aria-valuemin', '0');
    track.setAttribute('aria-valuemax', '100');
    track.setAttribute('aria-valuenow', String((data.probs[label] * 100).toFixed(1)));
    const fill = document.createElement('div');
    fill.className = `fill ${cls}`;
    fill.style.width = `${Math.max(0, Math.min(100, data.probs[label] * 100))}%`;
    track.append(fill);
    meta.append(text, pct);
    row.append(meta, track);
    rows.append(row);
  }
  card.append(kicker, title, confidence, rows);
  if (data.low_confidence) {
    const note = document.createElement('span');
    note.className = 'low-note';
    note.textContent = 'Độ tin cậy thấp';
    card.append(note);
  }
  const latency = document.createElement('p');
  latency.className = 'result-meta';
  latency.textContent = `Thời gian suy luận ${data.latency_ms} ms`;
  card.append(latency);
  verdict.replaceChildren(card);
}

async function classifyBlob(blob) {
  if (!blob || !blob.type.startsWith('image/')) {
    showError('Tệp này không phải ảnh hợp lệ.');
    return;
  }
  setPreview(blob);
  preview.classList.add('loading');
  chooseButton.disabled = true;
  cameraButton.disabled = true;
  showEmpty('Đang phân loại…');
  try {
    const response = await fetch('/api/predict', { method: 'POST', body: blob });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || 'Không thể phân loại ảnh.');
    renderResult(data);
  } catch (error) {
    showError(error.message || 'Không kết nối được với server.');
  } finally {
    preview.classList.remove('loading');
    chooseButton.disabled = false;
    cameraButton.disabled = false;
  }
}

function showError(message) {
  const card = document.createElement('div');
  card.className = 'verdict-empty';
  const kicker = document.createElement('span');
  kicker.className = 'verdict-kicker';
  kicker.textContent = 'CÓ LỖI';
  const title = document.createElement('h1');
  title.textContent = 'Chưa phân loại được';
  const detail = document.createElement('p');
  detail.className = 'error-note';
  detail.textContent = message;
  card.append(kicker, title, detail);
  verdict.replaceChildren(card);
}

chooseButton.addEventListener('click', () => input.click());
dropZone.addEventListener('click', event => {
  if (event.target === dropZone || event.target === emptyState || emptyState.contains(event.target)) input.click();
});
dropZone.addEventListener('keydown', event => {
  if (event.key === 'Enter' || event.key === ' ') { event.preventDefault(); input.click(); }
});
input.addEventListener('change', () => {
  if (input.files?.[0]) classifyBlob(input.files[0]);
  input.value = '';
});
dropZone.addEventListener('dragover', event => { event.preventDefault(); dropZone.classList.add('dragging'); });
dropZone.addEventListener('dragleave', () => dropZone.classList.remove('dragging'));
dropZone.addEventListener('drop', event => {
  event.preventDefault();
  dropZone.classList.remove('dragging');
  const file = event.dataTransfer?.files?.[0];
  if (file) classifyBlob(file);
});
window.addEventListener('paste', event => {
  const item = [...(event.clipboardData?.items || [])].find(entry => entry.type.startsWith('image/'));
  if (item) classifyBlob(item.getAsFile());
});

async function closeCamera() {
  cameraStream?.getTracks().forEach(track => track.stop());
  cameraStream = null;
  video.srcObject = null;
  cameraView.hidden = true;
}

if (!navigator.mediaDevices?.getUserMedia) cameraButton.hidden = true;
cameraButton.addEventListener('click', async () => {
  try {
    cameraStream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'environment' }, audio: false });
    video.srcObject = cameraStream;
    cameraView.hidden = false;
    emptyState.hidden = true;
  } catch {
    showError('Không mở được camera. Hãy kiểm tra quyền truy cập camera của trình duyệt.');
  }
});
document.querySelector('#close-camera').addEventListener('click', closeCamera);
document.querySelector('#capture-button').addEventListener('click', async () => {
  if (!video.videoWidth) return;
  const canvas = document.createElement('canvas');
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  canvas.getContext('2d').drawImage(video, 0, 0);
  const blob = await new Promise(resolve => canvas.toBlob(resolve, 'image/jpeg', .92));
  await closeCamera();
  if (blob) await classifyBlob(blob);
});
window.addEventListener('pagehide', () => {
  cameraStream?.getTracks().forEach(track => track.stop());
  if (previewUrl) URL.revokeObjectURL(previewUrl);
});

const dialog = document.querySelector('#metrics-dialog');
document.querySelector('#metrics-button').addEventListener('click', async () => {
  dialog.showModal();
  if (metricsLoaded) return;
  try {
    const response = await fetch('/metrics.json');
    if (!response.ok) throw new Error();
    metricData = await response.json();
    metricsLoaded = true;
    renderMetrics();
  } catch {
    document.querySelector('#metrics-content').textContent = 'Không tải được số liệu huấn luyện.';
  }
});
document.querySelector('#dialog-close').addEventListener('click', () => dialog.close());

function renderMetrics() {
  const root = document.querySelector('#metrics-content');
  root.replaceChildren();
  const summary = document.createElement('div');
  summary.className = 'metric-summary';
  for (const [label, value] of [
    ['Test accuracy', `${metricData.test_acc.toFixed(2)}%`],
    ['Macro F1', `${metricData.macro_f1.toFixed(2)}%`],
    ['Best validation', `${metricData.best_val_acc.toFixed(2)}% · epoch ${metricData.best_epoch}`],
    ['Tham số', metricData.params.toLocaleString('vi-VN')],
  ]) {
    const chip = document.createElement('span');
    chip.className = 'metric-chip';
    chip.textContent = `${label}: ${value}`;
    summary.append(chip);
  }
  const controls = document.createElement('div');
  controls.className = 'chart-controls';
  for (const [mode, label] of [['loss', 'Loss'], ['accuracy', 'Accuracy']]) {
    const button = document.createElement('button');
    button.type = 'button'; button.textContent = label;
    button.setAttribute('aria-pressed', String(chartMode === mode));
    button.addEventListener('click', () => { chartMode = mode; renderMetrics(); });
    controls.append(button);
  }
  const chart = document.createElement('div');
  chart.className = 'chart-wrap';
  chart.append(renderChart());
  const matrixTitle = document.createElement('h3');
  matrixTitle.textContent = 'Ma trận nhầm lẫn · thực tế × dự đoán';
  const table = document.createElement('table');
  table.className = 'matrix';
  table.innerHTML = `<thead><tr><th></th><th>O · Hữu cơ</th><th>R · Tái chế</th></tr></thead>
    <tbody><tr><th>O · Hữu cơ</th><td>${metricData.confusion_matrix[0][0].toLocaleString('vi-VN')}</td><td>${metricData.confusion_matrix[0][1]}</td></tr>
    <tr><th>R · Tái chế</th><td>${metricData.confusion_matrix[1][0]}</td><td>${metricData.confusion_matrix[1][1]}</td></tr></tbody>`;
  const note = document.createElement('p');
  note.className = 'metric-footnote';
  note.textContent = `Độ trễ Kaggle: ${metricData.kaggle_ms.toFixed(2)} ms/ảnh.`;
  root.append(summary, controls, chart, matrixTitle, table, note);
}

function renderChart() {
  const ns = 'http://www.w3.org/2000/svg';
  const svg = document.createElementNS(ns, 'svg');
  svg.setAttribute('viewBox', '0 0 640 270');
  const epochs = metricData.epochs;
  const left = 48, right = 620, top = 20, bottom = 225;
  const keys = chartMode === 'loss' ? ['train_loss', 'val_loss'] : ['train_acc', 'val_acc'];
  const values = epochs.flatMap(row => keys.map(key => row[key]));
  const min = Math.min(...values), max = Math.max(...values);
  const pad = (max - min || 1) * .12;
  const lo = chartMode === 'loss' ? Math.max(0, min - pad) : Math.max(0, min - pad);
  const hi = max + pad;
  for (let i = 0; i < 4; i++) {
    const y = top + (bottom - top) * i / 3;
    const line = document.createElementNS(ns, 'line');
    line.setAttribute('x1', left); line.setAttribute('x2', right); line.setAttribute('y1', y); line.setAttribute('y2', y);
    line.setAttribute('stroke', '#dfe4df'); svg.append(line);
  }
  const colors = ['#2f6f44', '#1d5e96'];
  const bestX = left + (right - left) * (metricData.best_epoch - 1) / Math.max(epochs.length - 1, 1);
  const bestLine = document.createElementNS(ns, 'line');
  bestLine.setAttribute('x1', bestX); bestLine.setAttribute('x2', bestX);
  bestLine.setAttribute('y1', top); bestLine.setAttribute('y2', bottom);
  bestLine.setAttribute('stroke', '#a86414'); bestLine.setAttribute('stroke-dasharray', '4 4');
  const bestTitle = document.createElementNS(ns, 'title');
  bestTitle.textContent = `Epoch tốt nhất: ${metricData.best_epoch}`;
  bestLine.append(bestTitle); svg.append(bestLine);
  keys.forEach((key, index) => {
    const points = epochs.map((row, i) => {
      const x = left + (right - left) * i / Math.max(epochs.length - 1, 1);
      const y = bottom - (row[key] - lo) / (hi - lo || 1) * (bottom - top);
      return { x, y, value: row[key], epoch: row.epoch };
    });
    const poly = document.createElementNS(ns, 'polyline');
    poly.setAttribute('points', points.map(p => `${p.x},${p.y}`).join(' '));
    poly.setAttribute('fill', 'none'); poly.setAttribute('stroke', colors[index]); poly.setAttribute('stroke-width', '2.5');
    svg.append(poly);
    points.forEach(point => {
      const circle = document.createElementNS(ns, 'circle');
      circle.setAttribute('cx', point.x); circle.setAttribute('cy', point.y); circle.setAttribute('r', '3');
      circle.setAttribute('fill', colors[index]);
      const title = document.createElementNS(ns, 'title');
      title.textContent = `Epoch ${point.epoch} · ${key}: ${point.value.toFixed(4)}`;
      circle.append(title); svg.append(circle);
    });
  });
  const labels = [['Train', colors[0]], ['Validation', colors[1]]];
  labels.forEach(([text, color], i) => {
    const y = 252, x = 50 + i * 130;
    const line = document.createElementNS(ns, 'line');
    line.setAttribute('x1', x); line.setAttribute('x2', x + 22); line.setAttribute('y1', y); line.setAttribute('y2', y); line.setAttribute('stroke', color); line.setAttribute('stroke-width', '3');
    const label = document.createElementNS(ns, 'text');
    label.setAttribute('x', x + 29); label.setAttribute('y', y + 4); label.setAttribute('fill', '#52605a'); label.setAttribute('font-size', '11'); label.textContent = text;
    svg.append(line, label);
  });
  return svg;
}

checkHealth();
