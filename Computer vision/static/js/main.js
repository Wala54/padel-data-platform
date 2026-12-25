/* ═══════════════════════════════════════════
   PADEL VISION – Frontend Logic
════════════════════════════════════════════ */

let selectedFile = null;
let currentJobId = null;
let pollInterval = null;

const config = {
  detect_players: true,
  detect_ball:    true,
  detect_court:   true,
  track_speed:    true,
  conf_threshold: 0.5,
  model_size:     'n',
};

/* ── File Handling ─────────────────────────── */
const dropZone   = document.getElementById('dropZone');
const fileInput  = document.getElementById('fileInput');
const filePreview= document.getElementById('filePreview');
const fileName   = document.getElementById('fileName');
const fileSize   = document.getElementById('fileSize');
const runBtn     = document.getElementById('runBtn');

dropZone.addEventListener('click', () => fileInput.click());
fileInput.addEventListener('change', e => setFile(e.target.files[0]));

dropZone.addEventListener('dragover', e => {
  e.preventDefault();
  dropZone.classList.add('dragover');
});
dropZone.addEventListener('dragleave', () => dropZone.classList.remove('dragover'));
dropZone.addEventListener('drop', e => {
  e.preventDefault();
  dropZone.classList.remove('dragover');
  const f = e.dataTransfer.files[0];
  if (f) setFile(f);
});

document.getElementById('removeFile').addEventListener('click', () => {
  selectedFile = null;
  fileInput.value = '';
  dropZone.style.display = 'flex';
  filePreview.style.display = 'none';
  runBtn.disabled = true;
});

function setFile(file) {
  const ext = file.name.split('.').pop().toLowerCase();
  if (!['mp4','avi','mov','mkv','webm'].includes(ext)) {
    alert('Unsupported file format. Use MP4, AVI, MOV, MKV, or WEBM.');
    return;
  }
  selectedFile = file;
  fileName.textContent = file.name;
  fileSize.textContent = formatBytes(file.size);
  dropZone.style.display  = 'none';
  filePreview.style.display = 'flex';
  runBtn.disabled = false;
}

function formatBytes(b) {
  if (b < 1024)       return b + ' B';
  if (b < 1048576)    return (b/1024).toFixed(1) + ' KB';
  if (b < 1073741824) return (b/1048576).toFixed(1) + ' MB';
  return (b/1073741824).toFixed(1) + ' GB';
}

/* ── Config Controls ───────────────────────── */
document.querySelectorAll('.toggle').forEach(toggle => {
  toggle.addEventListener('click', () => {
    toggle.classList.toggle('active');
    const key = toggle.dataset.key;
    config[key] = toggle.classList.contains('active');
  });
});

document.querySelectorAll('.pill').forEach(pill => {
  pill.addEventListener('click', () => {
    document.querySelectorAll('.pill').forEach(p => p.classList.remove('active'));
    pill.classList.add('active');
    config.model_size = pill.dataset.model;
  });
});

const confSlider = document.getElementById('confSlider');
const confVal    = document.getElementById('confVal');
confSlider.addEventListener('input', () => {
  const v = confSlider.value;
  confVal.textContent = v + '%';
  config.conf_threshold = v / 100;
});

/* ── Run Detection ─────────────────────────── */
runBtn.addEventListener('click', async () => {
  if (!selectedFile) return;

  runBtn.disabled = true;
  document.getElementById('runBtnText').textContent = '⏳ Uploading…';

  const formData = new FormData();
  formData.append('video', selectedFile);
  formData.append('detect_players',  config.detect_players);
  formData.append('detect_ball',     config.detect_ball);
  formData.append('detect_court',    config.detect_court);
  formData.append('track_speed',     config.track_speed);
  formData.append('conf_threshold',  config.conf_threshold);
  formData.append('model_size',      config.model_size);

  try {
    const res  = await fetch('/upload', { method: 'POST', body: formData });
    const data = await res.json();

    if (data.error) { alert('Upload error: ' + data.error); resetRunBtn(); return; }

    currentJobId = data.job_id;
    showProgressPanel(selectedFile.name, data.job_id);
    startPolling(data.job_id);

  } catch (err) {
    alert('Upload failed: ' + err.message);
    resetRunBtn();
  }
});

function resetRunBtn() {
  runBtn.disabled = false;
  document.getElementById('runBtnText').textContent = '▶ Run Detection';
}

/* ── Progress Panel ────────────────────────── */
function showProgressPanel(name, jobId) {
  const panel = document.getElementById('progressPanel');
  document.getElementById('progressFile').textContent  = name;
  document.getElementById('jobIdDisplay').textContent  = jobId;
  panel.style.display = 'block';
  panel.scrollIntoView({ behavior: 'smooth', block: 'start' });
  document.getElementById('resultsSection').style.display = 'none';
}

function startPolling(jobId) {
  clearInterval(pollInterval);
  const logTerminal = document.getElementById('logTerminal');
  let lastLogCount  = 0;

  pollInterval = setInterval(async () => {
    try {
      const res  = await fetch('/status/' + jobId);
      const data = await res.json();

      document.getElementById('progressBar').style.width = data.progress + '%';
      document.getElementById('progressPct').textContent = data.progress + '%';
      document.getElementById('progressStatus').textContent = statusLabel(data.status);

      const logs = data.log || [];
      if (logs.length > lastLogCount) {
        for (let i = lastLogCount; i < logs.length; i++) {
          const line = document.createElement('div');
          line.textContent = logs[i];
          logTerminal.appendChild(line);
        }
        logTerminal.scrollTop = logTerminal.scrollHeight;
        lastLogCount = logs.length;
      }

      if (data.status === 'done') {
        clearInterval(pollInterval);
        showResults(jobId, data);
        resetRunBtn();
        loadJobs();
      } else if (data.status === 'error') {
        clearInterval(pollInterval);
        document.getElementById('progressStatus').textContent = '❌ ' + (data.error || 'Error');
        resetRunBtn();
        loadJobs();
      }
    } catch (_) {}
  }, 1500);
}

function statusLabel(s) {
  return { queued: '⏳ Queued…', processing: '⚙ Processing…', done: '✅ Complete', error: '❌ Error' }[s] || s;
}

/* ── Results ───────────────────────────────── */
function showResults(jobId, data) {
  const section = document.getElementById('resultsSection');
  const stats   = data.stats || {};

  document.getElementById('resultVideo').src = '/outputs/' + data.output_video;
  document.getElementById('st-totalhits').textContent  = stats.total_hits    !== undefined ? stats.total_hits    : '—';
  document.getElementById('st-ballaccel').textContent  = stats.max_ball_accel !== undefined ? stats.max_ball_accel + ' km/h/s' : '—';

  // Per-player movement speed only
  const wrap = document.getElementById('playerSpeedsWrap');
  wrap.innerHTML = '';
  for (const [k, v] of Object.entries(stats.avg_player_speed || {})) {
    const row = document.createElement('div');
    row.className = 'stat-row';
    row.innerHTML = `<label>${k} avg move speed</label><span>${v} km/h</span>`;
    wrap.appendChild(row);
  }

  const dlBtn = document.getElementById('downloadBtn');
  dlBtn.href     = '/outputs/' + data.output_video;
  dlBtn.download = `padelvision_${jobId}.mp4`;

  // Heatmap download buttons
  const heatmapBtns = document.getElementById('heatmapBtns');
  heatmapBtns.innerHTML = '';
  (data.heatmap_files || []).forEach(fname => {
    const match = fname.match(/heatmap_(.+)\.png$/);
    const label = match
      ? (match[1] === 'all' ? '🗺 Heatmap — All Players' : `🎯 Heatmap — ${match[1].replace('player','Player ')}`)
      : fname;
    const a = document.createElement('a');
    a.href      = '/outputs/' + fname;
    a.download  = fname;
    a.className = 'btn-primary full';
    a.style.background = 'rgba(0,229,255,0.12)';
    a.style.color      = 'var(--accent)';
    a.style.border     = '1px solid var(--accent)';
    a.textContent = `⬇ ${label}`;
    heatmapBtns.appendChild(a);
  });

  section.style.display = 'block';
  section.scrollIntoView({ behavior: 'smooth', block: 'start' });
}

/* ── Jobs Table ────────────────────────────── */
async function loadJobs() {
  try {
    const res  = await fetch('/jobs');
    const jobs = await res.json();
    const tbody = document.getElementById('jobsBody');

    if (!jobs.length) {
      tbody.innerHTML = '<tr><td colspan="5" class="empty">No jobs yet.</td></tr>';
      return;
    }

    tbody.innerHTML = jobs.reverse().map(j => `
      <tr>
        <td><code style="font-size:0.75rem;color:var(--accent)">${j.id}</code></td>
        <td style="max-width:200px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap">${j.filename || '—'}</td>
        <td><span class="badge badge-${j.status}">${j.status?.toUpperCase()}</span></td>
        <td>
          <div style="background:var(--border);height:4px;border-radius:2px;width:120px;overflow:hidden">
            <div style="background:var(--accent);width:${j.progress||0}%;height:100%;transition:width .3s"></div>
          </div>
        </td>
        <td style="font-size:0.75rem;color:var(--muted)">${j.created ? new Date(j.created*1000).toLocaleTimeString() : '—'}</td>
      </tr>
    `).join('');
  } catch (_) {}
}

document.getElementById('refreshJobs').addEventListener('click', loadJobs);

loadJobs();

document.querySelectorAll('.nav-link[href^="#"]').forEach(link => {
  link.addEventListener('click', () => {
    document.querySelectorAll('.nav-link').forEach(l => l.classList.remove('active'));
    link.classList.add('active');
  });
});
