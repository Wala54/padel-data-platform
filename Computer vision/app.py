"""
Padel Video Detection Platform
Flask backend with YOLOv8 detection pipeline
"""

import os
import uuid
import time
import json
import threading
from pathlib import Path
from flask import Flask, render_template, request, jsonify, send_from_directory
from werkzeug.utils import secure_filename
import mlflow

app = Flask(__name__)
app.config['SECRET_KEY']          = 'padel-detection-secret'
app.config['UPLOAD_FOLDER']       = 'uploads'
app.config['OUTPUT_FOLDER']       = 'outputs'
app.config['MAX_CONTENT_LENGTH']  = 500 * 1024 * 1024  # 500 MB

ALLOWED_EXTENSIONS = {'mp4', 'avi', 'mov', 'mkv', 'webm'}

# MLflow config : toujours utiliser le backend local SQLite
# (évite le blocage sur les retries HTTP si mlflow ui est arrêté)
MLFLOW_URI = os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{os.path.abspath('mlflow.db')}")
mlflow.set_tracking_uri(MLFLOW_URI)
try:
    mlflow.set_experiment("padel_detection_yolo")
except Exception as e:
    print(f"[MLflow] set_experiment warning: {e}")

# In-memory job tracker
jobs = {}


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


# ── TRACE : pipeline de détection dans le thread background ───────────────────
@mlflow.trace
def run_detection(job_id, video_path, config):
    """Run detection pipeline in background thread."""
    try:
        jobs[job_id]['status']   = 'processing'
        jobs[job_id]['progress'] = 5
        jobs[job_id]['log']      = ['🎬 Video loaded successfully']

        from detection import PadelDetector
        detector = PadelDetector(config)

        jobs[job_id]['progress'] = 15
        jobs[job_id]['log'].append('🤖 ML model initialized (YOLOv8)')

        output_path = os.path.join(app.config['OUTPUT_FOLDER'], f"{job_id}_output.mp4")
        stats_path  = os.path.join(app.config['OUTPUT_FOLDER'], f"{job_id}_stats.json")

        def progress_cb(pct, msg):
            jobs[job_id]['progress'] = 15 + int(pct * 0.80)
            jobs[job_id]['log'].append(msg)

        stats = detector.process_video(video_path, output_path, progress_cb)

        # Sauvegarde stats
        with open(stats_path, 'w') as f:
            json.dump(stats, f, indent=2)

        jobs[job_id].update({
            'status':        'done',
            'progress':      100,
            'output_video':  f"{job_id}_output.mp4",
            'heatmap_files': stats.get('heatmap_files', []),
            'stats':         stats,
        })
        jobs[job_id]['log'].append('✅ Detection complete!')

    except Exception as e:
        jobs[job_id].update({
            'status':   'error',
            'error':    str(e),
            'progress': 0,
        })
        jobs[job_id]['log'].append(f'❌ Error: {e}')


# ─── Routes ───────────────────────────────────────────────────────────────────

@app.route('/')
def index():
    return render_template('index.html')


# ── TRACE : upload vidéo ──────────────────────────────────────────────────────
@app.route('/upload', methods=['POST'])
@mlflow.trace
def upload():
    if 'video' not in request.files:
        return jsonify({'error': 'No video file'}), 400

    file = request.files['video']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400

    if not allowed_file(file.filename):
        return jsonify({'error': 'File type not allowed'}), 400

    job_id   = str(uuid.uuid4())[:8]
    filename = secure_filename(f"{job_id}_{file.filename}")
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(filepath)

    config = {
        'detect_players': request.form.get('detect_players', 'true') == 'true',
        'detect_ball':    request.form.get('detect_ball',    'true') == 'true',
        'detect_court':   request.form.get('detect_court',   'true') == 'true',
        'track_speed':    request.form.get('track_speed',    'true') == 'true',
        'conf_threshold': float(request.form.get('conf_threshold', 0.5)),
        'model_size':     request.form.get('model_size', 'n'),
        'mlflow_uri':     MLFLOW_URI,
    }

    # Log l'upload dans MLflow
    with mlflow.start_run(run_name=f"upload_{job_id}", nested=True):
        mlflow.log_param("job_id",        job_id)
        mlflow.log_param("filename",      file.filename)
        mlflow.log_param("model_size",    config['model_size'])
        mlflow.log_param("conf_threshold",config['conf_threshold'])

    jobs[job_id] = {
        'status':   'queued',
        'progress': 0,
        'filename': file.filename,
        'log':      ['📁 File uploaded'],
        'config':   config,
        'created':  time.time(),
    }

    thread = threading.Thread(target=run_detection, args=(job_id, filepath, config))
    thread.daemon = True
    thread.start()

    return jsonify({'job_id': job_id})


@app.route('/status/<job_id>')
def status(job_id):
    job = jobs.get(job_id)
    if not job:
        return jsonify({'error': 'Job not found'}), 404
    return jsonify(job)


@app.route('/outputs/<filename>')
def serve_output(filename):
    return send_from_directory(app.config['OUTPUT_FOLDER'], filename)


# ── TRACE : liste des jobs ────────────────────────────────────────────────────
@app.route('/jobs')
@mlflow.trace
def list_jobs():
    return jsonify([
        {
            'id':       jid,
            'filename': j.get('filename'),
            'status':   j.get('status'),
            'progress': j.get('progress'),
            'created':  j.get('created'),
        }
        for jid, j in jobs.items()
    ])


if __name__ == '__main__':
    os.makedirs('uploads', exist_ok=True)
    os.makedirs('outputs', exist_ok=True)
    print(f"[App] MLflow tracking URI: {MLFLOW_URI}")
    print("[App] Flask démarré sur http://127.0.0.1:5001")
    # use_reloader=False évite le double-process sur Windows (conflit de port)
    app.run(debug=True, port=5001, use_reloader=False)
