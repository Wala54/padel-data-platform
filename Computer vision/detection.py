import mlflow
import time
import cv2
import numpy as np
import math
import os
import json
from collections import defaultdict, deque
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("PadelDetection")


# ─── Utils ────────────────────────────────────────────────────────────────────

def iou(a, b):
    xA = max(a[0], b[0]);  yA = max(a[1], b[1])
    xB = min(a[2], b[2]);  yB = min(a[3], b[3])
    inter = max(0, xB - xA) * max(0, yB - yA)
    aA = max(1, (a[2]-a[0])*(a[3]-a[1]))
    aB = max(1, (b[2]-b[0])*(b[3]-b[1]))
    return inter / (aA + aB - inter)

def pdist(a, b):
    return math.hypot(a[0]-b[0], a[1]-b[1])


# ─── Player Tracker (script 2 — identique) ───────────────────────────────────

class PlayerTracker:
    MAX_PLAYERS   = 4
    IOU_THRESHOLD = 0.25
    MAX_MISSING   = 45

    def __init__(self):
        self.tracks = {}
        self.colors = {1:(0,100,255), 2:(0,200,80), 3:(255,60,0), 4:(180,0,220)}

    def update(self, raw_boxes):
        matched_t = set(); matched_d = set(); assignments = {}
        for di, db in enumerate(raw_boxes):
            best = self.IOU_THRESHOLD; bt = None
            for tid, t in self.tracks.items():
                if tid in matched_t: continue
                s = iou(db, t['bbox'])
                if s > best: best = s; bt = tid
            if bt is not None:
                assignments[bt] = db; matched_t.add(bt); matched_d.add(di)
        for tid, bbox in assignments.items():
            self.tracks[tid]['bbox'] = bbox; self.tracks[tid]['missing'] = 0
        for tid in list(self.tracks):
            if tid not in matched_t: self.tracks[tid]['missing'] += 1
        self.tracks = {tid: t for tid, t in self.tracks.items() if t['missing'] <= self.MAX_MISSING}
        for di, db in enumerate(raw_boxes):
            if di in matched_d: continue
            if len(self.tracks) >= self.MAX_PLAYERS: continue
            used = set(self.tracks.keys())
            nid  = next((i for i in range(1, self.MAX_PLAYERS+1) if i not in used), None)
            if nid is None: continue
            self.tracks[nid] = {'bbox': db, 'missing': 0, 'color': self.colors.get(nid, (200,200,200))}
        return [{'id': tid, 'bbox': t['bbox'], 'color': t['color']}
                for tid, t in self.tracks.items() if t['missing'] == 0]


# ─── Ball Physics Tracker (script 2 — identique) ─────────────────────────────

class BallPhysicsTracker:
    MIN_R         = 3
    MAX_R         = 40
    TRAIL         = 90
    SMOOTH_WIN    = 5
    HIT_SPIKE     = 1.8
    HIT_MIN_SPEED = 20.0
    HIT_COOLDOWN  = 9
    PLAYER_DIST   = 150

    def __init__(self, fps=30, W=1280, H=720):
        self.fps    = fps
        self.px_to_m = 10.0 / (W * 0.70)
        self.trail        = deque(maxlen=self.TRAIL)
        self.last_pos     = None
        self.missing      = 0
        self.vel_buf      = deque(maxlen=self.SMOOTH_WIN)
        self.prev_smooth  = 0.0
        self.current_speed = 0.0
        self.current_accel = 0.0
        self.hit_cooldown = 0
        self.hit_log      = []
        self.speed_log    = []

    def set_calibration(self, W, H):
        self.px_to_m = 10.0 / (W * 0.70)

    def _px_to_kmh(self, px_per_frame):
        return px_per_frame * self.px_to_m * self.fps * 3.6

    def update(self, raw_balls, frame_idx, tracks):
        valid = []
        for (x1, y1, x2, y2) in raw_balls:
            w = x2-x1; h = y2-y1; r = (w+h)/4
            if self.MIN_R <= r <= self.MAX_R and 0.3 <= w/max(h,1) <= 3.0:
                valid.append(((x1+x2)//2, (y1+y2)//2, r))

        if not valid:
            self.missing += 1
            if self.missing < 10 and self.last_pos:
                self.trail.append(self.last_pos)
                return self.last_pos
            return None

        self.missing = 0
        if self.last_pos:
            cx, cy, _ = min(valid, key=lambda p: pdist((p[0],p[1]), self.last_pos))
        else:
            cx, cy, _ = valid[0]

        if self.last_pos:
            cx = int(cx*0.6 + self.last_pos[0]*0.4)
            cy = int(cy*0.6 + self.last_pos[1]*0.4)

        if self.last_pos:
            disp_px = pdist((cx,cy), self.last_pos)
            spd_kmh = min(self._px_to_kmh(disp_px), 250.0)
            self.vel_buf.append(spd_kmh)
            smooth = sum(self.vel_buf) / len(self.vel_buf)
            accel  = max(-500.0, min(500.0, (smooth - self.prev_smooth) * self.fps))
            self.current_speed = round(smooth, 1)
            self.current_accel = round(accel, 1)
            if smooth > 0:
                self.speed_log.append(smooth)

            if self.hit_cooldown <= 0:
                spike = smooth / max(self.prev_smooth, 1.0)
                if spike >= self.HIT_SPIKE and smooth >= self.HIT_MIN_SPEED:
                    nearest_pid = None; nearest_dist = self.PLAYER_DIST
                    for t in tracks:
                        bx1, by1, bx2, by2 = t['bbox']
                        pcx = (bx1+bx2)//2; pcy = (by1+by2)//2
                        d = pdist((cx,cy),(pcx,pcy))
                        if d < nearest_dist: nearest_dist = d; nearest_pid = t['id']
                    if nearest_pid is not None:
                        self.hit_log.append({
                            'hit_num':     len(self.hit_log)+1,
                            'frame':       frame_idx,
                            'player_id':   nearest_pid,
                            'speed_kmh':   round(smooth, 1),
                            'accel_kmh_s': round(accel, 1),
                            'pos':         (cx, cy),
                        })
                        self.hit_cooldown = self.HIT_COOLDOWN
            self.prev_smooth = smooth
        else:
            self.current_speed = 0.0
            self.current_accel = 0.0

        if self.hit_cooldown > 0:
            self.hit_cooldown -= 1

        self.last_pos = (cx, cy)
        self.trail.append((cx, cy))
        return (cx, cy)


# ─── Heatmap Generator (script 2 — identique) ────────────────────────────────

class HeatmapGenerator:
    COLORS = {1:(0,100,255), 2:(0,200,80), 3:(255,60,0), 4:(180,0,220)}

    def generate(self, heatmap_data, W, H, output_dir, job_id):
        by_player = defaultdict(list)
        for pt in heatmap_data:
            by_player[pt['pid']].append((pt['x'], pt['y']))
        paths = []
        combined = self._make_combined(by_player, W, H)
        combined_path = os.path.join(output_dir, f'{job_id}_heatmap_all.png')
        cv2.imwrite(combined_path, combined)
        paths.append(combined_path)
        for pid, pts in by_player.items():
            img  = self._make_single(pts, W, H, self.COLORS.get(pid,(200,200,200)), pid)
            path = os.path.join(output_dir, f'{job_id}_heatmap_player{pid}.png')
            cv2.imwrite(path, img)
            paths.append(path)
        return paths

    def _make_combined(self, by_player, W, H):
        scale = 0.5; sw, sh = int(W*scale), int(H*scale)
        canvas = np.zeros((sh, sw, 3), dtype=np.uint8)
        for pid, pts in by_player.items():
            heat  = np.zeros((sh, sw), dtype=np.float32)
            color = self.COLORS.get(pid, (200,200,200))
            for (x,y) in pts:
                xi,yi = int(x*scale), int(y*scale)
                if 0<=xi<sw and 0<=yi<sh: heat[yi,xi] += 1
            heat = cv2.GaussianBlur(heat, (31,31), 15)
            if heat.max() > 0: heat /= heat.max()
            color_layer = np.zeros((sh,sw,3), dtype=np.float32)
            for c in range(3): color_layer[:,:,c] = heat * color[2-c]
            canvas = np.clip(canvas.astype(np.float32) + color_layer, 0, 255).astype(np.uint8)
        self._draw_court(canvas, sw, sh)
        self._add_legend(canvas, by_player)
        return canvas

    def _make_single(self, pts, W, H, color, pid):
        scale = 0.5; sw, sh = int(W*scale), int(H*scale)
        heat  = np.zeros((sh,sw), dtype=np.float32)
        for (x,y) in pts:
            xi,yi = int(x*scale), int(y*scale)
            if 0<=xi<sw and 0<=yi<sh: heat[yi,xi] += 1
        heat = cv2.GaussianBlur(heat, (41,41), 20)
        if heat.max() > 0: heat /= heat.max()
        canvas  = np.zeros((sh,sw,3), dtype=np.uint8)
        self._draw_court(canvas, sw, sh)
        heat_u8 = (heat*255).astype(np.uint8)
        colored = cv2.applyColorMap(heat_u8, cv2.COLORMAP_JET)
        mask    = (heat>0.05).astype(np.uint8)[:,:,np.newaxis]
        blended = cv2.addWeighted(canvas, 0.3, colored, 0.7, 0)
        canvas  = canvas*(1-mask) + blended*mask
        cv2.putText(canvas, f'Player {pid} Heatmap ({len(pts)} positions)',
                    (12,24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color[::-1], 2)
        return canvas.astype(np.uint8)

    def _draw_court(self, img, w, h):
        pts = np.array([
            [int(w*0.12),int(h*0.82)], [int(w*0.88),int(h*0.82)],
            [int(w*0.78),int(h*0.20)], [int(w*0.22),int(h*0.20)],
        ], dtype=np.int32)
        cv2.polylines(img, [pts], True, (60,120,60), 1)
        net_y = int(h*0.51)
        cv2.line(img, (int(w*0.12),net_y), (int(w*0.88),net_y), (80,120,60), 1)

    def _add_legend(self, img, by_player):
        x, y = 12, img.shape[0]-12-len(by_player)*22
        for pid, pts in sorted(by_player.items()):
            color = self.COLORS.get(pid, (200,200,200))
            cv2.rectangle(img, (x,y), (x+14,y+14), color[::-1], -1)
            cv2.putText(img, f'Player {pid} ({len(pts)} pts)',
                        (x+20,y+12), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200,200,200), 1)
            y += 22


# ─── MLflow traces (script 1 — identique) ────────────────────────────────────

@mlflow.trace
def trace_open_video(input_path):
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open: {input_path}")
    fps   = cap.get(cv2.CAP_PROP_FPS) or 30
    W     = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H     = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    return cap, fps, W, H, total


@mlflow.trace
def trace_generate_heatmaps(heatmap_data, W, H, out_dir, job_id):
    return HeatmapGenerator().generate(heatmap_data, W, H, out_dir, job_id)


@mlflow.trace
def trace_finalize_stats(ball_tracker, speed_history, fps=30, total_frames=0):
    hl = ball_tracker.hit_log
    stats_out = {}
    stats_out['hit_log']        = hl
    stats_out['total_hits']     = len(hl)
    stats_out['max_ball_speed'] = round(max((h['speed_kmh']        for h in hl), default=0), 1)
    stats_out['max_ball_accel'] = round(max((abs(h['accel_kmh_s']) for h in hl), default=0), 1)

    if ball_tracker.speed_log:
        stats_out['avg_ball_speed_kmh'] = round(
            sum(ball_tracker.speed_log) / len(ball_tracker.speed_log), 1)
    else:
        stats_out['avg_ball_speed_kmh'] = 0.0

    duration_min = (total_frames / max(fps, 1)) / 60.0
    stats_out['hit_rate_per_min'] = round(len(hl) / max(duration_min, 1e-6), 1)

    by_pid = defaultdict(list)
    for h in hl:
        pid = h.get('player_id')
        if pid is not None:
            by_pid[pid].append(h['speed_kmh'])

    stats_out['player_hit_stats'] = {
        f'player_{pid}': {
            'hits':      len(s),
            'avg_speed': round(sum(s)/len(s), 1),
            'max_speed': round(max(s), 1)
        }
        for pid, s in by_pid.items()
    }

    stats_out['avg_player_speed'] = {}
    for pid, speeds in speed_history.items():
        if speeds:
            stats_out['avg_player_speed'][f'player_{pid}'] = round(
                sum(speeds)/len(speeds), 2)

    return stats_out


# ─── Main Detector ────────────────────────────────────────────────────────────

class PadelDetector:
    BALL_COLOR  = (0, 255, 255)
    TRAIL_COLOR = (0, 200, 255)

    def __init__(self, config):
        self.config         = config
        self.conf_threshold = config.get('conf_threshold', 0.5)
        self.model_size     = config.get('model_size', 'n')
        self.model          = None
        self.ball_model     = None
        self._load_model()

        self.player_tracker  = PlayerTracker()
        self.ball_tracker    = None
        self.player_trails   = defaultdict(lambda: deque(maxlen=40))
        self.speed_history   = defaultdict(list)
        self.prev_player_pos = {}
        self.recent_hits     = deque(maxlen=5)
        self.heatmap_data    = []

        self.fps = 30
        self.W   = 1280
        self.H   = 720

        self.stats = {
            'total_frames': 0, 'players_detected': 0,
            'ball_detections': 0, 'avg_player_speed': {},
            'max_ball_speed': 0, 'max_ball_accel': 0,
            'hit_log': [], 'total_hits': 0,
            'player_hit_stats': {}, 'heatmap_files': [],
        }

    def _load_model(self):
        try:
            from ultralytics import YOLO
            self.model = YOLO(f'yolov8{self.model_size}.pt')
            print(f"[PadelDetector] yolov8{self.model_size}.pt loaded")
            bp = os.path.join('models', 'ball_model.pt')
            if os.path.exists(bp):
                self.ball_model = YOLO(bp)
                print("[PadelDetector] Custom ball model loaded")
        except ImportError:
            print("[PadelDetector] DEMO mode (no YOLO)")

    # ── YOLO detection — script 2 identique ──────────────────────────────────
    def _run_yolo(self, frame):
        W, H = self.W, self.H
        # Players
        res = self.model.track(frame, persist=True, conf=self.conf_threshold,
                               classes=[0], verbose=False, iou=0.5)
        raw_players = []
        for r in res:
            for box in (r.boxes or []):
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                bw, bh = x2-x1, y2-y1
                if bh < H*0.08: continue
                if bw/max(bh,1) > 1.2: continue
                if float(box.conf[0]) < self.conf_threshold: continue
                if y2 < H*0.10: continue
                raw_players.append((x1, y1, x2, y2))

        # Ball — script 2 identique
        raw_balls = []
        bs = self.ball_model if self.ball_model else self.model
        bc = None if self.ball_model else [32]
        for r in bs.predict(frame, conf=0.15, classes=bc, verbose=False):
            for box in (r.boxes or []):
                if not self.ball_model and int(box.cls[0]) != 32: continue
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                raw_balls.append((x1, y1, x2, y2))

        return raw_players, raw_balls

    def _demo_detections(self, frame_idx):
        t = frame_idx / 30; W, H = self.W, self.H
        base = [(int(W*.22),int(H*.68)),(int(W*.72),int(H*.28)),
                (int(W*.35),int(H*.62)),(int(W*.65),int(H*.35))]
        players = []
        for i, (cx,cy) in enumerate(base):
            cx += int(30*math.sin(t*0.7+i)); cy += int(15*math.cos(t*1.1+i))
            players.append((cx-30,cy-80,cx+30,cy+10))
        bx = int(W*0.5+160*math.sin(t*2.0))
        by = int(H*0.45+110*math.sin(t*3.1))
        return players, [(bx-7,by-7,bx+7,by+7)]

    # ── process_video — MLflow script 1, pipeline script 2 ───────────────────
    def process_video(self, input_path, output_path, progress_cb=None):
        # MLflow setup — script 1 identique
        try:
            _tracking_uri = self.config.get("mlflow_uri", "")
            if not _tracking_uri or _tracking_uri.startswith("http"):
                _tracking_uri = f"sqlite:///{os.path.abspath('mlflow.db')}"
            mlflow.set_tracking_uri(_tracking_uri)
            mlflow.set_experiment("padel_detection_yolo")
        except Exception as e:
            logger.warning(f"[MLflow] {e}")
            mlflow.set_tracking_uri(f"sqlite:///{os.path.abspath('mlflow.db')}")

        with mlflow.start_run(run_name=f"detection_{os.path.basename(input_path)}"):
            start_time = time.time()

            cap, self.fps, self.W, self.H, total = trace_open_video(input_path)

            self.ball_tracker = BallPhysicsTracker(fps=self.fps, W=self.W, H=self.H)

            # Log params — script 1 identique
            mlflow.log_param("input_file",      os.path.basename(input_path))
            mlflow.log_param("model_size",      self.model_size)
            mlflow.log_param("conf_threshold",  self.conf_threshold)
            mlflow.log_param("fps",             self.fps)
            mlflow.log_param("width",           self.W)
            mlflow.log_param("height",          self.H)
            mlflow.log_param("total_frames",    total)
            mlflow.log_param("detect_players",  self.config.get('detect_players', True))
            mlflow.log_param("detect_ball",     self.config.get('detect_ball', True))

            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out    = cv2.VideoWriter(output_path, fourcc, self.fps, (self.W, self.H))

            frame_idx = 0
            hits_prev = 0

            while True:
                ret, frame = cap.read()
                if not ret: break

                annotated = self._process_frame(frame, frame_idx)
                out.write(annotated)
                frame_idx += 1
                self.stats['total_frames'] = frame_idx

                # MLflow métriques périodiques — script 1
                if frame_idx % 100 == 0:
                    mlflow.log_metric("ball_speed_kmh",   self.ball_tracker.current_speed, step=frame_idx)
                    mlflow.log_metric("ball_accel_kmh_s", self.ball_tracker.current_accel, step=frame_idx)
                    mlflow.log_metric("hits_so_far",      len(self.ball_tracker.hit_log),  step=frame_idx)

                current_hits = len(self.ball_tracker.hit_log)
                if current_hits > hits_prev:
                    last_hit = self.ball_tracker.hit_log[-1]
                    mlflow.log_metric("hit_speed_kmh",   last_hit['speed_kmh'],        step=current_hits)
                    mlflow.log_metric("hit_accel_kmh_s", abs(last_hit['accel_kmh_s']), step=current_hits)
                    hits_prev = current_hits

                if progress_cb and total > 0 and frame_idx % max(1, total//50) == 0:
                    progress_cb(frame_idx/total,
                                f'🎞 Frame {frame_idx}/{total} | Hits: {len(self.ball_tracker.hit_log)}')

            cap.release()
            out.release()

            if progress_cb:
                progress_cb(0.97, '🗺 Generating heatmaps...')

            out_dir = os.path.dirname(output_path) or '.'
            job_id  = os.path.basename(output_path).replace('_output.mp4', '')

            hm_paths = trace_generate_heatmaps(
                self.heatmap_data[-8000:], self.W, self.H, out_dir, job_id)
            self.stats['heatmap_files'] = [os.path.basename(p) for p in hm_paths]

            final = trace_finalize_stats(
                self.ball_tracker, self.speed_history,
                fps=self.fps, total_frames=self.stats['total_frames'])
            self.stats.update(final)

            duration = time.time() - start_time

            # MLflow métriques finales — script 1 identique
            mlflow.log_metric("total_frames",                self.stats["total_frames"])
            mlflow.log_metric("total_hits",                  self.stats["total_hits"])
            mlflow.log_metric("max_ball_speed_kmh",          self.stats["max_ball_speed"])
            mlflow.log_metric("max_ball_accel_kmh_s",        self.stats["max_ball_accel"])
            mlflow.log_metric("processing_time_sec",         round(duration, 2))
            mlflow.log_metric("ball_detections",             self.stats["ball_detections"])
            mlflow.log_metric("players_detected",            self.stats["players_detected"])
            mlflow.log_metric("frames_per_second_processed",
                              round(self.stats["total_frames"]/max(duration,1), 1))
            mlflow.log_metric("avg_ball_speed_kmh",          self.stats.get("avg_ball_speed_kmh", 0))
            mlflow.log_metric("hit_rate_per_min",            self.stats.get("hit_rate_per_min", 0))

            try:
                upload_mb = round(os.path.getsize(input_path)/(1024*1024), 2)
                mlflow.log_metric("upload_size_mb", upload_mb)
            except Exception:
                pass

            for pid_key, pstats in self.stats.get("player_hit_stats", {}).items():
                mlflow.log_metric(f"{pid_key}_hits",      pstats["hits"])
                mlflow.log_metric(f"{pid_key}_avg_speed", pstats["avg_speed"])
                mlflow.log_metric(f"{pid_key}_max_speed", pstats["max_speed"])

            stats_path = os.path.join(out_dir, f"{job_id}_stats.json")
            with open(stats_path, "w") as f:
                json.dump(self.stats, f, indent=2)
            mlflow.log_artifact(stats_path)
            mlflow.log_artifact(output_path)
            for hm in self.stats["heatmap_files"]:
                hm_full = os.path.join(out_dir, hm)
                if os.path.exists(hm_full):
                    mlflow.log_artifact(hm_full)

            print(f"✅ Done in {duration:.1f}s | Hits={self.stats['total_hits']} | "
                  f"MaxSpeed={self.stats['max_ball_speed']} km/h")
            return self.stats

    def _process_frame(self, frame, frame_idx):
        img = frame.copy()

        if self.model is not None:
            raw_players, raw_balls = self._run_yolo(frame)
        else:
            raw_players, raw_balls = self._demo_detections(frame_idx)

        tracks   = self.player_tracker.update(raw_players)
        ball_pos = self.ball_tracker.update(raw_balls, frame_idx, tracks)

        hl = self.ball_tracker.hit_log
        if hl and hl[-1]['frame'] == frame_idx:
            h = hl[-1]
            self.recent_hits.append(
                (frame_idx, h['player_id'], h['speed_kmh'], h['accel_kmh_s'], h['hit_num']))

        if self.config.get('detect_players', True):
            for t in tracks:
                self._draw_player(img, t)
            self.stats['players_detected'] = max(self.stats['players_detected'], len(tracks))

        if self.config.get('detect_ball', True) and ball_pos:
            self._draw_ball(img, ball_pos, frame_idx)
            self.stats['ball_detections'] += 1

        if self.config.get('detect_court', True):
            self._draw_court_overlay(img)

        self._draw_hud(img, tracks, ball_pos, frame_idx)
        self._draw_hit_flash(img, frame_idx)

        return img

    def _draw_player(self, img, track):
        x1, y1, x2, y2 = track['bbox']
        pid   = track['id']
        color = track['color']
        cx, cy = (x1+x2)//2, (y1+y2)//2
        self.player_trails[pid].append((cx,cy))
        pts = list(self.player_trails[pid])
        for i in range(1, len(pts)):
            a = i/len(pts)
            cv2.line(img, pts[i-1], pts[i], tuple(int(v*a) for v in color), 2)
        cv2.rectangle(img, (x1,y1), (x2,y2), color, 2)
        speed_str = ''
        if self.config.get('track_speed') and pid in self.prev_player_pos:
            pcx, pcy = self.prev_player_pos[pid]
            spd = pdist((cx,cy),(pcx,pcy)) * self.fps * 0.04 * 3.6
            if spd < 40: self.speed_history[pid].append(spd)
            speed_str = f' {spd:.1f} km/h'
        self.prev_player_pos[pid] = (cx, cy)
        self._label_box(img, f'Player {pid}{speed_str}', x1, y1, color)
        self.heatmap_data.append({'pid': pid, 'x': cx, 'y': cy})

    def _draw_ball(self, img, pos, frame_idx):
        cx, cy = pos
        trail  = list(self.ball_tracker.trail)
        spd    = self.ball_tracker.current_speed
        ratio  = min(spd/150.0, 1.0)
        tc = (0,int(255*(1-ratio)),255) if ratio<0.5 else (0,int(255*(1-ratio)*2),255)
        for i in range(1, len(trail)):
            a = i/len(trail)
            cv2.line(img, trail[i-1], trail[i], tuple(int(v*a) for v in tc), max(1,int(a*5)))
        is_hit = self.ball_tracker.hit_cooldown > (self.ball_tracker.HIT_COOLDOWN-4)
        r  = 14 if is_hit else 10
        bc = (0,80,255) if is_hit else self.BALL_COLOR
        cv2.circle(img, (cx,cy), r, bc, -1)
        cv2.circle(img, (cx,cy), r+2, (255,255,255), 2)
        acc   = self.ball_tracker.current_accel
        label = f'{spd:.0f} km/h'
        if abs(acc) > 10: label += f' {"↑" if acc>0 else "↓"}{abs(acc):.0f}'
        self._label_box(img, label, cx-10, cy-16, bc)

    def _draw_hit_flash(self, img, frame_idx):
        if not self.recent_hits: return
        fi, pid, spd, acc, hnum = self.recent_hits[-1]
        age = frame_idx - fi
        if age > 45: return
        alpha = max(0.0, 1.0-age/45)
        if self.ball_tracker.last_pos:
            bx, by = self.ball_tracker.last_pos
            ov = img.copy()
            cv2.circle(ov, (bx,by), int(28+age*2), (0,80,255), 3)
            cv2.addWeighted(ov, alpha*0.9, img, 1-alpha*0.9, 0, img)
        px, py = 20, self.H-150
        ov2 = img.copy()
        cv2.rectangle(ov2, (px,py), (px+300,py+125), (8,10,18), -1)
        cv2.addWeighted(ov2, 0.82, img, 0.18, 0, img)
        cmap = {1:(0,100,255),2:(0,200,80),3:(255,60,0),4:(180,0,220)}
        pc = cmap.get(pid, (200,200,200))
        def put(text, dy, col=(220,220,220)):
            cv2.putText(img, text, (px+10,py+dy), cv2.FONT_HERSHEY_SIMPLEX, 0.52, col, 1)
        put(f'HIT #{hnum} — Player {pid}', 26, pc)
        put(f'Speed : {spd:.1f} km/h', 50, (0,255,255))
        put(f'Accel : {acc:+.1f} km/h/s', 74, (0,255,120) if acc>0 else (255,120,0))
        put(f'Frame {fi}', 98, (150,150,150))

    def _draw_court_overlay(self, img):
        h, w = img.shape[:2]; ov = img.copy()
        pts = np.array([
            [int(w*.12),int(h*.82)], [int(w*.88),int(h*.82)],
            [int(w*.78),int(h*.20)], [int(w*.22),int(h*.20)]
        ], dtype=np.int32)
        cv2.polylines(ov, [pts], True, (100,200,100), 1)
        cv2.line(ov, (int(w*.12),int(h*.51)), (int(w*.88),int(h*.51)), (200,200,100), 1)
        cv2.addWeighted(ov, 0.3, img, 0.7, 0, img)

    def _draw_hud(self, img, tracks, ball_pos, frame_idx):
        h, w = img.shape[:2]; ov = img.copy()
        cv2.rectangle(ov, (w-250,10), (w-10,205), (8,10,18), -1)
        cv2.addWeighted(ov, 0.78, img, 0.22, 0, img)
        spd = self.ball_tracker.current_speed
        acc = self.ball_tracker.current_accel
        def put(text, y, color=(200,200,200)):
            cv2.putText(img, text, (w-238,y), cv2.FONT_HERSHEY_SIMPLEX, 0.46, color, 1)
        put('PADEL VISION',  30, (0,200,255))
        put(f'Frame : {frame_idx}', 52)
        put(f'Players : {len(tracks)}/4', 72, (100,255,100))
        put(f'Ball : {"Tracked" if ball_pos else "Lost"}', 92,
            (0,255,255) if ball_pos else (120,120,120))
        put(f'Speed : {spd:.1f} km/h', 112, (0,255,255))
        put(f'Accel : {acc:+.1f} km/h/s', 132,
            (0,255,120) if acc>0 else (255,120,0))
        put(f'Hits : {len(self.ball_tracker.hit_log)}', 152, (255,200,0))
        if tracks:
            ids = ','.join(str(t['id']) for t in sorted(tracks, key=lambda x: x['id']))
            put(f'IDs : [{ids}]', 172, (200,180,255))

    @staticmethod
    def _label_box(img, text, x, y, color):
        (tw,th),_ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
        cv2.rectangle(img, (x,y-th-6), (x+tw+6,y), color, -1)
        cv2.putText(img, text, (x+3,y-3), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0,0,0), 1)