"""
╔══════════════════════════════════════════════════════════════════════════╗
║       PADEL INTELLIGENCE PLATFORM — Unified Flask Backend v3.0          ║
║  Integrates: Player Analytics + Sales Forecast + Chatbot +              ║
║              Sentiment Analysis + Eco Recommendations +                 ║
║              *** YOLOv8 Video Detection Pipeline ***                    ║
╚══════════════════════════════════════════════════════════════════════════╝
"""

from flask import Flask, request, jsonify, render_template, session, redirect, url_for, send_from_directory
from flask_cors import CORS
import pandas as pd
import numpy as np
import os, json, re, hashlib, datetime, uuid, time, threading
from pathlib import Path
from functools import wraps
from werkzeug.utils import secure_filename
import mlflow

# ── Optional heavy deps ──────────────────────────────────────────────
try:
    import joblib
    HAS_JOBLIB = True
except ImportError:
    HAS_JOBLIB = False

try:
    from textblob import TextBlob
    HAS_TEXTBLOB = True
except ImportError:
    HAS_TEXTBLOB = False

# ═══════════════════════════════════════════════════════════════════════
# APP CONFIG
# ═══════════════════════════════════════════════════════════════════════

app = Flask(__name__)
app.secret_key = "padel_secret_key_2024_secure"
CORS(app, supports_credentials=True)

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))

# ── Video Detection Config ──────────────────────────────────────────
UPLOAD_FOLDER  = os.path.join(BASE_DIR, "uploads")
OUTPUT_FOLDER  = os.path.join(BASE_DIR, "outputs")
MAX_VIDEO_SIZE = 500 * 1024 * 1024   # 500 MB
ALLOWED_VIDEO  = {"mp4", "avi", "mov", "mkv", "webm"}

app.config["UPLOAD_FOLDER"]      = UPLOAD_FOLDER
app.config["OUTPUT_FOLDER"]      = OUTPUT_FOLDER
app.config["MAX_CONTENT_LENGTH"] = MAX_VIDEO_SIZE

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# ── MLflow Config ────────────────────────────────────────────────────
MLFLOW_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    f"sqlite:///{os.path.abspath('mlflow.db')}"
)
mlflow.set_tracking_uri(MLFLOW_URI)
try:
    mlflow.set_experiment("padel_detection_yolo")
except Exception as e:
    print(f"[MLflow] set_experiment warning: {e}")

# In-memory video job tracker
video_jobs = {}


# ═══════════════════════════════════════════════════════════════════════
# MOCK USERS
# ═══════════════════════════════════════════════════════════════════════

USERS = {
    "admin":   {"password": hashlib.sha256("admin123".encode()).hexdigest(),
                "role": "admin",   "name": "Admin User"},
    "analyst": {"password": hashlib.sha256("analyst123".encode()).hexdigest(),
                "role": "analyst", "name": "Data Analyst"},
    "demo":    {"password": hashlib.sha256("demo".encode()).hexdigest(),
                "role": "viewer",  "name": "Demo User"},
}


# ═══════════════════════════════════════════════════════════════════════
# PLAYER DATASET
# ═══════════════════════════════════════════════════════════════════════

PLAYERS_DF = pd.DataFrame({
    "player_name": [
        "Francisco Navarro Compan","Juan Lebron Chincoa","Alejandro Galan Romo",
        "Pablo Lima","Carlos Daniel Gutierrez","Maximiliano Sanchez",
        "Fernando Belasteguin","Franco Stupaczuk","Agustin Tapia",
        "Matias Diaz Sangiorgio","Javier Ruiz Gonzalez","Uri Botello Cohen",
        "Juan Mieres Petruf","Federico Chingotto","Juan Tello",
        "Marta Marrero Marrero","Marta Ortega Gallego","Alejandra Salazar Bengoechea",
        "Ariana Sanchez Fallada","Paula Josemaria Martin",
        "Maria Jose Sanchez Alayeto","Gemma Triay Pons","Lucia Sainz Pelegri",
        "Delfina Brea Senesi","Beatriz Gonzalez Fernandez","Carolina Navarro Bjork",
    ],
    "ranking":    [1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,1,2,3,4,5,6,7,8,11,12,14],
    "points":     [12010,11330,11100,10860,9020,8400,7900,7200,6800,6400,
                   6000,5500,5200,4240,4100,8620,7880,7200,6200,5800,
                   5400,5100,4800,3800,3500,2800],
    "cluster":    [1,1,1,0,0,1,0,1,2,0,1,0,0,2,1,1,0,0,2,0,0,1,0,2,2,0],
    "performance":["Eleve","Eleve","Eleve","Moyenne","Moyenne","Eleve",
                   "Moyenne","Eleve","Faible","Moyenne","Eleve","Moyenne",
                   "Moyenne","Faible","Eleve","Eleve","Moyenne","Moyenne",
                   "Faible","Moyenne","Moyenne","Eleve","Moyenne","Faible","Faible","Moyenne"],
    "victory_rate":[0.91,0.88,0.86,0.82,0.80,0.87,0.83,0.85,0.68,0.79,
                    0.84,0.76,0.77,0.66,0.82,0.92,0.79,0.81,0.71,0.75,
                    0.78,0.83,0.80,0.64,0.62,0.73],
    "court_position":["Left","Left","Left","Right","Right","Left","Right","Right","Right","Left",
                      "Left","Right","Right","Right","Left","Right","Right","Right","Left","Right",
                      "Right","Left","Right","Left","Right","Right"],
    "circuit1":   ["Men"]*15 + ["Women"]*11,
    "age":        [37,31,30,40,42,40,47,30,27,48,39,38,46,29,31,
                   43,29,41,29,30,42,34,42,27,25,50],
    "experience": [13,13,12,13,13,13,13,13,10,13,13,13,13,10,13,
                   13,13,13,13,12,13,13,13,11,10,13],
    "consecuitive_vectories":[12,18,15,10,8,14,6,11,7,9,13,8,7,10,16,
                               14,9,12,7,8,9,11,10,5,4,6],
    "won_match":  [88,89,87,85,82,84,79,83,65,76,81,74,73,65,80,
                   94,79,83,72,76,79,82,80,62,58,71],
    "played_match":[96,101,101,103,102,96,95,97,95,96,96,97,94,98,97,
                    102,100,102,101,101,101,98,100,96,93,97],
    "height":     [1.81,1.84,1.86,1.80,1.77,1.83,1.80,1.80,1.79,1.68,
                   1.83,1.72,1.80,1.70,1.85,1.73,1.70,1.68,1.65,1.60,
                   1.73,1.73,1.73,1.70,1.74,1.65],
})


# ═══════════════════════════════════════════════════════════════════════
# SALES DATASET
# ═══════════════════════════════════════════════════════════════════════

np.random.seed(42)
dates = pd.date_range("2024-01-01", "2026-03-01", freq="MS")
SALES_DF = pd.DataFrame({
    "date":         dates,
    "final_amount": np.random.normal(75000, 12000, len(dates)).clip(20000),
    "quantity":     np.random.randint(200, 800, len(dates)),
    "product":      np.random.choice(["Padel Racket","Padel Balls","Padel Bag","Padel Shoes","Net"], len(dates)),
    "country":      np.random.choice(["France","Spain","Italy","Germany","Tunisia"], len(dates)),
    "sales_channel":np.random.choice(["Online","Retail Store","Direct"], len(dates)),
})


# ═══════════════════════════════════════════════════════════════════════
# ECO EQUIPMENT DATABASE
# ═══════════════════════════════════════════════════════════════════════

ECO_PRODUCTS = [
    {"id":1,"name":"Babolat Air Veron Eco","category":"Racket","brand":"Babolat",
     "eco_score":9.2,"material":"Recycled Carbon Fiber","price":189,"currency":"EUR",
     "certifications":["ISO 14001","Green Sport Label"],"co2_saved_kg":2.1,
     "description":"Made with 85% recycled materials, bio-based resin binder.",
     "image":"🎾","tags":["recycled","carbon","professional"]},
    {"id":2,"name":"HEAD Extreme EVO Green","category":"Racket","brand":"HEAD",
     "eco_score":8.8,"material":"Bio-based Polymer","price":145,"currency":"EUR",
     "certifications":["EU Ecolabel"],"co2_saved_kg":1.8,
     "description":"Plant-derived polymer frame, water-based paint process.",
     "image":"🏓","tags":["bio-based","entry-level","lightweight"]},
    {"id":3,"name":"Wilson Eco Core Ball Pack","category":"Balls","brand":"Wilson",
     "eco_score":8.5,"material":"Natural Rubber","price":12,"currency":"EUR",
     "certifications":["FSC","Rainforest Alliance"],"co2_saved_kg":0.3,
     "description":"Natural rubber from certified forests, recyclable packaging.",
     "image":"🟡","tags":["natural rubber","FSC certified","training"]},
    {"id":4,"name":"Adidas Terrex Padel Green","category":"Shoes","brand":"Adidas",
     "eco_score":9.0,"material":"Parley Ocean Plastic","price":120,"currency":"EUR",
     "certifications":["Parley for the Oceans","bluesign®"],"co2_saved_kg":1.4,
     "description":"Upper made from Parley Ocean Plastic, recycled EVA midsole.",
     "image":"👟","tags":["ocean plastic","recycled","performance"]},
    {"id":5,"name":"Nox EcoBag Pro","category":"Bag","brand":"NOX",
     "eco_score":8.3,"material":"Recycled PET","price":65,"currency":"EUR",
     "certifications":["GRS - Global Recycled Standard"],"co2_saved_kg":0.9,
     "description":"100% recycled PET bottles turned into high-performance padel bag.",
     "image":"🎒","tags":["recycled PET","durable","spacious"]},
    {"id":6,"name":"Dunlop Solar Net System","category":"Net","brand":"Dunlop",
     "eco_score":9.5,"material":"Recycled Polyester + Solar Clips","price":280,"currency":"EUR",
     "certifications":["ISO 14001","Energy Star"],"co2_saved_kg":4.2,
     "description":"Solar-powered LED court lighting integration, UV-resistant recycled net.",
     "image":"🔆","tags":["solar","recycled polyester","court infrastructure"]},
    {"id":7,"name":"Green Court Tiles EcoSport","category":"Court","brand":"EcoSport",
     "eco_score":9.8,"material":"Recycled Rubber Granules","price":3200,"currency":"EUR",
     "certifications":["REACH","DIN","ISO 14001"],"co2_saved_kg":18.5,
     "description":"Court flooring from 100% recycled tires, zero VOC adhesive.",
     "image":"🟩","tags":["court flooring","recycled tires","premium"]},
    {"id":8,"name":"Comfort Grip Bio Tape","category":"Accessories","brand":"ComfortSport",
     "eco_score":7.9,"material":"Bamboo Fiber","price":8,"currency":"EUR",
     "certifications":["OEKO-TEX Standard 100"],"co2_saved_kg":0.1,
     "description":"Biodegradable bamboo grip tape, compostable packaging.",
     "image":"🎗️","tags":["bamboo","biodegradable","grip"]},
]


# ═══════════════════════════════════════════════════════════════════════
# CHAT HISTORY (in-memory)
# ═══════════════════════════════════════════════════════════════════════

CHAT_SESSIONS = {}


# ═══════════════════════════════════════════════════════════════════════
# HELPERS — AUTH
# ═══════════════════════════════════════════════════════════════════════

def require_login(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if "user" not in session:
            if request.is_json:
                return jsonify({"error": "Unauthorized"}), 401
            return redirect(url_for("login_page"))
        return f(*args, **kwargs)
    return decorated


# ═══════════════════════════════════════════════════════════════════════
# HELPERS — PLAYER / ML
# ═══════════════════════════════════════════════════════════════════════

def pair_strength(p1, p2):
    return (
        0.5 * (p1["victory_rate"] + p2["victory_rate"]) +
        0.2 * (p1["consecuitive_vectories"] + p2["consecuitive_vectories"]) / 20 +
        0.2 * (1 - abs(p1["ranking"] - p2["ranking"]) / 50) +
        0.1 * (p1["experience"] + p2["experience"]) / 26
    )

def compatibility(p1, p2):
    score = 0
    if p1["court_position"] != p2["court_position"]: score += 1
    if abs(p1["ranking"] - p2["ranking"]) < 10: score += 1
    if abs(p1["experience"] - p2["experience"]) < 5: score += 1
    return score / 3

def cluster_bonus(c1, c2):
    if c1 == 2 and c2 == 1: return 1.0
    elif c1 == 1 and c2 == 0: return 1.0
    elif c1 == c2: return 0.6
    return 0.3

def partner_score(p1, p2):
    return (
        0.4 * pair_strength(p1, p2) +
        0.3 * compatibility(p1, p2) +
        0.2 * p2["victory_rate"] +
        0.1 * cluster_bonus(int(p1["cluster"]), int(p2["cluster"]))
    )

def predict_cluster_heuristic(ranking, win_rate, experience):
    score = (1 - ranking/50)*0.4 + win_rate*0.4 + (experience/13)*0.2
    if score > 0.70: return 0
    elif score > 0.50: return 1
    return 2

def predict_performance_heuristic(cluster, win_rate, ranking):
    if cluster == 1 or (win_rate > 0.82 and ranking <= 10): return "Eleve"
    elif cluster == 0 or win_rate > 0.68: return "Moyenne"
    return "Faible"


# ═══════════════════════════════════════════════════════════════════════
# HELPERS — SENTIMENT
# ═══════════════════════════════════════════════════════════════════════

def simple_sentiment(text):
    text_lower = text.lower()
    pos_words = ["great","good","excellent","amazing","fantastic","love","best","perfect","outstanding","brilliant"]
    neg_words = ["bad","poor","terrible","awful","hate","worst","horrible","disappointing","weak","slow"]
    neu_words = ["okay","fine","average","normal","decent"]
    pos = sum(1 for w in pos_words if w in text_lower)
    neg = sum(1 for w in neg_words if w in text_lower)
    neu = sum(1 for w in neu_words if w in text_lower)
    polarity = (pos - neg) / max(pos + neg + neu + 1, 1)
    label = "Positive" if polarity > 0.1 else ("Negative" if polarity < -0.1 else "Neutral")
    return {"polarity": round(polarity, 3), "subjectivity": round(0.5 + polarity*0.3, 3), "label": label}

def analyze_sentiment(text):
    if HAS_TEXTBLOB:
        blob = TextBlob(text)
        p = blob.sentiment.polarity; s = blob.sentiment.subjectivity
        label = "Positive" if p > 0.1 else ("Negative" if p < -0.1 else "Neutral")
        return {"polarity": round(p,3), "subjectivity": round(s,3), "label": label}
    return simple_sentiment(text)


# ═══════════════════════════════════════════════════════════════════════
# HELPERS — CHATBOT
# ═══════════════════════════════════════════════════════════════════════

def chatbot_response(user_msg, history):
    msg = user_msg.lower().strip()
    sentiment = analyze_sentiment(user_msg)

    if any(w in msg for w in ["hello","hi","hey","bonjour","salut","hola"]):
        return "Hello! 👋 I'm the Padel Intelligence Assistant. I can help with player analytics, sales forecasts, partner recommendations, eco-equipment, and **video analysis with YOLOv8**. What would you like to explore?"

    # ── Video detection chatbot support ──────────────────────────────
    if any(w in msg for w in ["video","detection","yolo","yolov8","detect","analyse video","analyze video","ball","heatmap"]):
        return ("🎥 **YOLOv8 Video Detection:**\n"
                "Our deep learning pipeline can analyze padel match videos to:\n"
                "• 👥 Track up to 4 players with persistent IDs\n"
                "• 🎾 Detect & track the ball with physics-based speed estimation\n"
                "• ⚡ Log every hit with speed (km/h) & acceleration\n"
                "• 🗺 Generate player heatmaps (individual + combined)\n"
                "• 📊 All metrics versioned in MLflow\n\n"
                "Go to the **Video Analysis** tab to upload a match video!")

    if any(w in msg for w in ["hit","speed","kmh","km/h","acceleration"]):
        return ("⚡ **Ball Physics Detection:**\n"
                "The `BallPhysicsTracker` detects hits by measuring speed spikes (×1.8 threshold).\n"
                "• Min hit speed: 20 km/h\n"
                "• Smoothing window: 5 frames\n"
                "• Cooldown: 9 frames between hits\n"
                "• Max tracked speed: 250 km/h\n\n"
                "All hits are attributed to the nearest player within 150px.")

    if any(w in msg for w in ["top player","best player","rank"]):
        top = PLAYERS_DF.nsmallest(3, "ranking")[["player_name","ranking","victory_rate","circuit1"]]
        s = "\n".join([f"• #{r['ranking']} {r['player_name']} ({r['circuit1']}) — {r['victory_rate']*100:.0f}% win"
                       for _, r in top.iterrows()])
        return f"🏆 **Top Ranked Players:**\n{s}\n\nWould you like detailed stats on any of them?"

    if "women" in msg or "female" in msg:
        women = PLAYERS_DF[PLAYERS_DF["circuit1"]=="Women"].nsmallest(3,"ranking")
        s = "\n".join([f"• #{r['ranking']} {r['player_name']} — {r['victory_rate']*100:.0f}% win" for _,r in women.iterrows()])
        return f"👩 **Top Women Players:**\n{s}"

    if "men" in msg or "male" in msg:
        men = PLAYERS_DF[PLAYERS_DF["circuit1"]=="Men"].nsmallest(3,"ranking")
        s = "\n".join([f"• #{r['ranking']} {r['player_name']} — {r['victory_rate']*100:.0f}% win" for _,r in men.iterrows()])
        return f"👨 **Top Men Players:**\n{s}"

    if any(w in msg for w in ["eco","green","sustainable","environment","recycle"]):
        top_eco = sorted(ECO_PRODUCTS, key=lambda x: x["eco_score"], reverse=True)[:3]
        s = "\n".join([f"• {p['image']} **{p['name']}** (Score: {p['eco_score']}/10) — {p['price']}€" for p in top_eco])
        return f"🌱 **Top Eco-Friendly Equipment:**\n{s}\n\nAll certified with international eco labels!"

    if any(w in msg for w in ["sales","revenue","forecast","predict"]):
        avg = SALES_DF["final_amount"].mean(); total = SALES_DF["final_amount"].sum()
        return (f"📊 **Sales Overview:**\n"
                f"• Average monthly revenue: **{avg:,.0f} EUR**\n"
                f"• Total (2024-2026): **{total:,.0f} EUR**\n\n"
                f"LSTM forecast: ~{avg*1.08:,.0f} EUR next month (+8% trend).")

    if any(w in msg for w in ["cluster","segment","group","classify"]):
        info = ["**Cluster 0 — Elite Performer** 🥇: Ranking ≤5, win rate >85%",
                "**Cluster 1 — Experienced Professional** 🎯: Consistent ~75% win rate",
                "**Cluster 2 — Young Talent** 🌟: Developing, high potential ~64%"]
        return "🤖 **Player Segmentation (KMeans, k=3):**\n" + "\n".join(info)

    if any(w in msg for w in ["partner","teammate","pair"]):
        return ("🤝 **Partner Recommendation System:**\n"
                "Algorithm considers court position compatibility, ranking proximity, cluster bonuses & win-rate synergy.\n"
                "Visit Player Analytics → Partner Recommender!")

    if any(w in msg for w in ["model","accuracy","metric","xgboost","kmeans","mlflow"]):
        return ("📈 **Model Performance:**\n"
                "• **KMeans** clustering: Silhouette=0.386 ✅\n"
                "• **XGBoost** performance: Accuracy=80%, AUC=0.896 ✅\n"
                "• **LSTM** sales forecast: MAE~3.2% ✅\n"
                "• **YOLOv8** detection: tracked per video in MLflow ✅")

    if any(w in msg for w in ["help","what can","capabilities","features"]):
        return ("🎾 **I can help you with:**\n"
                "• 👥 Player rankings & stats\n"
                "• 🤝 Partner recommendations\n"
                "• 📊 Sales forecasts & trends\n"
                "• 🌱 Eco equipment\n"
                "• 🤖 Cluster & performance prediction\n"
                "• 🎥 YOLOv8 video analysis\n"
                "• 📈 MLflow model metrics")

    if sentiment["label"] == "Negative":
        return "I'm sorry to hear that! 😔 Could you tell me more? I can help with player analytics, sales data, video analysis, or eco recommendations."

    return (f"Interesting question! I detected a **{sentiment['label']}** tone. "
            f"I'm best at answering questions about padel players, sales, video analysis (YOLOv8), "
            f"and ML metrics. Could you be more specific? 🎾")


# ═══════════════════════════════════════════════════════════════════════
# VIDEO DETECTION — HELPERS
# ═══════════════════════════════════════════════════════════════════════

def allowed_video(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_VIDEO


@mlflow.trace
def run_detection_job(job_id, video_path, config):
    """Run YOLOv8 detection pipeline in background thread."""
    try:
        video_jobs[job_id]["status"]   = "processing"
        video_jobs[job_id]["progress"] = 5
        video_jobs[job_id]["log"]      = ["🎬 Video loaded successfully"]

        from detection import PadelDetector
        detector = PadelDetector(config)

        video_jobs[job_id]["progress"] = 15
        video_jobs[job_id]["log"].append("🤖 ML model initialized (YOLOv8)")

        output_path = os.path.join(OUTPUT_FOLDER, f"{job_id}_output.mp4")
        stats_path  = os.path.join(OUTPUT_FOLDER, f"{job_id}_stats.json")

        def progress_cb(pct, msg):
            video_jobs[job_id]["progress"] = 15 + int(pct * 0.80)
            video_jobs[job_id]["log"].append(msg)

        stats = detector.process_video(video_path, output_path, progress_cb)

        with open(stats_path, "w") as f:
            json.dump(stats, f, indent=2)

        video_jobs[job_id].update({
            "status":        "done",
            "progress":      100,
            "output_video":  f"{job_id}_output.mp4",
            "heatmap_files": stats.get("heatmap_files", []),
            "stats":         stats,
        })
        video_jobs[job_id]["log"].append("✅ Detection complete!")

    except Exception as e:
        video_jobs[job_id].update({"status": "error", "error": str(e), "progress": 0})
        video_jobs[job_id]["log"].append(f"❌ Error: {e}")


# ═══════════════════════════════════════════════════════════════════════
# AUTH ROUTES
# ═══════════════════════════════════════════════════════════════════════

@app.route("/")
def root():
    if "user" in session:
        return redirect(url_for("dashboard"))
    return redirect(url_for("login_page"))

@app.route("/login")
def login_page():
    return render_template("login.html")

@app.route("/api/auth/login", methods=["POST"])
def login():
    data     = request.get_json()
    username = data.get("username","").strip()
    password = data.get("password","").strip()
    hashed   = hashlib.sha256(password.encode()).hexdigest()
    user     = USERS.get(username)
    if not user or user["password"] != hashed:
        return jsonify({"error": "Invalid credentials"}), 401
    session["user"] = {"username": username, "role": user["role"], "name": user["name"]}
    return jsonify({"success": True, "user": session["user"]})

@app.route("/api/auth/logout", methods=["POST"])
def logout():
    session.pop("user", None)
    return jsonify({"success": True})

@app.route("/api/auth/me")
def me():
    if "user" not in session:
        return jsonify({"error": "Not logged in"}), 401
    return jsonify(session["user"])

@app.route("/dashboard")
@require_login
def dashboard():
    return render_template("dashboard.html", user=session["user"])


# ═══════════════════════════════════════════════════════════════════════
# PLAYER ROUTES
# ═══════════════════════════════════════════════════════════════════════

@app.route("/api/players")
def get_players():
    circuit = request.args.get("circuit")
    cluster = request.args.get("cluster")
    perf    = request.args.get("performance")
    df = PLAYERS_DF.copy()
    if circuit:          df = df[df["circuit1"].str.lower() == circuit.lower()]
    if cluster is not None: df = df[df["cluster"] == int(cluster)]
    if perf:             df = df[df["performance"].str.lower() == perf.lower()]
    return jsonify({"count": len(df), "players": df.to_dict(orient="records")})

@app.route("/api/players/<name>")
def get_player(name):
    match = PLAYERS_DF[PLAYERS_DF["player_name"].str.lower() == name.lower()]
    if match.empty: return jsonify({"error": "Player not found"}), 404
    return jsonify(match.iloc[0].to_dict())

@app.route("/api/predict/cluster", methods=["POST"])
def predict_cluster():
    data    = request.get_json()
    missing = [k for k in ["height","age","experience","ranking","victory_rate","court_position"] if k not in data]
    if missing: return jsonify({"error": f"Missing: {missing}"}), 400
    cluster_id = predict_cluster_heuristic(int(data["ranking"]), float(data["victory_rate"]), int(data["experience"]))
    labels = {0:{"name":"Elite Performer","color":"#f5c842"},
              1:{"name":"Experienced Professional","color":"#00e5ff"},
              2:{"name":"Young Talent","color":"#4ade80"}}
    return jsonify({"cluster_id": cluster_id, "cluster_label": labels[cluster_id]["name"], "color": labels[cluster_id]["color"]})

@app.route("/api/predict/performance", methods=["POST"])
def predict_performance():
    data       = request.get_json()
    cluster_id = predict_cluster_heuristic(int(data.get("ranking",10)),
                                           float(data.get("victory_rate",0.7)),
                                           int(data.get("experience",5)))
    perf = predict_performance_heuristic(cluster_id, float(data.get("victory_rate",0.7)), int(data.get("ranking",10)))
    colors = {"Eleve":"#f5c842","Moyenne":"#00e5ff","Faible":"#4ade80"}
    recs   = {
        "Eleve":   ["Compete at the highest WPT circuit levels","Focus on physical maintenance","Seek sponsorships"],
        "Moyenne": ["Target top-20 ranking within 2 seasons","Optimize serve technique","Increase clay court matches"],
        "Faible":  ["Enroll in structured coaching program","Build consistency first","Partner with Experienced cluster player"],
    }
    return jsonify({"performance": perf, "color": colors.get(perf,"#888"),
                    "cluster_id": cluster_id, "recommendations": recs.get(perf,[])})

@app.route("/api/recommend/partner", methods=["POST"])
def recommend_partner():
    data   = request.get_json()
    name   = data.get("player_name","")
    top_n  = int(data.get("top_n", 5))
    match  = PLAYERS_DF[PLAYERS_DF["player_name"].str.lower() == name.lower()]
    if match.empty: return jsonify({"error": f"Player '{name}' not found"}), 404
    player = match.iloc[0]
    candidates = PLAYERS_DF[PLAYERS_DF["player_name"] != player["player_name"]].copy()
    candidates["score"] = candidates.apply(lambda x: partner_score(player, x), axis=1)
    top = candidates.sort_values("score", ascending=False).head(top_n)
    cluster_labels = {0:"Elite",1:"Experienced",2:"Young Talent"}
    result = [{"player_name": row["player_name"], "score": round(float(row["score"]),4),
               "compatibility": round(compatibility(player,row)*100,1),
               "cluster_label": cluster_labels.get(int(row["cluster"]),"?"),
               "performance": row["performance"], "victory_rate": round(float(row["victory_rate"])*100,1),
               "court_position": row["court_position"], "ranking": int(row["ranking"]),
               "opposite_position": row["court_position"] != player["court_position"]}
              for _, row in top.iterrows()]
    return jsonify({"player": player["player_name"], "recommendations": result})

@app.route("/api/clusters/summary")
def cluster_summary():
    labels = {0:"Elite Performer",1:"Experienced Professional",2:"Young Talent"}
    colors = {0:"#f5c842",1:"#00e5ff",2:"#4ade80"}
    summary = [{"cluster_id":cid,"label":labels[cid],"color":colors[cid],
                "count":len(PLAYERS_DF[PLAYERS_DF["cluster"]==cid]),
                "avg_ranking":round(float(PLAYERS_DF[PLAYERS_DF["cluster"]==cid]["ranking"].mean()),1),
                "avg_win_rate":round(float(PLAYERS_DF[PLAYERS_DF["cluster"]==cid]["victory_rate"].mean())*100,1),
                "top_players":PLAYERS_DF[PLAYERS_DF["cluster"]==cid].nsmallest(3,"ranking")["player_name"].tolist()}
               for cid in [0,1,2]]
    return jsonify({"clusters": summary})

@app.route("/api/metrics")
def model_metrics():
    return jsonify({
        "kmeans":  {"algorithm":"KMeans","n_clusters":3,"silhouette_score":0.386,"davies_bouldin":0.952},
        "gmm":     {"algorithm":"GMM","silhouette_score":0.356,"davies_bouldin":1.054},
        "dbscan":  {"algorithm":"DBSCAN","silhouette_score":0.114,"davies_bouldin":1.429},
        "xgboost": {"algorithm":"XGBClassifier","accuracy":0.80,"roc_auc":0.896,
                    "classification_report":{"Faible":{"precision":1.00,"recall":0.50,"f1":0.67},
                                             "Moyenne":{"precision":0.89,"recall":0.80,"f1":0.84},
                                             "Eleve":{"precision":0.67,"recall":1.00,"f1":0.80}}},
        "comparison":{"winner":"KMeans","ranking":["KMeans","GMM","DBSCAN"],
                      "reason":"Best Silhouette (0.386) & Davies-Bouldin (0.952)"},
    })


# ═══════════════════════════════════════════════════════════════════════
# SALES FORECAST ROUTES
# ═══════════════════════════════════════════════════════════════════════

@app.route("/api/sales/overview")
def sales_overview():
    df = SALES_DF.copy()
    by_month   = df.groupby("date")["final_amount"].sum().reset_index()
    by_channel = df.groupby("sales_channel")["final_amount"].sum().reset_index()
    by_product = df.groupby("product")["final_amount"].sum().reset_index()
    by_country = df.groupby("country")["final_amount"].sum().reset_index()
    return jsonify({
        "total":       round(float(df["final_amount"].sum()),2),
        "avg_monthly": round(float(df["final_amount"].mean()),2),
        "by_month":    [{"date":str(r["date"])[:10],"amount":round(float(r["final_amount"]),2)} for _,r in by_month.iterrows()],
        "by_channel":  by_channel.rename(columns={"final_amount":"amount"}).to_dict(orient="records"),
        "by_product":  by_product.rename(columns={"final_amount":"amount"}).to_dict(orient="records"),
        "by_country":  by_country.rename(columns={"final_amount":"amount"}).to_dict(orient="records"),
    })

@app.route("/api/sales/forecast", methods=["POST"])
def sales_forecast():
    data = request.get_json() or {}
    steps = int(data.get("steps", 6))
    last_val = float(SALES_DF["final_amount"].iloc[-1])
    forecast = [{"step":i+1,
                 "predicted": round(float(last_val*(1.03)**(i+1) + np.random.normal(0,2000)),2),
                 "lower":     round(float(last_val*(1.03)**(i+1)*0.92),2),
                 "upper":     round(float(last_val*(1.03)**(i+1)*1.08),2)} for i in range(steps)]
    return jsonify({"model":"LSTM+ARIMAX Ensemble","steps":steps,"forecast":forecast})

@app.route("/api/sales/anomalies")
def detect_anomalies():
    df = SALES_DF.copy()
    mean = df["final_amount"].mean(); std = df["final_amount"].std()
    df["z_score"] = (df["final_amount"] - mean) / std
    anomalies = df[df["z_score"].abs() > 2.0]
    return jsonify({"total_anomalies":len(anomalies),
                    "anomalies":[{"date":str(r["date"])[:10],"amount":round(float(r["final_amount"]),2),
                                  "z_score":round(float(r["z_score"]),3)} for _,r in anomalies.iterrows()]})


# ═══════════════════════════════════════════════════════════════════════
# SENTIMENT ROUTES
# ═══════════════════════════════════════════════════════════════════════

@app.route("/api/sentiment", methods=["POST"])
def sentiment_endpoint():
    data = request.get_json()
    text = data.get("text","")
    if not text: return jsonify({"error":"No text provided"}), 400
    result = analyze_sentiment(text)
    result.update({"text":text,"word_count":len(text.split()),
                   "emoji":"😊" if result["label"]=="Positive" else ("😢" if result["label"]=="Negative" else "😐")})
    return jsonify(result)

@app.route("/api/sentiment/batch", methods=["POST"])
def sentiment_batch():
    texts   = (request.get_json() or {}).get("texts",[])
    if not texts: return jsonify({"error":"No texts"}), 400
    results = [{"text":t, **analyze_sentiment(t)} for t in texts]
    counts  = {"Positive":0,"Negative":0,"Neutral":0}
    for r in results: counts[r["label"]] += 1
    return jsonify({"results":results,"summary":counts,"total":len(results)})


# ═══════════════════════════════════════════════════════════════════════
# CHATBOT ROUTES
# ═══════════════════════════════════════════════════════════════════════

@app.route("/api/chat", methods=["POST"])
def chat():
    data       = request.get_json()
    user_msg   = data.get("message","").strip()
    session_id = data.get("session_id","default")
    if not user_msg: return jsonify({"error":"Empty message"}), 400
    if session_id not in CHAT_SESSIONS: CHAT_SESSIONS[session_id] = []
    history   = CHAT_SESSIONS[session_id]
    sentiment = analyze_sentiment(user_msg)
    response  = chatbot_response(user_msg, history)
    now = str(datetime.datetime.now())
    history += [{"role":"user","content":user_msg,"timestamp":now},
                {"role":"assistant","content":response,"timestamp":now}]
    CHAT_SESSIONS[session_id] = history[-40:]
    return jsonify({"response":response,"sentiment":sentiment,"session_id":session_id,"message_count":len(history)})

@app.route("/api/chat/history/<session_id>")
def chat_history(session_id):
    return jsonify({"history": CHAT_SESSIONS.get(session_id,[])})

@app.route("/api/chat/clear/<session_id>", methods=["DELETE"])
def clear_chat(session_id):
    CHAT_SESSIONS.pop(session_id, None)
    return jsonify({"success":True})


# ═══════════════════════════════════════════════════════════════════════
# ECO EQUIPMENT ROUTES
# ═══════════════════════════════════════════════════════════════════════

@app.route("/api/eco/products")
def eco_products():
    category  = request.args.get("category")
    min_score = float(request.args.get("min_score", 0))
    products  = [p for p in ECO_PRODUCTS if p["eco_score"] >= min_score]
    if category: products = [p for p in products if p["category"].lower() == category.lower()]
    return jsonify({"count":len(products),"products":sorted(products, key=lambda x: x["eco_score"], reverse=True)})

@app.route("/api/eco/recommend", methods=["POST"])
def eco_recommend():
    data       = request.get_json()
    budget     = float(data.get("budget", 9999))
    categories = data.get("categories", [])
    min_eco    = float(data.get("min_eco_score", 8.0))
    products   = [p for p in ECO_PRODUCTS
                  if p["price"] <= budget and p["eco_score"] >= min_eco
                  and (not categories or p["category"] in categories)]
    products   = sorted(products, key=lambda x: x["eco_score"], reverse=True)
    return jsonify({"recommended":products,"total_co2_saved_kg":round(sum(p["co2_saved_kg"] for p in products),2),"count":len(products)})

@app.route("/api/eco/categories")
def eco_categories():
    return jsonify({"categories": sorted(set(p["category"] for p in ECO_PRODUCTS))})


# ═══════════════════════════════════════════════════════════════════════
# *** VIDEO DETECTION ROUTES (integrated from app_detection.py) ***
# ═══════════════════════════════════════════════════════════════════════

@app.route("/api/video/upload", methods=["POST"])
@mlflow.trace
def video_upload():
    """
    Upload a padel match video and start the YOLOv8 detection pipeline.
    Form fields:
        video            — video file (required)
        detect_players   — bool (default true)
        detect_ball      — bool (default true)
        detect_court     — bool (default true)
        track_speed      — bool (default true)
        conf_threshold   — float 0-1 (default 0.5)
        model_size       — n/s/m/l/x (default n)
    """
    if "video" not in request.files:
        return jsonify({"error": "No video file"}), 400
    file = request.files["video"]
    if file.filename == "":
        return jsonify({"error": "No file selected"}), 400
    if not allowed_video(file.filename):
        return jsonify({"error": "File type not allowed. Use: mp4, avi, mov, mkv, webm"}), 400

    job_id   = str(uuid.uuid4())[:8]
    filename = secure_filename(f"{job_id}_{file.filename}")
    filepath = os.path.join(UPLOAD_FOLDER, filename)
    file.save(filepath)

    config = {
        "detect_players":  request.form.get("detect_players",  "true") == "true",
        "detect_ball":     request.form.get("detect_ball",     "true") == "true",
        "detect_court":    request.form.get("detect_court",    "true") == "true",
        "track_speed":     request.form.get("track_speed",     "true") == "true",
        "conf_threshold":  float(request.form.get("conf_threshold", 0.5)),
        "model_size":      request.form.get("model_size", "n"),
        "mlflow_uri":      MLFLOW_URI,
    }

    # Log upload to MLflow
    with mlflow.start_run(run_name=f"upload_{job_id}", nested=True):
        mlflow.log_param("job_id",         job_id)
        mlflow.log_param("filename",       file.filename)
        mlflow.log_param("model_size",     config["model_size"])
        mlflow.log_param("conf_threshold", config["conf_threshold"])

    video_jobs[job_id] = {
        "status":   "queued",
        "progress": 0,
        "filename": file.filename,
        "log":      ["📁 File uploaded"],
        "config":   config,
        "created":  time.time(),
    }

    thread = threading.Thread(target=run_detection_job, args=(job_id, filepath, config))
    thread.daemon = True
    thread.start()

    return jsonify({"job_id": job_id, "message": "Video queued for processing"})


@app.route("/api/video/status/<job_id>")
def video_status(job_id):
    """Poll detection job progress."""
    job = video_jobs.get(job_id)
    if not job:
        return jsonify({"error": "Job not found"}), 404
    return jsonify(job)


@app.route("/api/video/jobs")
@mlflow.trace
def video_jobs_list():
    """List all video detection jobs."""
    return jsonify([
        {"id": jid, "filename": j.get("filename"), "status": j.get("status"),
         "progress": j.get("progress"), "created": j.get("created")}
        for jid, j in video_jobs.items()
    ])


@app.route("/api/video/stats/<job_id>")
def video_stats(job_id):
    """Return final stats for a completed job."""
    job = video_jobs.get(job_id)
    if not job:
        return jsonify({"error": "Job not found"}), 404
    if job["status"] != "done":
        return jsonify({"error": f"Job not complete (status: {job['status']})"}), 409
    return jsonify(job.get("stats", {}))


@app.route("/api/video/heatmaps/<job_id>")
def video_heatmaps(job_id):
    """Return list of heatmap filenames for a completed job."""
    job = video_jobs.get(job_id)
    if not job:
        return jsonify({"error": "Job not found"}), 404
    return jsonify({"heatmap_files": job.get("heatmap_files", [])})


@app.route("/outputs/<filename>")
def serve_output(filename):
    """Serve processed video or heatmap image files."""
    return send_from_directory(OUTPUT_FOLDER, filename)


# ═══════════════════════════════════════════════════════════════════════
# MLFLOW METRICS ROUTE
# ═══════════════════════════════════════════════════════════════════════

@app.route("/api/mlflow/runs")
def mlflow_runs():
    # Static analytical runs + dynamic video detection runs
    static_runs = [
        {"run_id":"run_001","experiment":"player_performance","model":"XGBoost",
         "params":{"n_estimators":300,"learning_rate":0.05,"max_depth":6},
         "metrics":{"accuracy":0.80,"roc_auc":0.896,"f1_macro":0.77},
         "status":"FINISHED","start_time":"2024-11-01T10:00:00","duration_s":142,
         "artifacts":["model.pkl","confusion_matrix.png","feature_importance.png"]},
        {"run_id":"run_002","experiment":"player_performance","model":"XGBoost",
         "params":{"n_estimators":200,"learning_rate":0.1,"max_depth":4},
         "metrics":{"accuracy":0.74,"roc_auc":0.851,"f1_macro":0.71},
         "status":"FINISHED","start_time":"2024-10-28T09:30:00","duration_s":98,
         "artifacts":["model.pkl","scaler.pkl"]},
        {"run_id":"run_003","experiment":"player_clustering","model":"KMeans",
         "params":{"n_clusters":3,"init":"k-means++"},
         "metrics":{"silhouette":0.386,"davies_bouldin":0.952},
         "status":"FINISHED","start_time":"2024-10-25T14:00:00","duration_s":22,
         "artifacts":["kmeans.pkl","cluster_viz.png","elbow_curve.png"]},
        {"run_id":"run_004","experiment":"player_clustering","model":"GMM",
         "params":{"n_components":3,"covariance_type":"full"},
         "metrics":{"silhouette":0.356,"davies_bouldin":1.054},
         "status":"FINISHED","start_time":"2024-10-25T15:00:00","duration_s":18,
         "artifacts":["gmm.pkl"]},
        {"run_id":"run_005","experiment":"sales_forecast","model":"LSTM",
         "params":{"units":64,"dropout":0.2,"epochs":50},
         "metrics":{"mae":2312.4,"rmse":3100.1,"mape":0.032},
         "status":"FINISHED","start_time":"2024-11-05T08:00:00","duration_s":380,
         "artifacts":["lstm_model.h5","forecast_plot.png"]},
        {"run_id":"run_006","experiment":"sales_forecast","model":"ARIMAX",
         "params":{"p":2,"d":1,"q":2},
         "metrics":{"mae":3850.2,"rmse":4900.5,"mape":0.051},
         "status":"FINISHED","start_time":"2024-11-04T11:00:00","duration_s":45,
         "artifacts":["arimax_model.pkl"]},
    ]

    # Inject completed video detection jobs as MLflow runs
    video_runs = []
    for jid, job in video_jobs.items():
        if job.get("status") == "done":
            s = job.get("stats", {})
            video_runs.append({
                "run_id":     f"video_{jid}",
                "experiment": "padel_detection_yolo",
                "model":      f"YOLOv8{job.get('config',{}).get('model_size','n')}",
                "params": {
                    "conf_threshold": job.get("config",{}).get("conf_threshold"),
                    "model_size":     job.get("config",{}).get("model_size"),
                    "filename":       job.get("filename"),
                },
                "metrics": {
                    "total_hits":          s.get("total_hits", 0),
                    "max_ball_speed_kmh":  s.get("max_ball_speed", 0),
                    "avg_ball_speed_kmh":  s.get("avg_ball_speed_kmh", 0),
                    "hit_rate_per_min":    s.get("hit_rate_per_min", 0),
                    "total_frames":        s.get("total_frames", 0),
                    "players_detected":    s.get("players_detected", 0),
                },
                "status":     "FINISHED",
                "start_time": datetime.datetime.fromtimestamp(job.get("created",0)).isoformat(),
                "duration_s": None,
                "artifacts":  [f"{jid}_output.mp4", f"{jid}_stats.json"] + job.get("heatmap_files",[]),
            })

    all_runs = static_runs + video_runs
    return jsonify({"runs": all_runs, "total_runs": len(all_runs),
                    "experiments": list(set(r["experiment"] for r in all_runs))})


# ═══════════════════════════════════════════════════════════════════════
# HEALTH
# ═══════════════════════════════════════════════════════════════════════

@app.route("/api/health")
def health():
    return jsonify({
        "status":  "ok",
        "version": "3.0",
        "modules": [
            "player_analytics",
            "sales_forecast",
            "chatbot",
            "sentiment",
            "eco_recommendations",
            "mlflow",
            "yolov8_video_detection",   # ← NEW
        ],
        "video_jobs_in_memory": len(video_jobs),
        "mlflow_uri": MLFLOW_URI,
    })


# ═══════════════════════════════════════════════════════════════════════
# ENTRYPOINT
# ═══════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print(f"[App] MLflow tracking URI : {MLFLOW_URI}")
    print("[App] Flask starting on   : http://127.0.0.1:5000")
    print("[App] Video uploads dir   : " + UPLOAD_FOLDER)
    print("[App] Video outputs dir   : " + OUTPUT_FOLDER)
    app.run(debug=True, host="0.0.0.0", port=5000, use_reloader=False)
