"""
Neural Palp — Multi-User Cloud-Ready Multimodal Stress Server.

Supports concurrent users from phones/laptops simultaneously:
  - Each browser tab gets an isolated ClientSession (via client_id):
    own calibration, own face stream, own telemetry & own CSV storage.
  - Shared read-only PyTorch models (FusionNet, PhysioNet v1, FacialNet)
    protected by a thread-safe inference lock.
  - Shared Firebase wearable stream (/sensors @ 4 Hz) for whichever user
    is wearing the physical band.
  - All completed sessions save locally in user_sessions/ AND sync to Firebase.

Usage:
    python app.py
"""

import os
import sys
import csv
import json
import time
import base64
import threading
from datetime import datetime
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from flask import Flask, render_template, Response, jsonify, request, send_file

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
from models.fusion_model import FusionNet

try:
    import firebase_admin
    from firebase_admin import credentials, db
    HAS_FIREBASE = True
except ImportError:
    HAS_FIREBASE = False


# ═══════════════════════════════════════════════════════════════
# Configuration & Storage Paths
# ═══════════════════════════════════════════════════════════════
FIREBASE_DB_URL = "https://wrist-band-6b8e4-default-rtdb.asia-southeast1.firebasedatabase.app/"
MIN_WARMUP_SAMPLES = 20
CALIBRATION_SECONDS = 8.0
SESSIONS_ROOT = Path("user_sessions")
SESSIONS_ROOT.mkdir(exist_ok=True)
HISTORY_CSV = SESSIONS_ROOT / "sessions_history.csv"
HISTORY_HEADERS = [
    "SessionID", "Timestamp", "Name", "Age", "Gender", "Activity",
    "MedicalHistory", "DurationSec", "Samples", "Photos",
    "MeanCalibratedStressPct", "PhysioConfPct", "FacialConfPct",
    "FinalStressLevel", "Engine", "CsvPath"
]

app = Flask(__name__)


def delta_to_stress_pct(delta_logit):
    """Convert calibrated logit delta (current - personal baseline) to 0..100%."""
    pct = 22.0 + 26.0 * float(delta_logit)
    return float(max(3.0, min(99.0, pct)))


def map_stress_level_and_guidance(stress_pct, activity="Resting / Sitting", medical=None, calibrating=False):
    """Map calibrated stress % to LOW / MEDIUM / HIGH and Automated Wellness Guidance."""
    if calibrating:
        return (
            "CALIBRATING",
            "Calibrating your personal calm baseline...",
            "Sit comfortably and look naturally at the camera for a few seconds."
        )

    medical = medical or []
    has_heart = any("Heart" in m for m in medical)
    has_resp = any("Respiratory" in m for m in medical)

    high_thr = 72.0 if "Running" in activity else (68.0 if "Walking" in activity else 64.0)
    med_thr = 48.0 if "Running" in activity else (45.0 if "Walking" in activity else 42.0)

    if stress_pct >= high_thr:
        level = "HIGH"
        alert = "Elevated stress detected!"
        if has_heart or has_resp:
            rec = "Pause current task immediately, sit upright, and take slow controlled breaths for 3 minutes. Avoid overexertion."
        else:
            rec = "Take a 2-minute deep breathing break, relax your shoulders, and step away from your screen."
    elif stress_pct >= med_thr:
        level = "MEDIUM"
        alert = "Moderate stress / arousal detected."
        rec = "Take a 2-minute deep breathing break and hydrate to prevent stress buildup."
    else:
        level = "LOW"
        alert = "Stress levels are within normal baseline."
        rec = "Maintain steady posture and take short periodic breaks."

    return level, alert, rec


# ═══════════════════════════════════════════════════════════════
# Per-User Isolated Session State
# ═══════════════════════════════════════════════════════════════
class ClientSession:
    def __init__(self, client_id):
        self.client_id = client_id
        self.lock = threading.Lock()
        self.last_seen = time.time()
        self.browser_cam_last_seen = 0.0
        self.last_raw_frame = None
        self._last_bbox = None

        self.use_wearable = True
        self.owned_session_ids = set()
        self.sensor_buffer = deque(maxlen=config.WINDOW_SIZE)
        self.stress_pct_history = deque(maxlen=8)
        self.physio_conf_history = deque(maxlen=8)
        self.facial_conf_history = deque(maxlen=8)

        # Calibration state
        self.calibrating = False
        self.calib_start_time = 0.0
        self.calib_facial_logits = []
        self.calib_fusion_logits = []
        self.calib_physio_logits = []
        self.calib_gsr_vals = []
        self.base_facial_logit = None
        self.base_fusion_logit = None
        self.base_physio_logit = None
        self.base_gsr = None

        # Active recording state
        self.monitoring = False
        self.session_info = None
        self.session_csv_path = None
        self.session_photos_dir = None
        self.session_start_time = 0.0
        self.session_last_photo = 0.0
        self.session_samples = 0
        self.session_photos = 0
        self.session_stress_pcts = []
        self.session_physio_confs = []
        self.session_facial_confs = []
        self.session_rows_mem = []

        self.telemetry_state = {
            "face_detected": False,
            "lighting": "Checking",
            "motion": "Stable",
            "calibrating": False,
            "calib_remaining": 0,
            "stress_level": "LOW",
            "stress_pct": 22.0,
            "physio_conf": 0.0,
            "facial_conf": 0.0,
            "alert": "Waiting for telemetry...",
            "recommendation": "Sit comfortably in front of the camera.",
            "engine": "Initializing",
        }


# Trained FusionNet checkpoint published as a GitHub Release asset (v1.0).
DEFAULT_FUSION_CHECKPOINT_URL = (
    "https://github.com/Yuvi-Sharma07/Neural-Palp-Multimodal-Stress-Detection-System"
    "/releases/download/v1.0/fusion_best.pth"
)


def ensure_fusion_checkpoint():
    """
    Make sure the trained FusionNet checkpoint exists before the app starts.

    Checkpoints are not stored in git. If the file is missing and the
    FUSION_CHECKPOINT_URL environment variable is set, download it once from
    there; by default the v1.0 GitHub Release asset is used. Set the variable
    to an empty string to disable the download.
    """
    ckpt = config.FUSION_CHECKPOINT
    if os.path.isfile(ckpt):
        return
    url = os.environ.get("FUSION_CHECKPOINT_URL", DEFAULT_FUSION_CHECKPOINT_URL).strip()
    if not url:
        sys.exit(
            f"\n  [ERROR] Model checkpoint not found: {ckpt}\n"
            "  Either place 'fusion_best.pth' in the 'checkpoints/' folder\n"
            "  (before 'docker build'), or set the FUSION_CHECKPOINT_URL\n"
            "  environment variable to a direct download link for it.\n"
        )
    print(f"  [INIT] Checkpoint missing, downloading it (~50 MB) from {url} ...")
    os.makedirs(os.path.dirname(ckpt), exist_ok=True)
    try:
        # Writes to a temp file and renames, so a failed download leaves no partial file
        torch.hub.download_url_to_file(url, ckpt, progress=False)
    except Exception as e:
        sys.exit(f"\n  [ERROR] Could not download checkpoint from FUSION_CHECKPOINT_URL: {e}\n")
    print(f"  [OK] Checkpoint saved to {ckpt}")


# ═══════════════════════════════════════════════════════════════
# Core Engine: Shared Models + Firebase + Concurrent Clients
# ═══════════════════════════════════════════════════════════════
class NeuralPalpEngine:
    def __init__(self):
        self.device = config.DEVICE
        ensure_fusion_checkpoint()
        print(f"  [INIT] Loading FusionNet on {self.device}...")
        self.fusion_model = FusionNet(
            num_physio_channels=len(config.PHYSIO_FEATURES),
            num_survey_features=config.SURVEY_FEATURE_DIM,
            physio_classes=config.PHYSIO_NUM_CLASSES,
            facial_classes=config.FACIAL_NUM_CLASSES,
            fusion_classes=config.FUSION_NUM_CLASSES,
            freeze_submodels=False,
            pretrained_backbone=False,  # checkpoint below overwrites it; no download
        ).to(self.device)
        self.fusion_model.load_state_dict(
            torch.load(config.FUSION_CHECKPOINT, map_location=self.device, weights_only=True)
        )
        self.fusion_model.eval()
        self.physio_model = self.fusion_model.physio_model
        self.facial_model = self.fusion_model.facial_model
        self.zero_survey = torch.zeros((1, config.SURVEY_FEATURE_DIM), device=self.device)
        print("  [OK] FusionNet, PhysioNet & FacialNet ready.")

        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self.face_cascade = cv2.CascadeClassifier(cascade_path)

        self.model_lock = threading.Lock()
        self.clients_lock = threading.Lock()
        self.history_lock = threading.Lock()
        self.clients = {}

        # Shared Wearable (Firebase) State
        self.sensor_lock = threading.Lock()
        self.latest_raw = {"gsr": 0.0, "temp": 0.0, "ax": 0.0, "ay": 0.0, "az": 0.0, "bpm": 0.0}
        self.acc_mag_history = deque(maxlen=20)
        self.current_motion = "Stable"
        self.firebase_connected = False

        # Shared Local Camera (used only by localhost client)
        self.camera_connected = False
        self.latest_frame_jpeg = None
        self.running = False
        self.firebase_ref = None
        self.sessions_fb_ref = None
        self.cap = None

    def get_client(self, client_id):
        cid = str(client_id or "default")[:64]
        with self.clients_lock:
            if cid not in self.clients:
                self.clients[cid] = ClientSession(cid)
            cs = self.clients[cid]
            cs.last_seen = time.time()
            return cs

    def start(self):
        self.running = True
        self.connect_firebase()
        if os.environ.get("DISABLE_LOCAL_CAMERA", "0") != "1":
            self.open_camera()
        threading.Thread(target=self._firebase_loop, daemon=True).start()
        threading.Thread(target=self._local_camera_loop, daemon=True).start()
        threading.Thread(target=self._recording_loop, daemon=True).start()

    def stop(self):
        self.running = False
        with self.clients_lock:
            cids = [cid for cid, cs in self.clients.items() if cs.monitoring]
        for cid in cids:
            self.stop_session(cid)
        if self.cap is not None:
            self.cap.release()

    def _load_firebase_credential(self):
        env_json = os.environ.get("FIREBASE_SERVICE_ACCOUNT_JSON", "").strip()
        if env_json:
            return credentials.Certificate(json.loads(env_json))
        key_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "serviceAccountKey.json")
        if not os.path.exists(key_path):
            key_path = "serviceAccountKey.json"
        if os.path.exists(key_path):
            return credentials.Certificate(key_path)
        return None

    def connect_firebase(self):
        if not HAS_FIREBASE:
            self.firebase_connected = False
            return False
        try:
            cred = self._load_firebase_credential()
            if cred is None:
                self.firebase_connected = False
                return False
            if not firebase_admin._apps:
                firebase_admin.initialize_app(cred, {"databaseURL": FIREBASE_DB_URL})
            self.firebase_ref = db.reference("sensors")
            self.sessions_fb_ref = db.reference("user_sessions")
            data = self.firebase_ref.get()
            if isinstance(data, dict):
                self._push_sensor_data(data)
                self.firebase_connected = True
                print(f"  [OK] Firebase wearable connected (GSR={self.latest_raw['gsr']})")
                return True
        except Exception as e:
            print(f"  [WARN] Firebase offline: {e}")
        self.firebase_connected = False
        return False

    def _push_sensor_data(self, data):
        mpu = data.get("mpu", {})
        if not isinstance(mpu, dict):
            mpu = {}
        gsr = float(data.get("gsr", 0))
        temp = float(data.get("temperature", 25.0))
        ax = float(mpu.get("ax", 0))
        ay = float(mpu.get("ay", 0))
        az = float(mpu.get("az", 0))
        mag = float(np.sqrt(ax * ax + ay * ay + az * az))
        vec = np.array([-gsr, 0.0, temp, ax, ay, az], dtype=np.float32)

        with self.sensor_lock:
            bpm = float(data.get("bpm", 0) or 0)
            self.latest_raw = {"gsr": gsr, "temp": temp, "ax": ax, "ay": ay, "az": az, "bpm": bpm}
            self.acc_mag_history.append(mag)
            self.current_motion = (
                "Active" if (len(self.acc_mag_history) >= 5 and np.std(self.acc_mag_history) > 900.0) else "Stable"
            )

        with self.clients_lock:
            active_clients = [cs for cs in self.clients.values() if cs.monitoring and cs.use_wearable]
        for cs in active_clients:
            with cs.lock:
                cs.sensor_buffer.append(vec)
                cs.telemetry_state["motion"] = self.current_motion

    def _firebase_loop(self):
        while self.running:
            t0 = time.time()
            if self.firebase_connected and self.firebase_ref is not None:
                try:
                    data = self.firebase_ref.get()
                    if isinstance(data, dict):
                        self._push_sensor_data(data)
                except Exception:
                    pass
            dt = time.time() - t0
            if dt < 0.25:
                time.sleep(0.25 - dt)

    def open_camera(self):
        for backend in [cv2.CAP_DSHOW, None]:
            for idx in [0, 1, 2]:
                cap = cv2.VideoCapture(idx, backend) if backend is not None else cv2.VideoCapture(idx)
                if cap.isOpened():
                    ret, frame = cap.read()
                    if ret and frame is not None:
                        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                        self.cap = cap
                        self.camera_connected = True
                        print(f"  [OK] Local webcam ready (device {idx})")
                        return True
                    cap.release()
        print("  [INFO] No local webcam found — browser webcam (getUserMedia) ready.")
        self.camera_connected = False
        return False

    def _get_physio_tensor(self, cs):
        with cs.lock:
            n = len(cs.sensor_buffer)
            if not (self.firebase_connected and cs.use_wearable) or n < MIN_WARMUP_SAMPLES:
                return None, n
            arr = np.array(cs.sensor_buffer, dtype=np.float32)

        if arr.shape[0] < config.WINDOW_SIZE:
            pad_len = config.WINDOW_SIZE - arr.shape[0]
            pad_block = np.repeat(arr[:1], pad_len, axis=0)
            arr = np.vstack([pad_block, arr])

        mean = arr.mean(axis=0, keepdims=True)
        std = arr.std(axis=0, keepdims=True)
        std = np.where(std < 1e-6, 1.0, std)
        normed = (arr - mean) / std
        normed[:, 1] = 0.0
        return torch.from_numpy(normed.T).unsqueeze(0).to(self.device), n

    def _finalize_calibration_if_ready(self, cs, now):
        if not cs.calibrating:
            return
        if (now - cs.calib_start_time) >= CALIBRATION_SECONDS and len(cs.calib_facial_logits) >= 3:
            cs.base_facial_logit = float(np.median(cs.calib_facial_logits))
            if cs.calib_fusion_logits:
                cs.base_fusion_logit = float(np.median(cs.calib_fusion_logits))
            if cs.calib_physio_logits:
                cs.base_physio_logit = float(np.median(cs.calib_physio_logits))
            if cs.calib_gsr_vals:
                cs.base_gsr = float(np.median(cs.calib_gsr_vals))
            cs.calibrating = False

    def process_frame_for_client(self, cs, frame):
        """Thread-safe inference updating ONLY the specified ClientSession."""
        now = time.time()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        brightness = float(np.mean(gray))
        lighting = "Sufficient" if brightness >= 55.0 else "Low Light"

        physio_t, buf_n = self._get_physio_tensor(cs)

        with self.model_lock:
            faces = self.face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(45, 45))
            p_logit = None
            if physio_t is not None:
                with torch.no_grad():
                    p_lg = self.physio_model(physio_t, self.zero_survey)[0]
                p_logit = float(p_lg[1] - p_lg[0])

            fa_logit = None
            fu_logit = None
            bbox = None
            if len(faces) > 0:
                idx = int(np.argmax([w * h for (_, _, w, h) in faces]))
                x, y, w, h = faces[idx]
                bbox = (int(x), int(y), int(x + w), int(y + h))
                face_crop = gray[y:y + h, x:x + w]
                face_resized = cv2.resize(face_crop, (48, 48), interpolation=cv2.INTER_AREA)
                face_float = face_resized.astype(np.float32) / 255.0
                face_t = torch.from_numpy(face_float).unsqueeze(0).unsqueeze(0).to(self.device)

                with torch.no_grad():
                    fa_lg = self.facial_model(face_t)[0]
                    fa_logit = float(fa_lg[1] - fa_lg[0])
                    if physio_t is not None:
                        fu_lg = self.fusion_model(physio_t, self.zero_survey, face_t)[0]
                        fu_logit = float(fu_lg[1] - fu_lg[0])

        with self.sensor_lock:
            cur_gsr = self.latest_raw["gsr"]
            cur_motion = self.current_motion

        if bbox is not None and fa_logit is not None:
            if fu_logit is not None:
                engine_name = "FusionNet (Wearable + Webcam)"
            elif self.firebase_connected and cs.use_wearable:
                engine_name = f"FacialNet (Warming Wearable {buf_n}/{MIN_WARMUP_SAMPLES})"
            else:
                engine_name = "FacialNet (Webcam Only)"

            with cs.lock:
                if cs.calibrating:
                    cs.calib_facial_logits.append(fa_logit)
                    if fu_logit is not None:
                        cs.calib_fusion_logits.append(fu_logit)
                    if p_logit is not None:
                        cs.calib_physio_logits.append(p_logit)
                    if self.firebase_connected and cs.use_wearable and cur_gsr > 0:
                        cs.calib_gsr_vals.append(cur_gsr)
                    self._finalize_calibration_if_ready(cs, now)

                fa_delta = (fa_logit - cs.base_facial_logit) if cs.base_facial_logit is not None else 0.0
                facial_score = delta_to_stress_pct(fa_delta)

                if p_logit is not None:
                    if cs.base_physio_logit is None:
                        cs.base_physio_logit = p_logit
                    if cs.base_gsr is None and cur_gsr > 0:
                        cs.base_gsr = cur_gsr
                    p_delta = p_logit - cs.base_physio_logit
                    gsr_shift = ((cs.base_gsr - cur_gsr) / max(cs.base_gsr, 200.0)) * 5.0 if cs.base_gsr else 0.0
                    physio_score = delta_to_stress_pct(0.55 * p_delta + 0.45 * gsr_shift)
                else:
                    physio_score = 0.0

                if fu_logit is not None:
                    if cs.base_fusion_logit is None:
                        cs.base_fusion_logit = fu_logit
                    fu_delta = fu_logit - cs.base_fusion_logit
                    gsr_shift = ((cs.base_gsr - cur_gsr) / max(cs.base_gsr, 200.0)) * 5.0 if cs.base_gsr else 0.0
                    raw_stress_pct = delta_to_stress_pct(0.70 * fu_delta + 0.30 * gsr_shift)
                else:
                    raw_stress_pct = facial_score

                cs.facial_conf_history.append(facial_score)
                if physio_t is not None:
                    cs.physio_conf_history.append(physio_score)
                cs.stress_pct_history.append(raw_stress_pct)

                avg_stress_pct = float(np.mean(cs.stress_pct_history))
                avg_facial = float(np.mean(cs.facial_conf_history))
                avg_physio = float(np.mean(cs.physio_conf_history)) if cs.physio_conf_history else 0.0

                act = cs.session_info["activity"] if cs.session_info else "Resting / Sitting"
                med = cs.session_info["medical_list"] if cs.session_info else []
                calib_rem = max(0, int(np.ceil(CALIBRATION_SECONDS - (now - cs.calib_start_time)))) if cs.calibrating else 0
                level, alert, rec = map_stress_level_and_guidance(avg_stress_pct, act, med, cs.calibrating)

                cs._last_bbox = bbox
                cs.last_raw_frame = frame.copy()
                cs.telemetry_state.update({
                    "face_detected": True,
                    "lighting": lighting,
                    "motion": cur_motion if cs.use_wearable else "N/A",
                    "calibrating": cs.calibrating,
                    "calib_remaining": calib_rem,
                    "stress_level": level,
                    "stress_pct": round(avg_stress_pct, 1),
                    "physio_conf": round(avg_physio, 1),
                    "facial_conf": round(avg_facial, 1),
                    "alert": alert,
                    "recommendation": rec,
                    "engine": engine_name,
                })
        else:
            with cs.lock:
                cs._last_bbox = None
                cs.last_raw_frame = frame.copy()
                calib_rem = max(0, int(np.ceil(CALIBRATION_SECONDS - (now - cs.calib_start_time)))) if cs.calibrating else 0
                cs.telemetry_state.update({
                    "face_detected": False,
                    "lighting": lighting,
                    "motion": cur_motion if cs.use_wearable else "N/A",
                    "calibrating": cs.calibrating,
                    "calib_remaining": calib_rem,
                    "alert": "Face not detected — please look towards the webcam.",
                    "recommendation": "Center your face in good lighting so FacialNet & FusionNet can run.",
                })

    def process_browser_frame_b64(self, client_id, data_url):
        if "," in data_url:
            data_url = data_url.split(",", 1)[1]
        img_bytes = base64.b64decode(data_url)
        arr = np.frombuffer(img_bytes, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if frame is None:
            return {"ok": False, "error": "Invalid frame"}
        cs = self.get_client(client_id)
        cs.browser_cam_last_seen = time.time()
        self.process_frame_for_client(cs, frame)
        with cs.lock:
            return {"ok": True, "bbox": cs._last_bbox, "telemetry": dict(cs.telemetry_state)}

    def _local_camera_loop(self):
        """Feeds local OpenCV webcam ONLY to the local client ('local') if active."""
        last_infer_time = 0.0
        while self.running:
            if not (self.camera_connected and self.cap is not None):
                time.sleep(0.25)
                continue

            ret, frame = self.cap.read()
            if not ret or frame is None:
                time.sleep(0.05)
                continue

            with self.clients_lock:
                local_clients = [
                    cs for cs in self.clients.values()
                    if cs.monitoring and (time.time() - cs.browser_cam_last_seen) > 3.0
                ]

            now = time.time()
            target_cs = local_clients[0] if local_clients else None
            if target_cs is not None and (now - last_infer_time) >= 0.16:
                last_infer_time = now
                self.process_frame_for_client(target_cs, frame)

            display = frame.copy()
            if target_cs is not None:
                with target_cs.lock:
                    bbox = target_cs._last_bbox
                    lvl = target_cs.telemetry_state["stress_level"]
                    pct = target_cs.telemetry_state["stress_pct"]
                if bbox is not None:
                    x1, y1, x2, y2 = bbox
                    if lvl == "CALIBRATING":
                        color = (245, 175, 50)
                        lbl = "CALIBRATING BASELINE..."
                    else:
                        color = (0, 60, 235) if lvl == "HIGH" else ((0, 175, 245) if lvl == "MEDIUM" else (34, 197, 94))
                        lbl = f"STRESS: {lvl} ({pct:.0f}%)"
                    cv2.rectangle(display, (x1, y1), (x2, y2), color, 2)
                    sz = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.58, 2)[0]
                    cv2.rectangle(display, (x1, max(0, y1 - sz[1] - 12)), (x1 + sz[0] + 10, y1), color, -1)
                    cv2.putText(display, lbl, (x1 + 5, max(16, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2)

            _, jpg = cv2.imencode(".jpg", display, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
            with self.sensor_lock:
                self.latest_frame_jpeg = jpg.tobytes()
            time.sleep(0.03)

    def _recording_loop(self):
        """4 Hz logger recording each active ClientSession independently."""
        while self.running:
            t0 = time.time()
            with self.clients_lock:
                active = [cs for cs in self.clients.values() if cs.monitoring and cs.session_csv_path is not None]
                # Prune stale idle non-monitoring clients (> 30 min)
                stale = [
                    cid for cid, cs in self.clients.items()
                    if not cs.monitoring and (t0 - cs.last_seen) > 1800
                ]
                for cid in stale:
                    del self.clients[cid]

            with self.sensor_lock:
                raw = dict(self.latest_raw)

            for cs in active:
                with cs.lock:
                    tel = dict(cs.telemetry_state)
                    frame_copy = cs.last_raw_frame.copy() if cs.last_raw_frame is not None else None
                    use_w = cs.use_wearable
                    csv_path = cs.session_csv_path
                    photos_dir = cs.session_photos_dir

                photo_file = "N/A"
                if frame_copy is not None and (t0 - cs.session_last_photo) >= 10.0:
                    cs.session_photos += 1
                    photo_file = f"photo_{cs.session_photos:03d}.jpg"
                    cv2.imwrite(str(photos_dir / photo_file), frame_copy)
                    cs.session_last_photo = t0

                ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
                row = [
                    ts,
                    raw["gsr"] if use_w else 0,
                    raw["bpm"] if use_w else 0,
                    raw["temp"] if use_w else 0,
                    raw["ax"] if use_w else 0,
                    raw["ay"] if use_w else 0,
                    raw["az"] if use_w else 0,
                    tel["stress_level"], tel["stress_pct"], tel["physio_conf"], tel["facial_conf"],
                    tel["engine"], photo_file
                ]
                with open(csv_path, "a", newline="", encoding="utf-8") as f:
                    csv.writer(f).writerow(row)

                with cs.lock:
                    cs.session_rows_mem.append(row)
                    cs.session_samples += 1
                    if tel["face_detected"] and not tel["calibrating"]:
                        cs.session_stress_pcts.append(tel["stress_pct"])
                        cs.session_facial_confs.append(tel["facial_conf"])
                    if tel["physio_conf"] > 0 and not tel["calibrating"]:
                        cs.session_physio_confs.append(tel["physio_conf"])

            dt = time.time() - t0
            if dt < 0.25:
                time.sleep(0.25 - dt)

    def start_calibration(self, client_id):
        cs = self.get_client(client_id)
        with cs.lock:
            cs.calibrating = True
            cs.calib_start_time = time.time()
            cs.calib_facial_logits = []
            cs.calib_fusion_logits = []
            cs.calib_physio_logits = []
            cs.calib_gsr_vals = []
            cs.base_facial_logit = None
            cs.base_fusion_logit = None
            cs.base_physio_logit = None
            cs.base_gsr = None
            cs.stress_pct_history.clear()
        return {"ok": True}

    def start_session(self, client_id, name, age="", gender="", activity="Resting / Sitting", medical=None, use_wearable=True):
        cs = self.get_client(client_id)
        medical = medical if isinstance(medical, list) else [str(medical or "None / Other")]
        if not medical:
            medical = ["None / Other"]

        if cs.monitoring:
            self.stop_session(client_id)

        safe_name = "".join(c if c.isalnum() or c in "_-" else "_" for c in name.strip()) or "User"
        ts_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:18]
        session_id = f"{safe_name}_{ts_id}"
        sess_dir = SESSIONS_ROOT / session_id
        photos_dir = sess_dir / "photos"
        photos_dir.mkdir(parents=True, exist_ok=True)

        csv_path = sess_dir / "session_telemetry.csv"
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([
                "Timestamp", "GSR", "BPM", "Temperature", "AccX", "AccY", "AccZ",
                "StressLevel", "StressPct", "PhysioStressPct", "FacialStressPct", "Engine", "PhotoFile"
            ])

        with cs.lock:
            cs.owned_session_ids.add(session_id)
            cs.use_wearable = bool(use_wearable)
            cs.sensor_buffer.clear()
            cs.stress_pct_history.clear()
            cs.physio_conf_history.clear()
            cs.facial_conf_history.clear()
            cs.session_info = {
                "session_id": session_id,
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "name": name.strip() or "User",
                "age": str(age).strip() if age not in (None, "") else "-",
                "gender": str(gender).strip() if gender not in (None, "") else "-",
                "activity": activity,
                "medical_list": medical,
                "medical_str": ", ".join(medical),
            }
            cs.session_csv_path = csv_path
            cs.session_photos_dir = photos_dir
            cs.session_start_time = time.time()
            cs.session_last_photo = 0.0
            cs.session_samples = 0
            cs.session_photos = 0
            cs.session_stress_pcts = []
            cs.session_physio_confs = []
            cs.session_facial_confs = []
            cs.session_rows_mem = []
            cs.monitoring = True

        self.start_calibration(client_id)
        return {"ok": True, "session_id": session_id, "context": cs.session_info}

    def _sync_session_to_firebase(self, meta_dict, rows_list):
        if self.sessions_fb_ref is None:
            return
        try:
            csv_header = "Timestamp,GSR,BPM,Temperature,AccX,AccY,AccZ,StressLevel,StressPct,PhysioStressPct,FacialStressPct,Engine,PhotoFile"
            csv_lines = [csv_header] + [",".join(str(x) for x in r) for r in rows_list]
            payload = dict(meta_dict)
            payload["telemetry_csv"] = "\n".join(csv_lines)
            self.sessions_fb_ref.child(meta_dict["SessionID"]).set(payload)
        except Exception as e:
            print(f"  [WARN] Firebase session sync failed: {e}")

    def stop_session(self, client_id):
        cs = self.get_client(client_id)
        with cs.lock:
            if not cs.monitoring:
                return {"ok": False, "error": "No active monitoring session."}
            cs.monitoring = False
            cs.calibrating = False
            info = dict(cs.session_info)
            duration = round(time.time() - cs.session_start_time, 1)
            mean_stress = round(float(np.mean(cs.session_stress_pcts)), 1) if cs.session_stress_pcts else 22.0
            mean_p_conf = round(float(np.mean(cs.session_physio_confs)), 1) if cs.session_physio_confs else 0.0
            mean_f_conf = round(float(np.mean(cs.session_facial_confs)), 1) if cs.session_facial_confs else 0.0
            samples = cs.session_samples
            photos = cs.session_photos
            csv_path = cs.session_csv_path
            rows_copy = list(cs.session_rows_mem)
            use_w = cs.use_wearable
            cs.session_info = None

        level, alert, rec = map_stress_level_and_guidance(
            mean_stress, info["activity"], info["medical_list"], False
        )
        engine_used = "FusionNet (Wearable + Webcam)" if (self.firebase_connected and use_w) else "FacialNet (Webcam Only)"

        row_values = [
            info["session_id"], info["timestamp"], info["name"], info["age"], info["gender"],
            info["activity"], info["medical_str"], duration, samples, photos,
            mean_stress, mean_p_conf, mean_f_conf, level, engine_used, str(csv_path)
        ]

        with self.history_lock:
            write_header = not HISTORY_CSV.exists()
            with open(HISTORY_CSV, "a", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                if write_header:
                    writer.writerow(HISTORY_HEADERS)
                writer.writerow(row_values)

        meta_dict = dict(zip(HISTORY_HEADERS, row_values))
        threading.Thread(target=self._sync_session_to_firebase, args=(meta_dict, rows_copy), daemon=True).start()

        return {
            "ok": True,
            "session_id": info["session_id"],
            "name": info["name"],
            "activity": info["activity"],
            "medical": info["medical_str"],
            "duration_sec": duration,
            "samples": samples,
            "photos": photos,
            "mean_stress_pct": mean_stress,
            "physio_conf": mean_p_conf,
            "facial_conf": mean_f_conf,
            "stress_level": level,
            "alert": alert,
            "recommendation": rec,
            "csv_path": str(csv_path),
        }

    def get_all_sessions(self):
        by_id = {}
        with self.history_lock:
            if HISTORY_CSV.exists():
                with open(HISTORY_CSV, "r", encoding="utf-8") as f:
                    for r in csv.DictReader(f):
                        by_id[r["SessionID"]] = r

        if self.sessions_fb_ref is not None:
            try:
                fb_data = self.sessions_fb_ref.get()
                if isinstance(fb_data, dict):
                    for sid, val in fb_data.items():
                        if isinstance(val, dict) and sid not in by_id:
                            by_id[sid] = {k: val.get(k, "") for k in HISTORY_HEADERS}
            except Exception:
                pass

        return sorted(by_id.values(), key=lambda r: str(r.get("Timestamp", "")), reverse=True)

    def get_session_csv_bytes(self, session_id):
        safe_id = os.path.basename(session_id)
        csv_path = SESSIONS_ROOT / safe_id / "session_telemetry.csv"
        if csv_path.exists():
            return csv_path.read_text(encoding="utf-8")
        if self.sessions_fb_ref is not None:
            try:
                val = self.sessions_fb_ref.child(safe_id).get()
                if isinstance(val, dict) and "telemetry_csv" in val:
                    return val["telemetry_csv"]
            except Exception:
                pass
        return None

    def get_status_payload(self, client_id):
        cs = self.get_client(client_id)
        with self.sensor_lock:
            raw = dict(self.latest_raw)
        with cs.lock:
            elapsed = int(time.time() - cs.session_start_time) if cs.monitoring else 0
            browser_cam_active = (time.time() - cs.browser_cam_last_seen) < 3.0
            return {
                "client_id": cs.client_id,
                "monitoring": cs.monitoring,
                "session_info": cs.session_info,
                "elapsed_sec": elapsed,
                "samples_collected": cs.session_samples if cs.monitoring else 0,
                "photos_collected": cs.session_photos if cs.monitoring else 0,
                "firebase_connected": self.firebase_connected and cs.use_wearable,
                "wearable_online": self.firebase_connected,
                "camera_connected": self.camera_connected or browser_cam_active,
                "use_browser_camera": not self.camera_connected,
                "buffer_count": len(cs.sensor_buffer),
                "buffer_target": config.WINDOW_SIZE,
                "sensors": raw,
                "telemetry": dict(cs.telemetry_state),
            }


engine = NeuralPalpEngine()


# ═══════════════════════════════════════════════════════════════
# Flask Routes
# ═══════════════════════════════════════════════════════════════
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/video_feed")
def video_feed():
    def generate():
        while True:
            with engine.sensor_lock:
                frame_bytes = engine.latest_frame_jpeg
            if frame_bytes is not None:
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
                )
            time.sleep(0.05)

    return Response(generate(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/api/frame", methods=["POST"])
def api_frame():
    data = request.get_json(silent=True) or {}
    img_b64 = data.get("image")
    if not img_b64:
        return jsonify({"ok": False, "error": "No image provided"}), 400
    cid = data.get("client_id", "default")
    return jsonify(engine.process_browser_frame_b64(cid, img_b64))


@app.route("/api/status")
def api_status():
    cid = request.args.get("client_id", "default")
    return jsonify(engine.get_status_payload(cid))


@app.route("/api/session/start", methods=["POST"])
def api_session_start():
    data = request.get_json(silent=True) or {}
    return jsonify(engine.start_session(
        client_id=data.get("client_id", "default"),
        name=data.get("name", "User"),
        age=data.get("age", ""),
        gender=data.get("gender", ""),
        activity=data.get("activity", "Resting / Sitting"),
        medical=data.get("medical", ["None / Other"]),
        use_wearable=data.get("use_wearable", True),
    ))


@app.route("/api/session/stop", methods=["POST"])
def api_session_stop():
    data = request.get_json(silent=True) or {}
    return jsonify(engine.stop_session(data.get("client_id", "default")))


@app.route("/api/calibrate", methods=["POST"])
def api_calibrate():
    data = request.get_json(silent=True) or {}
    return jsonify(engine.start_calibration(data.get("client_id", "default")))


@app.route("/api/reconnect_firebase", methods=["POST"])
def api_reconnect_firebase():
    ok = engine.connect_firebase()
    return jsonify({"ok": ok, "firebase_connected": ok})


def _is_local_admin_request():
    """True only when accessed directly from the host laptop (not via Cloudflare tunnel)."""
    if request.headers.get("Cf-Connecting-Ip") or request.headers.get("X-Forwarded-For") or request.headers.get("X-Forwarded-Host"):
        return False
    host = (request.host or "").split(":")[0].lower()
    return host in ("127.0.0.1", "localhost") and request.remote_addr in ("127.0.0.1", "::1")


@app.route("/api/sessions")
def api_sessions():
    all_rows = engine.get_all_sessions()
    if _is_local_admin_request():
        return jsonify({"is_admin": True, "sessions": all_rows})

    cid = request.args.get("client_id", "")
    cs = engine.get_client(cid) if cid else None
    owned = set(cs.owned_session_ids) if cs else set()
    filtered = [r for r in all_rows if r.get("SessionID") in owned]
    return jsonify({"is_admin": False, "sessions": filtered})


@app.route("/api/sessions/<session_id>/download")
def api_download_session(session_id):
    safe_id = os.path.basename(session_id)
    if not _is_local_admin_request():
        cid = request.args.get("client_id", "")
        cs = engine.get_client(cid) if cid else None
        if cs is None or safe_id not in cs.owned_session_ids:
            return jsonify({"error": "You can only download your own session CSV."}), 403
    csv_path = SESSIONS_ROOT / safe_id / "session_telemetry.csv"
    if csv_path.exists():
        return send_file(csv_path.resolve(), as_attachment=True, download_name=f"{safe_id}.csv")
    csv_text = engine.get_session_csv_bytes(safe_id)
    if csv_text is None:
        return jsonify({"error": "Session CSV not found"}), 404
    return Response(
        csv_text,
        mimetype="text/csv",
        headers={"Content-Disposition": f"attachment; filename={safe_id}.csv"},
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    host = "0.0.0.0" if os.environ.get("PORT") or os.environ.get("DISABLE_LOCAL_CAMERA") == "1" else "127.0.0.1"
    print("=" * 64)
    print("  NEURAL PALP — MULTI-USER MULTIMODAL STRESS SERVER")
    print("=" * 64)
    engine.start()
    print(f"\n  [READY] Listening on http://{host}:{port}\n")
    app.run(host=host, port=port, debug=False, threaded=True, use_reloader=False)
