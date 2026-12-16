"""
╔══════════════════════════════════════════════════════════════════╗
║   Neural Palp — Live Stress Detection System                    ║
║   Real-time Wearable (Firebase) + Webcam Multimodal Inference   ║
╚══════════════════════════════════════════════════════════════════╝

Modes:
  auto   (default) — Connects to Firebase + Webcam for FusionNet; falls back to Webcam if offline
  fusion           — Real-time Wearable (Firebase 4 Hz) + Webcam (FusionNet)
  webcam           — Laptop Webcam only (FacialNet)
  test             — Runs predictions on saved benchmark test dataset

Usage:
  python live_demo.py                  # Auto (Fusion if wearable connected, else Webcam)
  python live_demo.py --mode fusion    # Live Wearable + Webcam FusionNet
  python live_demo.py --mode webcam    # Live Webcam FacialNet only
  python live_demo.py --mode test      # Benchmark test dataset summary
"""

import os
import sys
import time
import argparse
import threading
from collections import deque
import numpy as np
import torch
import torch.nn.functional as F
import cv2

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
from models.facial_model import FacialNet
from models.fusion_model import FusionNet

try:
    import firebase_admin
    from firebase_admin import credentials, db
    HAS_FIREBASE = True
except ImportError:
    HAS_FIREBASE = False


# ─── Color Constants ───
GREEN = (0, 220, 80)
RED = (0, 50, 230)
WHITE = (255, 255, 255)
YELLOW = (0, 230, 255)
CYAN = (230, 210, 0)
DARK_BG = (28, 28, 28)

FIREBASE_DB_URL = "https://wrist-band-6b8e4-default-rtdb.asia-southeast1.firebasedatabase.app/"
MIN_WARMUP_SAMPLES = 20  # ~5 seconds at 4 Hz before switching from Facial-only to FusionNet


def load_facial_model(device):
    """Load trained FacialNet model."""
    model = FacialNet(num_classes=config.FACIAL_NUM_CLASSES, pretrained=False).to(device)
    ckpt = config.FACIAL_CHECKPOINT
    if not os.path.exists(ckpt):
        print(f"[ERROR] FacialNet checkpoint not found: {ckpt}")
        sys.exit(1)
    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    model.eval()
    print(f"[OK] FacialNet loaded from {ckpt}")
    return model


def load_fusion_model(device):
    """Load trained FusionNet model (includes PhysioNet v1 + FacialNet)."""
    model = FusionNet(
        num_physio_channels=len(config.PHYSIO_FEATURES),
        num_survey_features=config.SURVEY_FEATURE_DIM,
        physio_classes=config.PHYSIO_NUM_CLASSES,
        facial_classes=config.FACIAL_NUM_CLASSES,
        fusion_classes=config.FUSION_NUM_CLASSES,
        freeze_submodels=False,
        pretrained_backbone=False,
    ).to(device)
    ckpt = config.FUSION_CHECKPOINT
    if not os.path.exists(ckpt):
        print(f"[ERROR] FusionNet checkpoint not found: {ckpt}")
        sys.exit(1)
    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    model.eval()
    print(f"[OK] FusionNet loaded from {ckpt}")
    return model


class LiveFirebasePoller:
    """Background 4 Hz Firebase sensor reader maintaining a 200-step rolling window."""

    def __init__(self, window_size=200):
        self.window_size = window_size
        self.buffer = deque(maxlen=window_size)
        self.latest_raw = None
        self.lock = threading.Lock()
        self.running = False
        self.connected = False
        self.thread = None
        self.ref = None

    def connect(self):
        if not HAS_FIREBASE:
            print("  [WARN] firebase-admin not installed.")
            return False

        key_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "serviceAccountKey.json")
        if not os.path.exists(key_path):
            key_path = "serviceAccountKey.json"
        if not os.path.exists(key_path):
            print("  [WARN] serviceAccountKey.json not found.")
            return False

        try:
            if not firebase_admin._apps:
                cred = credentials.Certificate(key_path)
                firebase_admin.initialize_app(cred, {"databaseURL": FIREBASE_DB_URL})
            self.ref = db.reference("sensors")
            data = self.ref.get()
            if isinstance(data, dict):
                self._push_sample(data)
                self.connected = True
                print(f"  [OK] Firebase connected (GSR={self.latest_raw['gsr']}, Temp={self.latest_raw['temp']})")
                return True
            print(f"  [WARN] Firebase /sensors returned unexpected data: {data}")
            return False
        except Exception as e:
            print(f"  [WARN] Firebase unavailable: {e}")
            return False

    def _push_sample(self, data):
        mpu = data.get("mpu", {})
        if not isinstance(mpu, dict):
            mpu = {}
        gsr = float(data.get("gsr", 0))
        temp = float(data.get("temperature", 25.0))
        ax = float(mpu.get("ax", 0))
        ay = float(mpu.get("ay", 0))
        az = float(mpu.get("az", 0))

        # Aligned 6-channel vector matching WorkStress3D feature order:
        # [-GSR (resistance->conductance), 0.0 (unavailable BVP zero-padded), Temp, AccX, AccY, AccZ]
        vec = np.array([-gsr, 0.0, temp, ax, ay, az], dtype=np.float32)
        with self.lock:
            self.latest_raw = {"gsr": gsr, "temp": temp, "ax": ax, "ay": ay, "az": az}
            self.buffer.append(vec)

    def start(self):
        if not self.connected or self.running:
            return
        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self):
        while self.running:
            t0 = time.time()
            try:
                data = self.ref.get()
                if isinstance(data, dict):
                    self._push_sample(data)
            except Exception:
                pass
            dt = time.time() - t0
            if dt < 0.25:
                time.sleep(0.25 - dt)

    def reset_buffer(self):
        with self.lock:
            self.buffer.clear()

    def get_window_tensor(self, device):
        """Return (1, 6, 200) normalized tensor if >= MIN_WARMUP_SAMPLES collected, else None."""
        with self.lock:
            n = len(self.buffer)
            raw = dict(self.latest_raw) if self.latest_raw else None
            if n < MIN_WARMUP_SAMPLES:
                return None, n, raw
            arr = np.array(self.buffer, dtype=np.float32)  # (n, 6)

        # Pad to window_size (200) during warm-up (20..199 samples) by edge/tile padding
        if arr.shape[0] < self.window_size:
            pad_len = self.window_size - arr.shape[0]
            pad_block = np.repeat(arr[:1], pad_len, axis=0)
            arr = np.vstack([pad_block, arr])

        # Rolling per-window Z-score normalization (safe against zero variance)
        mean = arr.mean(axis=0, keepdims=True)
        std = arr.std(axis=0, keepdims=True)
        std = np.where(std < 1e-6, 1.0, std)
        normed = (arr - mean) / std
        normed[:, 1] = 0.0  # Keep BVP channel zeroed

        tensor = torch.from_numpy(normed.T).unsqueeze(0).to(device)  # (1, 6, 200)
        return tensor, n, raw

    def stop(self):
        self.running = False
        if self.thread:
            self.thread.join(timeout=1.0)


def open_webcam():
    """Open laptop webcam with DirectShow fallback."""
    for backend in [cv2.CAP_DSHOW, None]:
        for idx in [0, 1, 2]:
            cap = cv2.VideoCapture(idx, backend) if backend is not None else cv2.VideoCapture(idx)
            if cap.isOpened():
                ret, frame = cap.read()
                if ret and frame is not None:
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                    return cap
                cap.release()
    return None


def preprocess_face(frame, face_cascade):
    """
    Detect face in frame, tight-crop, resize to 48x48 grayscale, scale [0, 1].
    Returns (processed_tensor, face_bbox) or (None, None) if no face found.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))

    if len(faces) == 0:
        return None, None

    idx = np.argmax([w * h for (_, _, w, h) in faces])
    (x, y, w, h) = faces[idx]

    face_crop = gray[y:y + h, x:x + w]
    face_resized = cv2.resize(face_crop, (48, 48), interpolation=cv2.INTER_AREA)
    face_float = face_resized.astype(np.float32) / 255.0
    tensor = torch.from_numpy(face_float).unsqueeze(0).unsqueeze(0)
    return tensor, (x, y, x + w, y + h)


def draw_prediction_overlay(frame, prediction, confidence, bbox, fps=0,
                            mode_label="FacialNet (Webcam Only)", sensor_text=None):
    """Draw prediction bounding box, status banner, confidence bar, and sensor telemetry."""
    h, w = frame.shape[:2]

    if bbox is not None:
        x1, y1, x2, y2 = bbox
        color = RED if prediction == "STRESSED" else GREEN
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
        label = f"{prediction}"
        label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)[0]
        cv2.rectangle(frame, (x1, y1 - label_size[1] - 15), (x1 + label_size[0] + 10, y1), color, -1)
        cv2.putText(frame, label, (x1 + 5, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, WHITE, 2)

    # Top Banner
    cv2.rectangle(frame, (0, 0), (w, 56), DARK_BG, -1)
    cv2.putText(frame, "Neural Palp - Live Stress Detection", (15, 23),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, WHITE, 2)
    cv2.putText(frame, f"Active Engine: {mode_label}", (15, 46),
                cv2.FONT_HERSHEY_SIMPLEX, 0.46, CYAN, 1)

    # Bottom Status Bar
    bar_h = 115 if sensor_text else 98
    bar_y = h - bar_h
    cv2.rectangle(frame, (0, bar_y), (w, h), DARK_BG, -1)

    pred_color = RED if prediction == "STRESSED" else (GREEN if prediction == "NOT STRESSED" else YELLOW)
    cv2.putText(frame, f"Status: {prediction}", (15, bar_y + 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.82, pred_color, 2)

    cv2.putText(frame, f"Confidence: {confidence:.1f}%", (15, bar_y + 56),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, WHITE, 1)

    bar_x, bar_w = 220, 200
    cv2.rectangle(frame, (bar_x, bar_y + 44), (bar_x + bar_w, bar_y + 61), (60, 60, 60), -1)
    filled_w = int(bar_w * min(max(confidence, 0.0), 100.0) / 100.0)
    cv2.rectangle(frame, (bar_x, bar_y + 44), (bar_x + filled_w, bar_y + 61), pred_color, -1)

    if fps > 0:
        cv2.putText(frame, f"FPS: {fps:.1f}", (w - 115, bar_y + 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, YELLOW, 1)

    if sensor_text:
        cv2.putText(frame, sensor_text, (15, bar_y + 82),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 230, 255), 1)
        cv2.putText(frame, "Keys: [Q] Quit | [S] Screenshot | [R] Reset Sensor Buffer", (15, bar_y + 104),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.40, (150, 150, 150), 1)
    else:
        cv2.putText(frame, "Keys: [Q] Quit | [S] Screenshot", (15, bar_y + 84),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.40, (150, 150, 150), 1)

    return frame


def run_live_session(device, poller=None):
    """Run real-time stress detection (FusionNet if poller connected, else FacialNet)."""
    use_fusion = poller is not None and poller.connected
    print("\n" + "=" * 64)
    if use_fusion:
        print("  NEURAL PALP — LIVE MULTIMODAL STRESS DETECTION (FUSIONNET)")
        print("  Inputs: Wearable Sensors (Firebase 4 Hz) + Laptop Webcam")
        model = load_fusion_model(device)
        facial_fallback = model.facial_model
        poller.start()
    else:
        print("  NEURAL PALP — LIVE WEBCAM STRESS DETECTION (FACIALNET)")
        print("  Inputs: Laptop Webcam (48x48 Grayscale Face)")
        model = load_facial_model(device)
        facial_fallback = model
    print("=" * 64)

    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    face_cascade = cv2.CascadeClassifier(cascade_path)

    cap = open_webcam()
    if cap is None:
        print("[ERROR] Cannot open webcam!")
        if poller:
            poller.stop()
        return

    print("\n[LIVE] Started! Press 'Q' to quit, 'S' to screenshot, 'R' to reset sensor buffer.\n")

    class_names = ["NOT STRESSED", "STRESSED"]
    prob_history = deque(maxlen=8)
    zero_survey = torch.zeros((1, config.SURVEY_FEATURE_DIM), device=device)
    screenshot_count = 0
    fps = 0.0
    prev_time = time.time()

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            curr_time = time.time()
            fps = 0.7 * fps + 0.3 * (1.0 / max(curr_time - prev_time, 0.001))
            prev_time = curr_time

            face_tensor, bbox = preprocess_face(frame, face_cascade)

            sensor_text = None
            mode_label = "FacialNet (Webcam Only)"

            if use_fusion:
                physio_t, buf_n, raw = poller.get_window_tensor(device)
                if raw is not None:
                    sensor_text = (
                        f"Wearable: GSR={raw['gsr']:.0f} | Temp={raw['temp']:.1f}C | "
                        f"Acc=({raw['ax']:.0f},{raw['ay']:.0f},{raw['az']:.0f}) | Buf={buf_n}/200"
                    )
                else:
                    sensor_text = f"Wearable: Waiting for samples... Buf={buf_n}/200"
            else:
                physio_t = None

            if face_tensor is not None:
                with torch.no_grad():
                    face_in = face_tensor.to(device)
                    if use_fusion and physio_t is not None:
                        logits = model(physio_t, zero_survey, face_in)
                        mode_label = "FusionNet (Wearable + Webcam LIVE)"
                    else:
                        logits = facial_fallback(face_in)
                        if use_fusion:
                            mode_label = f"Warming Wearable ({buf_n}/{MIN_WARMUP_SAMPLES}) -> FacialNet"
                    probs = F.softmax(logits, dim=1)[0].cpu().numpy()

                prob_history.append(float(probs[1]))
                avg_stress_prob = float(np.mean(prob_history))
                pred_idx = 1 if avg_stress_prob >= 0.5 else 0
                prediction = class_names[pred_idx]
                confidence = (avg_stress_prob if pred_idx == 1 else (1.0 - avg_stress_prob)) * 100.0
            else:
                prediction = "NO FACE DETECTED"
                confidence = 0.0
                if use_fusion and physio_t is not None:
                    mode_label = "FusionNet (Waiting for Face)"

            frame = draw_prediction_overlay(
                frame, prediction, confidence, bbox, fps,
                mode_label=mode_label, sensor_text=sensor_text
            )
            cv2.imshow("Neural Palp - Live Stress Detection", frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            elif key in (ord("s"), ord("S")):
                screenshot_count += 1
                ss_path = f"demo_screenshot_{screenshot_count}.png"
                cv2.imwrite(ss_path, frame)
                print(f"  [SCREENSHOT] Saved to {ss_path}")
            elif key in (ord("r"), ord("R")) and poller is not None:
                poller.reset_buffer()
                prob_history.clear()
                print("  [RESET] Sensor buffer cleared for new user.")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        if poller:
            poller.stop()
        print("\n[DONE] Live session ended.")


def run_test_demo(device):
    """Run predictions on existing test dataset samples and display results."""
    print("\n" + "=" * 60)
    print("  NEURAL PALP — TEST DATASET PREDICTION DEMO")
    print("  Running trained models on test data...")
    print("=" * 60)

    facial_model = load_facial_model(device)

    from data.facial_dataset import get_facial_dataloaders
    _, _, test_loader = get_facial_dataloaders()

    class_names = ["Not Stressed", "Stressed"]
    correct = 0
    total = 0
    sample_results = []

    print("\n  Running predictions on test set...\n")
    with torch.no_grad():
        for batch_idx, (images, labels) in enumerate(test_loader):
            images = images.to(device)
            labels = labels.to(device)

            logits = facial_model(images)
            probs = F.softmax(logits, dim=1)
            preds = probs.argmax(1)

            correct += (preds == labels).sum().item()
            total += labels.size(0)

            if batch_idx < 3:
                for i in range(min(5, images.size(0))):
                    sample_results.append({
                        "true": class_names[labels[i].item()],
                        "predicted": class_names[preds[i].item()],
                        "confidence": probs[i, preds[i].item()].item() * 100,
                        "correct": preds[i].item() == labels[i].item()
                    })

    accuracy = correct / total * 100

    print("  ┌─────────────────────────────────────────────────────────┐")
    print("  │              PREDICTION RESULTS SUMMARY                 │")
    print("  ├─────────────────────────────────────────────────────────┤")
    print(f"  │  Total Test Samples:  {total:>6}                          │")
    print(f"  │  Correct Predictions: {correct:>6}                          │")
    print(f"  │  Test Accuracy:       {accuracy:>6.2f}%                        │")
    print("  ├─────────────────────────────────────────────────────────┤")
    print("  │              SAMPLE PREDICTIONS                         │")
    print("  ├──────┬──────────────┬──────────────┬──────────┬─────────┤")
    print("  │  #   │  True Label  │  Predicted   │ Conf (%) │ Result  │")
    print("  ├──────┼──────────────┼──────────────┼──────────┼─────────┤")

    for i, s in enumerate(sample_results[:15]):
        tick = "  ✓  " if s["correct"] else "  ✗  "
        print(f"  │ {i+1:>3}  │ {s['true']:<12} │ {s['predicted']:<12} │ {s['confidence']:>6.1f}%  │{tick}│")

    print("  └──────┴──────────────┴──────────────┴──────────┴─────────┘")
    print(f"\n  ★ FacialNet Model Accuracy: {accuracy:.2f}% on {total} test images")

    if os.path.exists(config.FUSION_CHECKPOINT):
        print("\n" + "─" * 60)
        print("  Running FusionNet (Multimodal) predictions...\n")

        from data.physio_dataset import get_physio_dataloaders
        from train_fusion import FusionDataset

        fusion_model = load_fusion_model(device)
        _, _, physio_test, _ = get_physio_dataloaders(binary_mode=True)
        _, _, facial_test = get_facial_dataloaders()

        fusion_ds = FusionDataset(physio_test.dataset, facial_test.dataset)
        fusion_loader = torch.utils.data.DataLoader(
            fusion_ds, batch_size=config.FUSION_BATCH_SIZE, shuffle=False,
            num_workers=0, pin_memory=True
        )

        correct_f = 0
        total_f = 0
        fusion_samples = []

        with torch.no_grad():
            for batch_idx, (physio, survey, facial, labels) in enumerate(fusion_loader):
                physio = physio.to(device)
                survey = survey.to(device)
                facial = facial.to(device)
                labels = labels.to(device)

                logits = fusion_model(physio, survey, facial)
                probs = F.softmax(logits, dim=1)
                preds = probs.argmax(1)

                correct_f += (preds == labels).sum().item()
                total_f += labels.size(0)

                if batch_idx < 2:
                    for i in range(min(5, physio.size(0))):
                        fusion_samples.append({
                            "true": class_names[labels[i].item()],
                            "predicted": class_names[preds[i].item()],
                            "confidence": probs[i, preds[i].item()].item() * 100,
                            "correct": preds[i].item() == labels[i].item()
                        })

        fusion_acc = correct_f / total_f * 100
        print(f"  ★ FusionNet Accuracy: {fusion_acc:.2f}% ({correct_f}/{total_f}) — Physio + Facial Late Fusion")


def main():
    parser = argparse.ArgumentParser(description="Neural Palp — Live Stress Detection")
    parser.add_argument("--mode", type=str, default="auto",
                        choices=["auto", "fusion", "webcam", "test"],
                        help="auto (Fusion if wearable connected, else webcam), fusion, webcam, or test")
    args = parser.parse_args()

    device = config.DEVICE
    print(f"\n  Device: {device}")

    if args.mode == "test":
        run_test_demo(device)
    elif args.mode == "webcam":
        run_live_session(device, poller=None)
    elif args.mode in ("fusion", "auto"):
        print("  Checking wearable connection (Firebase)...")
        poller = LiveFirebasePoller(window_size=config.WINDOW_SIZE)
        fb_ok = poller.connect()
        if not fb_ok:
            if args.mode == "fusion":
                print("  [WARN] Wearable/Firebase not reachable — falling back to Webcam-only FacialNet.")
            else:
                print("  [INFO] Wearable offline — starting Webcam-only mode (FacialNet).")
            poller = None
        run_live_session(device, poller=poller)


if __name__ == "__main__":
    main()
