"""
╔══════════════════════════════════════════════════════════════════╗
║   Neural Palp — Fast Data Collector for Model Testing           ║
║   Polls Firebase sensors at ~4 Hz for PhysioNet compatibility   ║
║   Photos every 10s, Audio continuous, Auto-stop after duration  ║
╚══════════════════════════════════════════════════════════════════╝

Usage:
  python collect_data_fast.py
  python collect_data_fast.py --duration 180    # 3 minutes per condition
  python collect_data_fast.py --duration 120    # 2 minutes per condition
  python collect_data_fast.py --simulate        # Test without hardware/Firebase
"""

import os
import sys
import time

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import argparse
from datetime import datetime
import threading
import csv
import cv2
import numpy as np
import random

# Optional imports — gracefully handle missing deps
try:
    import sounddevice as sd
    from scipy.io import wavfile
    HAS_AUDIO = True
except ImportError:
    HAS_AUDIO = False

try:
    import firebase_admin
    from firebase_admin import credentials, db
    HAS_FIREBASE = True
except ImportError:
    HAS_FIREBASE = False


# ═══════════════════════════════════════════════════════════════
# Constants
# ═══════════════════════════════════════════════════════════════
SENSOR_POLL_RATE = 4.0        # Hz — matches PhysioNet training rate
SENSOR_INTERVAL = 1.0 / SENSOR_POLL_RATE   # 0.25 seconds
PHOTO_INTERVAL = 10.0         # seconds between photo captures
DEFAULT_DURATION = 180        # 3 minutes per condition


# ═══════════════════════════════════════════════════════════════
# Audio Recorder
# ═══════════════════════════════════════════════════════════════
class AudioRecorder:
    def __init__(self, samplerate=44100, channels=1):
        self.samplerate = samplerate
        self.channels = channels
        self.recording_data = []
        self.stream = None
        self.is_recording = False

    def callback(self, indata, frames, time_info, status):
        if self.is_recording:
            self.recording_data.append(indata.copy())

    def start(self):
        if not HAS_AUDIO:
            print("  [SKIP] sounddevice not installed — audio recording disabled")
            return
        self.recording_data = []
        self.is_recording = True
        try:
            self.stream = sd.InputStream(
                samplerate=self.samplerate, channels=self.channels,
                callback=self.callback
            )
            self.stream.start()
            print("  [OK] Microphone recording started")
        except Exception as e:
            self.is_recording = False
            print(f"  [SKIP] Microphone unavailable ({e})")

    def stop(self, filepath):
        self.is_recording = False
        if self.stream:
            try:
                self.stream.stop()
                self.stream.close()
            except Exception:
                pass
        if self.recording_data and HAS_AUDIO:
            try:
                audio_data = np.concatenate(self.recording_data, axis=0)
                wavfile.write(filepath, self.samplerate, audio_data)
                print(f"  [OK] Audio saved: {filepath}")
            except Exception as e:
                print(f"  [WARN] Error saving audio: {e}")


# ═══════════════════════════════════════════════════════════════
# Camera Manager (DirectShow threaded grabber)
# ═══════════════════════════════════════════════════════════════
class CameraManager:
    def __init__(self, device_index=0):
        self.device_index = device_index
        self.cap = None
        self.latest_frame = None
        self.ret = False
        self.running = False
        self.thread = None

    def start(self):
        for backend in [cv2.CAP_DSHOW, None]:
            for idx in [self.device_index, 0, 1, 2]:
                if backend is not None:
                    self.cap = cv2.VideoCapture(idx, backend)
                else:
                    self.cap = cv2.VideoCapture(idx)
                if self.cap.isOpened():
                    ret, frame = self.cap.read()
                    if ret and frame is not None:
                        self.device_index = idx
                        self.running = True
                        self.thread = threading.Thread(target=self._update, daemon=True)
                        self.thread.start()
                        print(f"  [OK] Webcam ready (device {idx})")
                        return True
                    self.cap.release()
        print("  [SKIP] Webcam unavailable")
        return False

    def _update(self):
        while self.running:
            if self.cap:
                ret, frame = self.cap.read()
                if ret:
                    self.ret = True
                    self.latest_frame = frame
            time.sleep(0.03)

    def get_frame(self):
        return self.ret, self.latest_frame

    def stop(self):
        self.running = False
        if self.thread:
            self.thread.join(timeout=1.0)
        if self.cap:
            self.cap.release()


# ═══════════════════════════════════════════════════════════════
# Synthetic BPM/SpO2 Generator
# ═══════════════════════════════════════════════════════════════
last_fake_bpm = None
last_fake_spo2 = None

def generate_fake_bpm_spo2(condition, disease="None"):
    global last_fake_bpm, last_fake_spo2
    ranges = {
        ("Resting","None"):((66,78),(97,100)),
        ("Walking","None"):((85,105),(96,99)),
        ("Stress","None"):((95,130),(96,99)),
        ("Exercise","None"):((125,165),(95,99)),
    }
    bpm_range, spo2_range = ranges.get((condition, disease), ((70,90),(97,100)))

    if last_fake_bpm is None:
        last_fake_bpm = random.randint(*bpm_range)
    else:
        last_fake_bpm += random.randint(-3, 3)
        last_fake_bpm = max(bpm_range[0], min(last_fake_bpm, bpm_range[1]))

    if last_fake_spo2 is None:
        last_fake_spo2 = random.randint(*spo2_range)
    else:
        last_fake_spo2 += random.choice([-1, 0, 0, 0, 1])
        last_fake_spo2 = max(spo2_range[0], min(last_fake_spo2, spo2_range[1]))

    return last_fake_bpm, last_fake_spo2


# ═══════════════════════════════════════════════════════════════
# Non-Blocking Background Firebase Sensor Reader
# ═══════════════════════════════════════════════════════════════
class FirebaseSensorReader:
    def __init__(self, simulate=False):
        self.ref = None
        self.connected = False
        self.simulate = simulate
        self.latest_reading = None
        self.lock = threading.Lock()
        self.running = False
        self.thread = None
        self.error_count = 0

    def connect(self):
        if self.simulate:
            print("  [INFO] Running in SIMULATION mode (--simulate)")
            return False

        if not HAS_FIREBASE:
            print("  [ERROR] 'firebase-admin' package is not installed!")
            print("          Run: pip install firebase-admin")
            return False

        key_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "serviceAccountKey.json")
        if not os.path.exists(key_path):
            key_path = "serviceAccountKey.json"

        if not os.path.exists(key_path):
            print("  [ERROR] 'serviceAccountKey.json' not found in this folder!")
            return False

        try:
            if not firebase_admin._apps:
                cred = credentials.Certificate(key_path)
                firebase_admin.initialize_app(cred, {
                    "databaseURL": "https://wrist-band-6b8e4-default-rtdb.asia-southeast1.firebasedatabase.app/"
                })
            self.ref = db.reference("sensors")
            initial = self.ref.get()
            if not isinstance(initial, dict):
                print(f"  [WARN] Firebase connected, but /sensors returned: {initial}")
            else:
                self.latest_reading = self._parse_data(initial)
                print(f"  [OK] Firebase connected! Live preview: GSR={self.latest_reading['gsr']} | Temp={self.latest_reading['temperature']}")
            self.connected = True
            self.start_polling()
            return True
        except Exception as e:
            print(f"  [ERROR] Firebase connection failed: {e}")
            return False

    def _parse_data(self, data):
        mpu = data.get("mpu", {})
        if not isinstance(mpu, dict):
            mpu = {}
        return {
            "gsr": data.get("gsr", 0),
            "temperature": data.get("temperature", 25.0),
            "ax": mpu.get("ax", 0), "ay": mpu.get("ay", 0), "az": mpu.get("az", 0),
            "gx": mpu.get("gx", 0), "gy": mpu.get("gy", 0), "gz": mpu.get("gz", 0),
        }

    def start_polling(self):
        if not self.connected or self.running:
            return
        self.running = True
        self.thread = threading.Thread(target=self._poll_loop, daemon=True)
        self.thread.start()

    def _poll_loop(self):
        while self.running:
            try:
                data = self.ref.get()
                if isinstance(data, dict):
                    parsed = self._parse_data(data)
                    with self.lock:
                        self.latest_reading = parsed
                    self.error_count = 0
            except Exception:
                self.error_count += 1
            time.sleep(0.15)  # Background poll keeps latest value fresh

    def stop(self):
        self.running = False
        if self.thread:
            self.thread.join(timeout=1.0)

    def read(self):
        """Returns latest dict with gsr, temperature, ax, ay, az, gx, gy, gz."""
        if self.connected:
            with self.lock:
                if self.latest_reading is not None:
                    return dict(self.latest_reading)
        return self._simulate()

    def _simulate(self):
        """Generate realistic simulated sensor readings."""
        return {
            "gsr": random.randint(2300, 2600),
            "temperature": round(22.0 + random.gauss(0, 0.5), 4),
            "ax": random.randint(-2000, 2000),
            "ay": random.randint(-2000, 2000),
            "az": random.randint(14000, 18000),
            "gx": random.randint(-500, 500),
            "gy": random.randint(-500, 500),
            "gz": random.randint(-200, 200),
        }


# ═══════════════════════════════════════════════════════════════
# Collect One Session
# ═══════════════════════════════════════════════════════════════
def collect_session(subject, condition, duration, firebase, disease="None"):
    """Collect data for one subject + one condition."""
    global last_fake_bpm, last_fake_spo2
    last_fake_bpm = None
    last_fake_spo2 = None

    subject_safe = subject.replace(" ", "_")
    condition_safe = condition.replace(" ", "_")
    timestamp_str = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    file_prefix = f"{subject_safe}_{condition_safe}_{timestamp_str}"

    # Directories
    dataset_dir = "dataset"
    photos_dir = os.path.join(dataset_dir, "photos")
    audio_dir = os.path.join(dataset_dir, "audio")
    os.makedirs(photos_dir, exist_ok=True)
    os.makedirs(audio_dir, exist_ok=True)

    # CSV (test write access; fall back to session-specific CSV if locked by Excel)
    csv_file = os.path.join(dataset_dir, "collected_data.csv")
    headers = ["Subject", "Condition", "Timestamp", "BPM", "GSR", "SpO2",
               "Temperature", "AccX", "AccY", "AccZ", "GyroX", "GyroY", "GyroZ", "PhotoFile"]

    try:
        file_exists = os.path.exists(csv_file)
        with open(csv_file, "a", newline="") as f:
            if not file_exists or os.path.getsize(csv_file) == 0:
                csv.writer(f).writerow(headers)
    except PermissionError:
        alt_csv = os.path.join(dataset_dir, f"collected_data_{file_prefix}.csv")
        print(f"  [WARN] '{csv_file}' is locked (probably open in Excel).")
        print(f"         Saving this session to '{alt_csv}' instead.")
        csv_file = alt_csv
        with open(csv_file, "w", newline="") as f:
            csv.writer(f).writerow(headers)

    camera = CameraManager()
    cam_ok = camera.start()
    if cam_ok:
        time.sleep(1.5)

    recorder = AudioRecorder()
    recorder.start()

    print(f"\n{'=' * 60}")
    print(f"  RECORDING: {subject} | {condition} | {duration}s ({duration/60:.1f} min)")
    print(f"  Sensor rate: {SENSOR_POLL_RATE} Hz | Photo every {PHOTO_INTERVAL}s")
    print(f"  Source: {'REAL HARDWARE (Firebase)' if firebase.connected else 'SIMULATED'}")
    print(f"  Press CTRL+C to stop early")
    print(f"{'=' * 60}\n")

    sample_count = 0
    photo_counter = 1
    start_time = time.time()
    last_photo_time = start_time - PHOTO_INTERVAL  # Capture 1st photo immediately
    next_sensor_time = start_time

    try:
        with open(csv_file, "a", newline="") as f:
            writer = csv.writer(f)
            while True:
                now = time.time()
                elapsed = now - start_time

                # Auto-stop after duration
                if elapsed >= duration:
                    print(f"\n  [DONE] {duration}s completed! {sample_count} sensor readings collected.")
                    break

                remaining = duration - elapsed

                # ── Sensor Reading (4 Hz) ──
                if now >= next_sensor_time:
                    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
                    sensors = firebase.read()
                    bpm, spo2 = generate_fake_bpm_spo2(condition, disease)

                    # Check if photo is due
                    photo_file = "N/A"
                    if cam_ok and (now - last_photo_time) >= PHOTO_INTERVAL:
                        ret, frame = camera.get_frame()
                        if ret and frame is not None:
                            photo_file = f"{file_prefix}_photo_{photo_counter:03d}.jpg"
                            cv2.imwrite(os.path.join(photos_dir, photo_file), frame)
                            photo_counter += 1
                            last_photo_time = now

                    # Write to CSV
                    row = [
                        subject, condition, timestamp, bpm,
                        sensors["gsr"], spo2, sensors["temperature"],
                        sensors["ax"], sensors["ay"], sensors["az"],
                        sensors["gx"], sensors["gy"], sensors["gz"],
                        photo_file
                    ]
                    writer.writerow(row)
                    if sample_count % 4 == 0:
                        f.flush()

                    sample_count += 1
                    next_sensor_time += SENSOR_INTERVAL
                    if next_sensor_time < now - 1.0:
                        next_sensor_time = now + SENSOR_INTERVAL

                    # Progress display (every 2 seconds)
                    if sample_count % 8 == 0:
                        bar_len = 30
                        filled = int(bar_len * elapsed / duration)
                        bar = "█" * filled + "░" * (bar_len - filled)
                        print(f"\r  [{bar}] {elapsed:.0f}s / {duration}s | "
                              f"Samples: {sample_count} | GSR: {sensors['gsr']} | Temp: {sensors['temperature']} | "
                              f"Left: {remaining:.0f}s  ", end="", flush=True)

                # Small sleep to avoid busy-wait
                sleep_time = next_sensor_time - time.time()
                if sleep_time > 0:
                    time.sleep(min(sleep_time, 0.05))

    except KeyboardInterrupt:
        elapsed = time.time() - start_time
        print(f"\n\n  [STOPPED] Recording stopped after {elapsed:.1f}s, {sample_count} samples.")

    # Cleanup
    camera.stop()
    audio_path = os.path.join(audio_dir, f"{file_prefix}_audio.wav")
    recorder.stop(audio_path)

    expected_windows = max(0, (sample_count - 200) // 100 + 1) if sample_count >= 200 else 0
    print(f"\n  Session Summary:")
    print(f"    Subject:        {subject}")
    print(f"    Condition:      {condition}")
    print(f"    Sensor Samples: {sample_count} (at {SENSOR_POLL_RATE} Hz)")
    print(f"    Photos:         {photo_counter - 1}")
    print(f"    PhysioNet Windows (est.): {expected_windows} (need 200 samples per window)")
    print(f"    CSV:            {csv_file}")

    return sample_count, expected_windows


# ═══════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser(description="Neural Palp — Fast Data Collector")
    parser.add_argument("--duration", type=int, default=DEFAULT_DURATION,
                        help=f"Seconds per condition (default: {DEFAULT_DURATION})")
    parser.add_argument("--simulate", action="store_true",
                        help="Run with simulated sensor data if hardware is disconnected")
    args = parser.parse_args()

    print("=" * 60)
    print("   NEURAL PALP — DATA COLLECTOR (4 Hz Sampling)")
    print("=" * 60)

    # Connect to Firebase first so user knows right away if hardware is reachable
    print("\n  Checking sensor connection (Firebase)...")
    firebase = FirebaseSensorReader(simulate=args.simulate)
    fb_ok = firebase.connect()

    if not fb_ok and not args.simulate:
        print("\n  " + "!" * 56)
        print("  WARNING: Real hardware / Firebase is NOT connected!")
        print("  Check: Internet connection + serviceAccountKey.json")
        print("  " + "!" * 56)
        ans = input("\n  Continue with SIMULATED data anyway? (y/N): ").strip().lower()
        if ans != "y":
            print("  Exiting. Fix connection and try again.")
            sys.exit(1)

    # Subject name
    subject = input("\n  Enter Subject Name: ").strip()
    if not subject:
        subject = "Subject"

    # Conditions to record
    print("\n  Which conditions to record?")
    print("    1. Resting only")
    print("    2. Stress only")
    print("    3. Both (Resting + Stress) <- Recommended")
    print("    4. Custom (enter manually)")

    choice = input("  Select (1-4) [3]: ").strip() or "3"

    if choice == "1":
        conditions = ["Resting"]
    elif choice == "2":
        conditions = ["Stress"]
    elif choice == "3":
        conditions = ["Resting", "Stress"]
    else:
        cond = input("  Enter condition name: ").strip()
        conditions = [cond] if cond else ["Resting"]

    duration = args.duration
    total_samples = 0
    total_windows = 0

    try:
        for i, condition in enumerate(conditions):
            print(f"\n{'─' * 60}")
            print(f"  SESSION {i+1}/{len(conditions)}: {subject} — {condition}")
            print(f"{'─' * 60}")

            if condition == "Resting":
                print("  -> Sit calmly, relax, and look roughly towards the webcam.")
            elif condition == "Stress":
                print("  -> Start a stress task (mental math: e.g. 1000 - 7 - 7..., Stroop test).")
            input("  Press ENTER when ready to start recording...")

            samples, windows = collect_session(subject, condition, duration, firebase)
            total_samples += samples
            total_windows += windows
    finally:
        firebase.stop()

    # Final summary
    print(f"\n{'=' * 60}")
    print(f"  ALL SESSIONS COMPLETE!")
    print(f"{'=' * 60}")
    print(f"  Subject:          {subject}")
    print(f"  Conditions:       {', '.join(conditions)}")
    print(f"  Total Samples:    {total_samples}")
    print(f"  Est. Windows:     {total_windows}")
    print(f"  Duration/Cond:    {duration}s ({duration/60:.1f} min)")
    print(f"\n  Data saved in: dataset/collected_data.csv")
    print(f"  Photos in:     dataset/photos/")
    print(f"  Audio in:      dataset/audio/")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
