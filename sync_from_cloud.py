"""
Sync Stored User Sessions from Cloud (Firebase or Deployed Web URL) to Laptop.

Downloads every stress assessment session & telemetry CSV into:
    d:/Capstone/user_sessions/

Usage:
    python sync_from_cloud.py                                  # Pull from Firebase RTDB
    python sync_from_cloud.py --url https://your-app.hf.space  # Pull from deployed site
"""

import os
import sys
import csv
import json
import argparse
import urllib.request
from pathlib import Path

SESSIONS_ROOT = Path("user_sessions")
SESSIONS_ROOT.mkdir(exist_ok=True)
HISTORY_CSV = SESSIONS_ROOT / "sessions_history.csv"
HISTORY_HEADERS = [
    "SessionID", "Timestamp", "Name", "Age", "Gender", "Activity",
    "MedicalHistory", "DurationSec", "Samples", "Photos",
    "MeanCalibratedStressPct", "PhysioConfPct", "FacialConfPct",
    "FinalStressLevel", "Engine", "CsvPath"
]
FIREBASE_DB_URL = "https://wrist-band-6b8e4-default-rtdb.asia-southeast1.firebasedatabase.app/"


def load_existing_ids():
    existing = {}
    if HISTORY_CSV.exists():
        with open(HISTORY_CSV, "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                existing[r["SessionID"]] = r
    return existing


def save_merged_history(by_id):
    rows = sorted(by_id.values(), key=lambda r: str(r.get("Timestamp", "")))
    with open(HISTORY_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=HISTORY_HEADERS)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k, "") for k in HISTORY_HEADERS})


def sync_from_url(base_url):
    base_url = base_url.rstrip("/")
    print(f"  Connecting to deployed server: {base_url}")
    data = json.loads(urllib.request.urlopen(f"{base_url}/api/sessions", timeout=15).read().decode("utf-8"))
    sessions = data.get("sessions", [])
    by_id = load_existing_ids()
    new_count = 0

    for s in sessions:
        sid = s.get("SessionID")
        if not sid:
            continue
        sess_dir = SESSIONS_ROOT / os.path.basename(sid)
        sess_dir.mkdir(parents=True, exist_ok=True)
        csv_path = sess_dir / "session_telemetry.csv"

        if not csv_path.exists():
            csv_text = urllib.request.urlopen(f"{base_url}/api/sessions/{sid}/download", timeout=15).read().decode("utf-8")
            csv_path.write_text(csv_text, encoding="utf-8")
            new_count += 1
            print(f"  [DOWNLOADED] {sid} ({s.get('Name')} - {s.get('FinalStressLevel')})")

        s["CsvPath"] = str(csv_path)
        by_id[sid] = s

    save_merged_history(by_id)
    print(f"\n  [DONE] Synced {new_count} new session(s). Total on laptop: {len(by_id)}")


def sync_from_firebase():
    import firebase_admin
    from firebase_admin import credentials, db

    key_path = "serviceAccountKey.json"
    if not os.path.exists(key_path):
        print("  [ERROR] serviceAccountKey.json not found in d:\\Capstone!")
        sys.exit(1)

    if not firebase_admin._apps:
        cred = credentials.Certificate(key_path)
        firebase_admin.initialize_app(cred, {"databaseURL": FIREBASE_DB_URL})

    print("  Connecting to Firebase /user_sessions...")
    fb_data = db.reference("user_sessions").get() or {}
    if not isinstance(fb_data, dict):
        print("  No cloud sessions found in Firebase yet.")
        return

    by_id = load_existing_ids()
    new_count = 0

    for sid, val in fb_data.items():
        if not isinstance(val, dict):
            continue
        sess_dir = SESSIONS_ROOT / os.path.basename(sid)
        sess_dir.mkdir(parents=True, exist_ok=True)
        csv_path = sess_dir / "session_telemetry.csv"

        if not csv_path.exists() and "telemetry_csv" in val:
            csv_path.write_text(val["telemetry_csv"], encoding="utf-8")
            new_count += 1
            print(f"  [SYNCED] {sid} ({val.get('Name')} - {val.get('FinalStressLevel')})")

        row = {k: val.get(k, "") for k in HISTORY_HEADERS}
        row["CsvPath"] = str(csv_path)
        by_id[sid] = row

    save_merged_history(by_id)
    print(f"\n  [DONE] Synced {new_count} new session(s) from Firebase. Total on laptop: {len(by_id)}")


def main():
    parser = argparse.ArgumentParser(description="Sync cloud user stress sessions to laptop")
    parser.add_argument("--url", type=str, default=None, help="Deployed app base URL (e.g. https://user-neural-palp.hf.space)")
    args = parser.parse_args()

    print("=" * 60)
    print("  NEURAL PALP — CLOUD TO LAPTOP DATA SYNC")
    print("=" * 60)
    if args.url:
        sync_from_url(args.url)
    else:
        sync_from_firebase()


if __name__ == "__main__":
    main()
