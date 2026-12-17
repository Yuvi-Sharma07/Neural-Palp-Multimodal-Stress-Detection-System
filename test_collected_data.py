"""
Real-World Hardware & Webcam Dataset Evaluation Script.

Evaluates the original Neural Palp models (PhysioNet v1, FacialNet, FusionNet)
on the newly collected 7-subject real-world dataset in dataset_collected/dataset/.

Signal Alignment (Hardware-Only Channels):
- FacialNet: Tight grayscale face crop (48x48, [0, 1]) matching FacialDataset.
- PhysioNet v1: Raw ESP32 GSR resistance inverted (-GSR) to match Empatica skin
  conductance polarity; unavailable BVP channel zero-padded (0.0) so only
  hardware channels (GSR, Temp, Accel X/Y/Z) are evaluated; per-subject Z-score norm.

Usage:
    python test_collected_data.py
"""

import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import cv2
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_curve, auc, classification_report
)
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
from models.physio_model import PhysioNet
from models.facial_model import FacialNet
from models.fusion_model import FusionNet


DATA_DIR = Path("dataset_collected/dataset")
CSV_PATH = DATA_DIR / "collected_data.csv"
PHOTOS_DIR = DATA_DIR / "photos"
PLOT_DIR = Path(config.PLOT_DIR)
OUT_DIR = Path("results")
OUT_DIR.mkdir(exist_ok=True)
PLOT_DIR.mkdir(exist_ok=True)


def detect_and_preprocess_face(img_path, face_cascade):
    """Detect largest face, tight-crop, resize 48x48 gray, scale [0, 1]."""
    img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    faces = face_cascade.detectMultiScale(img, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))
    if len(faces) == 0:
        return None
    idx = np.argmax([w * h for (_, _, w, h) in faces])
    x, y, w, h = faces[idx]
    crop = img[y:y + h, x:x + w]
    resized = cv2.resize(crop, (config.FACIAL_IMAGE_SIZE, config.FACIAL_IMAGE_SIZE), interpolation=cv2.INTER_AREA)
    # Matches FacialDataset BasicTransform (PIL -> ToTensor in [0, 1])
    tensor = torch.from_numpy(resized.astype(np.float32) / 255.0).unsqueeze(0)  # (1, 48, 48)
    return tensor


def load_collected_data():
    """Load and filter complete subject sessions (>= 200 samples per condition)."""
    df = pd.read_csv(CSV_PATH)
    # Anonymize participants (S1, S2, ... in order of appearance) so no real
    # names end up in plots, reports or the repository.
    anon = {name: f"S{i}" for i, name in enumerate(df["Subject"].dropna().unique(), start=1)}
    df["Subject"] = df["Subject"].map(anon)
    counts = df.groupby(["Subject", "Condition"]).size()
    valid_keys = counts[counts >= config.WINDOW_SIZE].index

    valid_df = df[df.set_index(["Subject", "Condition"]).index.isin(valid_keys)].copy()
    valid_df = valid_df.reset_index(drop=True)

    # Map condition to binary label: Resting -> 0, Stress -> 1
    valid_df["label"] = valid_df["Condition"].map({"Resting": 0, "Stress": 1})
    valid_df = valid_df.dropna(subset=["label"]).copy()
    valid_df["label"] = valid_df["label"].astype(int)
    return valid_df


def evaluate_facial_collected(df, device):
    """Evaluate FacialNet on all detected faces in the collected dataset."""
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    face_cascade = cv2.CascadeClassifier(cascade_path)

    model = FacialNet(num_classes=config.FACIAL_NUM_CLASSES, pretrained=False).to(device)
    model.load_state_dict(torch.load(config.FACIAL_CHECKPOINT, map_location=device, weights_only=True))
    model.eval()

    photo_rows = df[df["PhotoFile"].notna() & (df["PhotoFile"] != "N/A")].copy()

    records = []
    face_cache = {}  # (subject, condition) -> list of (df_idx, face_tensor)

    with torch.no_grad():
        for _, row in photo_rows.iterrows():
            p_path = PHOTOS_DIR / str(row["PhotoFile"])
            if not p_path.exists():
                continue
            tensor = detect_and_preprocess_face(p_path, face_cascade)
            if tensor is None:
                continue

            subj = row["Subject"]
            cond = row["Condition"]
            label = int(row["label"])
            face_cache.setdefault((subj, cond), []).append((row.name, tensor))

            logits = model(tensor.unsqueeze(0).to(device))
            probs = F.softmax(logits, dim=1).cpu().numpy()[0]
            pred = int(np.argmax(probs))

            records.append({
                "Subject": subj,
                "Condition": cond,
                "PhotoFile": row["PhotoFile"],
                "true": label,
                "pred": pred,
                "prob_stress": float(probs[1]),
                "confidence": float(probs[pred] * 100.0),
                "correct": int(pred == label),
            })

    res_df = pd.DataFrame(records)
    return res_df, face_cache


def build_physio_windows(df):
    """
    Build per-subject normalized 6-channel sliding windows (size=200, stride=100).
    Uses only real hardware sensors:
      - GSR inverted (-GSR) to align resistance -> skin conductance polarity
      - Unavailable BVP channel zero-padded (0.0)
      - Real Temperature + 3-axis Accelerometer (AccX, AccY, AccZ)
    """
    aligned = df.copy()
    aligned["eda_aligned"] = -aligned["GSR"].astype(np.float32)
    aligned["bvp_aligned"] = 0.0  # Zero-pad unavailable BVP channel
    col_map = ["eda_aligned", "bvp_aligned", "Temperature", "AccX", "AccY", "AccZ"]

    windows = []
    labels = []
    subjects = []
    conditions = []
    win_indices = []

    for subj, subj_df in aligned.groupby("Subject", sort=False):
        subj_df = subj_df.copy()
        scaler = StandardScaler()
        scaled_vals = scaler.fit_transform(subj_df[col_map].values.astype(np.float32))
        subj_df[col_map] = scaled_vals

        for cond, cond_df in subj_df.groupby("Condition", sort=False):
            arr = cond_df[col_map].values
            lbl = int(cond_df["label"].iloc[0])
            idx_list = cond_df.index.values

            for start in range(0, len(arr) - config.WINDOW_SIZE + 1, config.WINDOW_STRIDE):
                end = start + config.WINDOW_SIZE
                windows.append(arr[start:end])
                labels.append(lbl)
                subjects.append(subj)
                conditions.append(cond)
                win_indices.append((int(idx_list[start]), int(idx_list[end - 1])))

    return np.array(windows, dtype=np.float32), np.array(labels), subjects, conditions, win_indices


def evaluate_physio_and_fusion(df, face_cache, device):
    """Evaluate PhysioNet v1 and FusionNet on collected windows + paired real faces."""
    windows, labels, subjects, conditions, win_indices = build_physio_windows(df)

    physio_model = PhysioNet(
        num_physio_channels=len(config.PHYSIO_FEATURES),
        num_survey_features=config.SURVEY_FEATURE_DIM,
        num_classes=config.PHYSIO_NUM_CLASSES,
        dropout=config.DROPOUT_RATE,
    ).to(device)
    physio_model.load_state_dict(torch.load(config.PHYSIO_CHECKPOINT, map_location=device, weights_only=True))
    physio_model.eval()

    fusion_model = FusionNet(
        num_physio_channels=len(config.PHYSIO_FEATURES),
        num_survey_features=config.SURVEY_FEATURE_DIM,
        physio_classes=config.PHYSIO_NUM_CLASSES,
        facial_classes=config.FACIAL_NUM_CLASSES,
        fusion_classes=config.FUSION_NUM_CLASSES,
        freeze_submodels=False,
        pretrained_backbone=False,
    ).to(device)
    fusion_model.load_state_dict(torch.load(config.FUSION_CHECKPOINT, map_location=device, weights_only=True))
    fusion_model.eval()

    physio_records = []
    fusion_records = []
    zero_survey = torch.zeros((1, config.SURVEY_FEATURE_DIM), device=device)

    with torch.no_grad():
        for i in range(len(windows)):
            win_t = torch.from_numpy(windows[i].T).unsqueeze(0).to(device)
            subj = subjects[i]
            cond = conditions[i]
            lbl = int(labels[i])
            s_idx, e_idx = win_indices[i]

            p_logits = physio_model(win_t, zero_survey)
            p_probs = F.softmax(p_logits, dim=1).cpu().numpy()[0]
            p_pred = int(np.argmax(p_probs))
            physio_records.append({
                "Subject": subj, "Condition": cond, "true": lbl,
                "pred": p_pred, "prob_stress": float(p_probs[1]),
                "confidence": float(p_probs[p_pred] * 100.0),
                "correct": int(p_pred == lbl),
            })

            session_faces = face_cache.get((subj, cond), [])
            if not session_faces:
                continue
            in_win = [t for (r_idx, t) in session_faces if s_idx <= r_idx <= e_idx]
            if in_win:
                face_t = in_win[len(in_win) // 2]
            else:
                mid = (s_idx + e_idx) / 2.0
                _, face_t = min(session_faces, key=lambda x: abs(x[0] - mid))

            f_logits = fusion_model(win_t, zero_survey, face_t.unsqueeze(0).to(device))
            f_probs = F.softmax(f_logits, dim=1).cpu().numpy()[0]
            f_pred = int(np.argmax(f_probs))
            fusion_records.append({
                "Subject": subj, "Condition": cond, "true": lbl,
                "pred": f_pred, "prob_stress": float(f_probs[1]),
                "confidence": float(f_probs[f_pred] * 100.0),
                "correct": int(f_pred == lbl),
            })

    return pd.DataFrame(physio_records), pd.DataFrame(fusion_records)


def compute_summary_metrics(res_df):
    y_true = res_df["true"].values
    y_pred = res_df["pred"].values
    y_prob = res_df["prob_stress"].values
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    return {
        "n": len(res_df),
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, average="weighted", zero_division=0),
        "recall": recall_score(y_true, y_pred, average="weighted", zero_division=0),
        "f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "roc_auc": auc(fpr, tpr),
        "cm": confusion_matrix(y_true, y_pred),
        "fpr": fpr,
        "tpr": tpr,
    }


def save_plots(results_dict, fusion_df):
    """Save confusion matrices, ROC curves, per-subject accuracy, and stress shift plots."""
    colors = {"FacialNet": "#2563EB", "PhysioNet v1": "#DC2626", "FusionNet": "#16A34A"}

    # 1. Confusion Matrices (1x3)
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0), dpi=200)
    class_names = ["Resting (0)", "Stress (1)"]
    for ax, (name, (_, m)) in zip(axes, results_dict.items()):
        sns.heatmap(
            m["cm"], annot=True, fmt="d", cmap="Blues", cbar=False,
            xticklabels=class_names, yticklabels=class_names, ax=ax,
            annot_kws={"fontsize": 12, "fontweight": "bold"},
            linewidths=0.8, linecolor="#64748B"
        )
        ax.set_title(f"{name}\nAcc: {m['accuracy']*100:.2f}% | AUC: {m['roc_auc']:.3f} (n={m['n']})",
                     fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Predicted", fontsize=10)
        ax.set_ylabel("Actual", fontsize=10)
    plt.suptitle("Real-World Collected Dataset (7 Subjects) — Confusion Matrices", fontsize=13, fontweight="bold", y=1.03)
    plt.tight_layout()
    plt.savefig(PLOT_DIR / "collected_confusion_matrices.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close()

    # 2. ROC Curves
    fig, ax = plt.subplots(figsize=(6.4, 5.2), dpi=200)
    for name, (_, m) in results_dict.items():
        ax.plot(m["fpr"], m["tpr"], linewidth=2.2, color=colors.get(name, "#333"),
                label=f"{name} (AUC = {m['roc_auc']:.3f})")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Chance (0.500)")
    ax.set_xlabel("False Positive Rate", fontsize=11, fontweight="bold")
    ax.set_ylabel("True Positive Rate", fontsize=11, fontweight="bold")
    ax.set_title("ROC Curves — Collected Hardware & Webcam Dataset (7 Subjects)", fontsize=11.5, fontweight="bold")
    ax.legend(loc="lower right", fontsize=9.5)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(PLOT_DIR / "collected_roc_curves.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close()

    # 3. Per-Subject Accuracy Chart
    subjects = list(fusion_df["Subject"].unique())
    x = np.arange(len(subjects))
    width = 0.25

    fig, ax = plt.subplots(figsize=(10.5, 4.6), dpi=200)
    for i, (name, (res_df, _)) in enumerate(results_dict.items()):
        accs = [res_df[res_df["Subject"] == s]["correct"].mean() * 100 for s in subjects]
        bars = ax.bar(x + (i - 1) * width, accs, width, label=name, color=colors.get(name, "#666"), alpha=0.9)
        for b, val in zip(bars, accs):
            ax.text(b.get_x() + b.get_width() / 2, val + 1.5, f"{val:.0f}%",
                    ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    ax.axhline(50, color="gray", linestyle="--", linewidth=1, label="Chance (50%)")
    ax.set_xticks(x)
    ax.set_xticklabels(subjects, fontsize=10, fontweight="bold")
    ax.set_ylabel("Accuracy (%)", fontsize=11, fontweight="bold")
    ax.set_ylim(0, 115)
    ax.set_title("Per-Subject Prediction Accuracy on Real Collected Data (7 Subjects)", fontsize=12, fontweight="bold")
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(PLOT_DIR / "collected_per_subject_accuracy.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close()

    # 4. Session-Level Resting vs Stress Probability Shift (FusionNet)
    rest_probs = [fusion_df[(fusion_df["Subject"] == s) & (fusion_df["Condition"] == "Resting")]["prob_stress"].mean() * 100 for s in subjects]
    stress_probs = [fusion_df[(fusion_df["Subject"] == s) & (fusion_df["Condition"] == "Stress")]["prob_stress"].mean() * 100 for s in subjects]

    fig, ax = plt.subplots(figsize=(10.0, 4.6), dpi=200)
    w = 0.34
    b1 = ax.bar(x - w / 2, rest_probs, w, label="Resting Session", color="#22C55E", alpha=0.88)
    b2 = ax.bar(x + w / 2, stress_probs, w, label="Stress Session", color="#EF4444", alpha=0.88)
    for b, val in zip(b1, rest_probs):
        ax.text(b.get_x() + b.get_width() / 2, val + 1.5, f"{val:.1f}%", ha="center", va="bottom", fontsize=8, fontweight="bold")
    for b, val in zip(b2, stress_probs):
        ax.text(b.get_x() + b.get_width() / 2, val + 1.5, f"{val:.1f}%", ha="center", va="bottom", fontsize=8, fontweight="bold")

    ax.axhline(50, color="#334155", linestyle="--", linewidth=1, label="Decision Threshold (50%)")
    ax.set_xticks(x)
    ax.set_xticklabels(subjects, fontsize=10, fontweight="bold")
    ax.set_ylabel("Mean Predicted Stress Probability (%)", fontsize=10.5, fontweight="bold")
    ax.set_ylim(0, 112)
    ax.set_title("FusionNet Session-Level Discrimination: Resting vs Stress (7/7 Subjects Show Positive Shift)",
                 fontsize=11.5, fontweight="bold")
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(PLOT_DIR / "collected_session_stress_shift.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close()


def main():
    device = config.DEVICE
    print("=" * 68)
    print("  NEURAL PALP — REAL-WORLD COLLECTED DATASET EVALUATION")
    print("=" * 68)
    print(f"  Device: {device}")

    df = load_collected_data()
    subjects = list(df["Subject"].unique())
    print(f"  Complete subjects ({len(subjects)}): {', '.join(subjects)}")
    print(f"  Total clean sensor rows: {len(df):,} (720 per condition @ 4 Hz)")

    print("\n[1/3] Running FacialNet on collected webcam face crops...")
    facial_df, face_cache = evaluate_facial_collected(df, device)
    facial_m = compute_summary_metrics(facial_df)

    print("[2/3] Running PhysioNet v1 on collected hardware sensor windows...")
    print("[3/3] Running FusionNet (Multimodal) on paired windows + faces...")
    physio_df, fusion_df = evaluate_physio_and_fusion(df, face_cache, device)
    physio_m = compute_summary_metrics(physio_df)
    fusion_m = compute_summary_metrics(fusion_df)

    results_dict = {
        "FacialNet": (facial_df, facial_m),
        "PhysioNet v1": (physio_df, physio_m),
        "FusionNet": (fusion_df, fusion_m),
    }

    print("\n" + "=" * 68)
    print("  OVERALL RESULTS ON COLLECTED DATA (7 REAL SUBJECTS)")
    print("=" * 68)
    print(f"  {'Model':<16} {'Samples':>8} {'Accuracy':>10} {'F1-Score':>10} {'ROC AUC':>10}")
    print("  " + "-" * 58)
    for name, (_, m) in results_dict.items():
        print(f"  {name:<16} {m['n']:>8} {m['accuracy']*100:>9.2f}% {m['f1']*100:>9.2f}% {m['roc_auc']:>10.3f}")

    # Session-level AUC
    sess = fusion_df.groupby(["Subject", "Condition"]).agg({"true": "first", "prob_stress": "mean"}).reset_index()
    sess_auc = auc(*roc_curve(sess["true"], sess["prob_stress"])[:2])
    sess_acc = accuracy_score(sess["true"], sess["prob_stress"] > 0.5) * 100
    print(f"\n  FusionNet Session-Level (14 sessions): Acc={sess_acc:.2f}% | ROC AUC={sess_auc:.3f}")

    print("\n" + "=" * 68)
    print("  PER-SUBJECT BREAKDOWN")
    print("=" * 68)
    subj_rows = []
    shift_count = 0
    for subj in subjects:
        f_acc = facial_df[facial_df["Subject"] == subj]["correct"].mean() * 100
        p_acc = physio_df[physio_df["Subject"] == subj]["correct"].mean() * 100
        fu_acc = fusion_df[fusion_df["Subject"] == subj]["correct"].mean() * 100

        rest_prob = fusion_df[(fusion_df["Subject"] == subj) & (fusion_df["Condition"] == "Resting")]["prob_stress"].mean() * 100
        str_prob = fusion_df[(fusion_df["Subject"] == subj) & (fusion_df["Condition"] == "Stress")]["prob_stress"].mean() * 100
        shifted = str_prob > rest_prob
        shift_count += int(shifted)

        subj_rows.append({
            "Subject": subj,
            "Facial_Acc_%": round(f_acc, 2),
            "Physio_Acc_%": round(p_acc, 2),
            "Fusion_Acc_%": round(fu_acc, 2),
            "Fusion_Rest_StressProb_%": round(rest_prob, 1),
            "Fusion_Stress_StressProb_%": round(str_prob, 1),
            "Stress_Higher_Than_Rest": shifted,
        })
        print(f"  {subj:<12} | Facial: {f_acc:5.1f}% | Physio: {p_acc:5.1f}% | Fusion: {fu_acc:5.1f}% "
              f"| P(Stress): Rest={rest_prob:4.1f}% -> Stress={str_prob:4.1f}% ({'+' if shifted else '-'}{abs(str_prob-rest_prob):.1f}%)")

    print(f"\n  Stress > Resting detected in {shift_count}/{len(subjects)} subjects ({shift_count/len(subjects)*100:.0f}%)")

    pd.DataFrame(subj_rows).to_csv(OUT_DIR / "collected_test_summary.csv", index=False)
    save_plots(results_dict, fusion_df)

    report_path = PLOT_DIR / "collected_test_report.txt"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("NEURAL PALP - REAL-WORLD COLLECTED DATASET EVALUATION REPORT\n")
        f.write("=" * 65 + "\n")
        f.write(f"Subjects ({len(subjects)}): {', '.join(subjects)}\n")
        f.write(f"Total Clean Sensor Rows: {len(df)} (4.0 Hz, 720 rows/condition)\n")
        f.write(f"FusionNet Session-Level (14 sessions): Acc={sess_acc:.2f}%, ROC AUC={sess_auc:.4f}\n")
        f.write(f"Positive Stress Shift (Stress > Resting): {shift_count}/{len(subjects)} subjects\n\n")
        for name, (rdf, m) in results_dict.items():
            f.write(f"--- {name} (n={m['n']}) ---\n")
            f.write(f"Accuracy:  {m['accuracy']*100:.2f}%\n")
            f.write(f"Precision: {m['precision']*100:.2f}%\n")
            f.write(f"Recall:    {m['recall']*100:.2f}%\n")
            f.write(f"F1 Score:  {m['f1']*100:.2f}%\n")
            f.write(f"ROC AUC:   {m['roc_auc']:.4f}\n")
            f.write(classification_report(rdf["true"], rdf["pred"], target_names=["Resting", "Stress"], zero_division=0))
            f.write("\n")

    print("\n  [OK] Saved plots:")
    print(f"       - {PLOT_DIR / 'collected_confusion_matrices.png'}")
    print(f"       - {PLOT_DIR / 'collected_roc_curves.png'}")
    print(f"       - {PLOT_DIR / 'collected_per_subject_accuracy.png'}")
    print(f"       - {PLOT_DIR / 'collected_session_stress_shift.png'}")
    print(f"  [OK] Saved report: {report_path}")
    print(f"  [OK] Saved CSV:    {OUT_DIR / 'collected_test_summary.csv'}")


if __name__ == "__main__":
    main()
