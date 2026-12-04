"""
Physiological Signal Dataset v2.
Supports:
- Window filtering by purity (drop windows where < 90% share one label)
- Per-subject and global normalization
- Hand-crafted feature extraction (EDA, BVP, Temp, Accel)
- LOSO cross-validation folds
- Flexible window size and stride
- Survey features toggle
"""

import os
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.signal as signal
from sklearn.preprocessing import StandardScaler, LabelEncoder
import torch
from torch.utils.data import Dataset, DataLoader

# Resolve dataset paths safely
DATA_DIR = Path("data 1") if Path("data 1").exists() else Path("data1")
SURVEY_ROOT = Path("Stress analysis from physiological data under pressure WorkStress3D Dataset") / "Survey"


def load_raw_physio(file_name="physiological_signals_60sn.csv"):
    """Load raw physiological CSV and normalize column names."""
    csv_path = DATA_DIR / file_name
    if not csv_path.exists():
        # Fallback to alternate folder if needed
        alt_path = Path("data1") / file_name
        if alt_path.exists():
            csv_path = alt_path
        else:
            raise FileNotFoundError(f"Could not find {file_name} in {DATA_DIR} or data1")

    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]
    if "subjet" in df.columns:
        df = df.rename(columns={"subjet": "Subject"})
    return df


def load_survey_dict():
    """Load survey features per subject (17 features)."""
    pss = pd.read_csv(SURVEY_ROOT / "generalStressTest.csv")[["Subject", "TotalPoints"]]
    panas = pd.read_csv(SURVEY_ROOT / "PANAS.csv")
    panas_cols = [c for c in panas.columns if c.startswith("C")]

    demo = pd.read_csv(SURVEY_ROOT / "demographic.csv", encoding="utf-8")
    le_gender = LabelEncoder()
    demo["Gender_enc"] = le_gender.fit_transform(demo["Gender"])
    le_marital = LabelEncoder()
    demo["Marital_enc"] = le_marital.fit_transform(demo["MaritalStatus"])
    le_smoking = LabelEncoder()
    demo["Smoking_enc"] = le_smoking.fit_transform(demo["SmokingStatus"])

    demo_features = demo[["Subject", "Gender_enc", "Age", "Height(cm)", "Weight(kg)",
                          "Marital_enc", "Smoking_enc"]]

    survey = pss.merge(panas[["Subject"] + panas_cols], on="Subject").merge(demo_features, on="Subject")
    feat_cols = [c for c in survey.columns if c != "Subject"]

    scaler = StandardScaler()
    survey[feat_cols] = scaler.fit_transform(survey[feat_cols])

    survey_dict = {}
    for _, row in survey.iterrows():
        s = int(row["Subject"])
        survey_dict[s] = row[feat_cols].values.astype(np.float32)
    return survey_dict, len(feat_cols)


def extract_windows_from_df(
    df,
    window_size=200,
    stride=100,
    purity_thresh=0.9,
    norm_type="per_subject",  # 'per_subject', 'global', or 'none'
    channels=["eda", "bvp", "temp", "x", "y", "z"]
):
    """
    Extract sliding windows per subject with label purity filtering.

    Returns:
        windows: np.ndarray (N, window_size, len(channels))
        labels: np.ndarray (N,) -> binary (0=Not Stressed, 1=Stressed)
        subjects: np.ndarray (N,)
        stats: dict with total_windows, dropped_windows, drop_rate
    """
    df = df.copy()
    df[channels] = df[channels].astype(np.float32)

    # Apply per-subject normalization to raw continuous signal if requested
    if norm_type == "per_subject":
        for subj, group in df.groupby("Subject"):
            means = group[channels].mean()
            stds = group[channels].std().replace(0, 1.0)
            df.loc[group.index, channels] = (group[channels] - means) / stds
    elif norm_type == "global":
        scaler = StandardScaler()
        df[channels] = scaler.fit_transform(df[channels])

    windows = []
    labels = []
    subjects = []

    total_count = 0
    dropped_count = 0

    for subj, group in df.groupby("Subject"):
        sig_data = group[channels].values.astype(np.float32)
        raw_emotions = group["emotion"].values.astype(int)
        # Binary mapping: 0 and 2 -> 0 (Not Stressed), 1 -> 1 (Stressed)
        bin_emotions = np.where(raw_emotions == 1, 1, 0)

        n_steps = len(sig_data)
        for start in range(0, n_steps - window_size + 1, stride):
            total_count += 1
            end = start + window_size
            win_labels = bin_emotions[start:end]

            # Purity check
            c0 = (win_labels == 0).sum()
            c1 = (win_labels == 1).sum()
            majority = 0 if c0 >= c1 else 1
            majority_count = max(c0, c1)

            if majority_count / float(window_size) >= purity_thresh:
                windows.append(sig_data[start:end])
                labels.append(majority)
                subjects.append(subj)
            else:
                dropped_count += 1

    windows = np.array(windows, dtype=np.float32)
    labels = np.array(labels, dtype=np.int64)
    subjects = np.array(subjects, dtype=np.int64)

    stats = {
        "total_windows": total_count,
        "dropped_windows": dropped_count,
        "kept_windows": len(windows),
        "drop_rate": (dropped_count / total_count * 100.0) if total_count > 0 else 0.0
    }

    return windows, labels, subjects, stats


def extract_handcrafted_features(windows):
    """
    Extract window-level engineered features:
    - EDA: mean, std, slope, peak count
    - BVP: heart rate, HRV (SDNN, RMSSD)
    - Temp: slope, mean, std
    - Accel: energy, magnitude std
    """
    feat_matrix = []
    t = np.arange(windows.shape[1])

    for i in range(len(windows)):
        win = windows[i]
        eda = win[:, 0]
        bvp = win[:, 1]
        temp = win[:, 2]
        x, y, z = win[:, 3], win[:, 4], win[:, 5]

        # 1. EDA features
        eda_mean = float(np.mean(eda))
        eda_std = float(np.std(eda))
        eda_slope = float(np.polyfit(t, eda, 1)[0]) if len(t) > 1 else 0.0
        peaks_eda, _ = signal.find_peaks(eda, distance=5)
        eda_peaks = float(len(peaks_eda))

        # 2. BVP heart rate & HRV
        # Use robust peak finding
        std_bvp = float(np.std(bvp))
        peaks_bvp, _ = signal.find_peaks(bvp, distance=8, prominence=max(0.1, std_bvp * 0.3))
        if len(peaks_bvp) < 2:
            peaks_bvp, _ = signal.find_peaks(bvp, distance=5)

        if len(peaks_bvp) >= 2:
            ibi = np.diff(peaks_bvp).astype(np.float64)
            hr = float(len(peaks_bvp)) / len(bvp)
            hrv_sdnn = float(np.std(ibi))
            hrv_rmssd = float(np.sqrt(np.mean(np.diff(ibi)**2))) if len(ibi) >= 2 else 0.0
        else:
            hr = 0.0
            hrv_sdnn = 0.0
            hrv_rmssd = 0.0

        # 3. Temperature features
        temp_slope = float(np.polyfit(t, temp, 1)[0]) if len(t) > 1 else 0.0
        temp_mean = float(np.mean(temp))
        temp_std = float(np.std(temp))

        # 4. Accelerometer energy & dynamics
        accel_energy = float(np.mean(x**2 + y**2 + z**2))
        accel_mag = np.sqrt(x**2 + y**2 + z**2)
        accel_mag_std = float(np.std(accel_mag))

        feat_vector = [
            eda_mean, eda_std, eda_slope, eda_peaks,
            hr, hrv_sdnn, hrv_rmssd,
            temp_slope, temp_mean, temp_std,
            accel_energy, accel_mag_std
        ]
        feat_matrix.append(feat_vector)

    return np.array(feat_matrix, dtype=np.float32)


class PhysioTorchDataset(Dataset):
    """PyTorch Dataset for physiological windows."""

    def __init__(self, windows, labels, subjects, survey_dict=None, augment=False):
        self.windows = windows  # (N, T, 6)
        self.labels = labels
        self.subjects = subjects
        self.survey_dict = survey_dict
        self.augment = augment

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, idx):
        win = self.windows[idx].copy()  # (T, 6)

        if self.augment:
            # 1. Jitter (Gaussian noise)
            noise = np.random.normal(0, 0.05, size=win.shape).astype(np.float32)
            win = win + noise

            # 2. Scaling (random factor in [0.85, 1.15])
            scale = np.random.uniform(0.85, 1.15)
            win = win * scale

            # 3. Random circular shift / roll along time axis
            shift = np.random.randint(-15, 16)
            win = np.roll(win, shift, axis=0)

        # Transpose to (6, T) for Conv1D
        tensor_win = torch.FloatTensor(win).permute(1, 0)
        label = torch.tensor(self.labels[idx], dtype=torch.long)

        if self.survey_dict is not None:
            s_id = int(self.subjects[idx])
            s_feat = self.survey_dict.get(s_id, np.zeros(17, dtype=np.float32))
            survey_tensor = torch.FloatTensor(s_feat)
            return tensor_win, survey_tensor, label
        else:
            return tensor_win, label
