# Neural Palp — Complete Project Master Document (For PPT & Viva)

> **Project Title:** Neural Palp — Multimodal Stress Detection System  
> **Core Pipeline:** Wearable Biosensors (`PhysioNet v1`) + Webcam Facial Expressions (`FacialNet`) $\rightarrow$ Late Multimodal Fusion (`FusionNet`) + Live Calibrated Web Dashboard (`app.py`)  
> **Final Status:** Trained, Benchmark-Evaluated, Real-World Hardware-Validated (7 Live Subjects), and Deployed with a 2-Page Minimalist Web Frontend.

---

## 1. Problem Statement & Motivation

Conventional stress detection methods suffer from major single-source limitations:
- **Questionnaires (PSS, PANAS):** Subjective, manual, and post-hoc (cannot detect stress in real time).
- **Physiological Sensors Alone (Wearable):** Sensitive to motion artifacts, electrode drift, and high inter-subject baseline variation.
- **Facial Expressions Alone (Camera):** Sensitive to lighting, head angle, and conscious expression suppression ("poker face" during mental workload).

**Our Solution — Neural Palp:**  
A **multimodal late-fusion deep learning system** that combines **wearable autonomic signals** (GSR/EDA, Skin Temperature, 3-Axis Accelerometer) with **webcam facial analysis**, plus **personal baseline calibration** and **context-aware wellness guidance**.

---

## 2. System Architecture & End-to-End Pipeline

```text
[ Wearable Band (ESP32) ]              [ Laptop Webcam ]              [ User Context (Page 1) ]
  GSR, Temp, MPU6050 IMU                 48×48 Grayscale Face           Activity & Medical Flags
         │                                       │                                │
         ▼ (Firebase @ 4 Hz)                     ▼ (Haar Crop [0, 1])             │
  Rolling 200-step Window                 FacialNet (ResNet-18)                   │
  (-GSR Polarity + Z-Score)                      │                                │
         │                                       │                                │
         ▼                                       │                                │
  PhysioNet v1 (1D-CNN + BiLSTM)                 │                                │
         │ (256-d)                               │ (256-d)                        │
         └──────────────► Concat (512-d) ◄───────┘                                │
                                │                                                 │
                                ▼                                                 ▼
                     FusionNet Dense Head ──► 8s Baseline Calibration ──► [ LOW / MEDIUM / HIGH ]
                                                                           + Wellness Guidance
                                                                           + CSV Storage (user_sessions/)
```

---

## 3. Chronological Project Journey (Start to Finish)

1. **Phase 1 — Baseline Multimodal Pipeline:**
   - Built `PhysioNet v1` (`1D-CNN + BiLSTM + 17-d Survey`), `FacialNet` (`ResNet-18`), and `FusionNet` (`Late Fusion`) in PyTorch.
   - Trained on **WorkStress3D** (20 subjects, 6 channels: `eda, bvp, temp, x, y, z`) with strict **subject-wise splits** (`14 Train / 3 Val / 3 Test`) to prevent subject leakage.
2. **Phase 2 — Facial Dataset Scale-Up:**
   - Upgraded facial stream from initial `83` images to **30,520 grayscale facial images** (`facial_dataset_2_class.csv`: `23,744` Train / `3,797` Val / `2,979` Test).
   - `FacialNet` reached **84.89% test accuracy**, boosting `FusionNet` to **81.12% test accuracy**.
3. **Phase 3 — IoT Hardware & Fast 4 Hz Collector (`collect_data_fast.py`):**
   - Integrated wearable hardware (`GSR`, `Temperature`, `MPU6050`) via **Firebase Realtime Database** (`wrist-band-6b8e4`).
   - Built a **4.0 Hz** (`0.25s`) background-polling collector (`collect_data_fast.py`) matching `PhysioNet`'s training sampling rate, capturing `10s` webcam snapshots and continuous `44.1 kHz` audio.
   - Packaged a plug-and-play collector bundle (`NeuralPalp_Collector.zip`) for multi-subject field collection.
4. **Phase 4 — Real-World 7-Subject Hardware Validation (`test_collected_data.py`):**
   - Collected live wearable + webcam data from **7 unseen subjects** (`10,080` clean 4 Hz sensor rows + `252` photos).
   - Identified and fixed **GSR polarity inversion** (raw ADC skin resistance drops during stress, whereas Empatica EDA conductance rises) and aligned the 6-channel wearable vector with zero-padded `BVP` (`0.0`).
   - **FusionNet achieved 70.24% accuracy (`0.704` AUC, `0.837` session AUC)** and detected positive stress shifts in **7/7 (100%) subjects**.
5. **Phase 5 — Calibrated 2-Page Web Dashboard (`app.py` + `templates/index.html`):**
   - Built a warm minimalist Flask web app following the 2-Page UI Architecture:
     - **Page 1:** User Profile, Physical Activity (`Resting`, `Walking`, `Running / Exercise`), Medical History (`Heart`, `Respiratory`, `None`), and Stored Assessments Table.
     - **Page 2:** Live Telemetry (`GSR`, `BVP/HR`, `Temp`, `Motion MPU`, `Face`, `Lighting`), Real-Time Classification (`LOW / MEDIUM / HIGH`), Live Stress Sparkline, and Automated Wellness Guidance.
   - Solved the live resting-face bias (`91.1%` uncalibrated $\rightarrow$ `29.8% LOW` calibrated) using an automatic **8-second logit-space personal baseline calibration** + GSR arousal tracking.
   - Added automatic per-user data storage (`user_sessions/<Name>_<Timestamp>/session_telemetry.csv` + `photos/` + `sessions_history.csv`).

---

## 4. Datasets Summary

| Dataset | Purpose | Size & Split | Key Details |
|---|---|---|---|
| **WorkStress3D (`60sn`)** | Physiological training & testing | `168,000` samples, `20` subjects $\rightarrow$ `1,660` windows (`1,162` Train / `249` Val / `249` Test) | `4.0 Hz`, 6 channels (`eda, bvp, temp, x, y, z`), `W=200`, `stride=100` (50% overlap) |
| **WorkStress3D Survey** | Subject baseline context | `17` standardized features across `20` subjects | PSS (`1`), PANAS (`10`), Demographics (`6`) |
| **Facial Expression (30K)** | FacialNet training & testing | `30,520` images $\rightarrow$ `23,744` Train / `3,797` Val / `2,979` Test | `48×48` grayscale, Binary (`0`: Non-Stress, `1`: Stress) |
| **Real-World Hardware Pilot** | Unseen real-device validation | **7 subjects**, `10,080` rows (`720` Rest + `720` Stress each), `252` photos (`222` faces) | Real Firebase `GSR`, `Temp`, `MPU6050` @ `4.0 Hz` + Webcam; `84` windows (`42` Rest, `42` Stress) |

---

## 5. Deep Learning Model Architectures

| Model | File | Backbone & Layers | Output Embedding | Checkpoint |
|---|---|---|---|---|
| **PhysioNet v1** | `models/physio_model.py` | 3× `Conv1D` (`32→64→128`, k=7,5,3) + BatchNorm + MaxPool + 2-Layer `BiLSTM` (128 hidden) + 17-d Survey concat | `256-d` temporal (+17-d survey) | `checkpoints/physio_best.pth` |
| **FacialNet** | `models/facial_model.py` | Modified `ResNet-18` (1-ch `conv1` from averaged RGB weights; `layer1–2` frozen; `layer3–4` fine-tuned) | `256-d` spatial | `checkpoints/facial_best.pth` |
| **FusionNet** | `models/fusion_model.py` | Late Fusion: `Concat(256-d Physio, 256-d Facial) = 512-d` $\rightarrow$ `FC(512→256)→BN→ReLU→Drop(0.5)→FC(256→64)→FC(64→2)` | `2` classes (`Not Stressed / Stressed`) | `checkpoints/fusion_best.pth` |

**Two-Phase Fusion Training Strategy (`train_fusion.py`):**
- **Phase 1 (Epochs 1–25):** Freeze `PhysioNet` & `FacialNet`; train only the Fusion head (`LR = 1e-3`).
- **Phase 2 (Epochs 26–50):** Unfreeze sub-models (keeping ResNet `layer1–2` frozen) and fine-tune end-to-end (`LR = 1e-4`).

---

## 6. Complete Results Matrix

### 6.1 Stage 1 — Held-Out Benchmark Test Splits (`evaluate.py`)

| Model | Test Samples ($n$) | Accuracy | Precision (Weighted) | Recall (Weighted) | F1-Score (Weighted) |
|---|---:|---:|---:|---:|---:|
| **PhysioNet v1** | 249 windows (Subj 18–20) | 51.00% | 49.57% | 51.00% | 48.36% |
| **FacialNet** | 2,979 images (`PrivateTest`) | **84.89%** | **84.95%** | **84.89%** | **84.91%** |
| **FusionNet** | 249 paired windows | **81.12%** | **81.14%** | **81.12%** | **81.13%** |

### 6.2 Stage 2 — Real-World Hardware & Webcam Pilot (`test_collected_data.py`, 7 Subjects)

*(Evaluated with `-GSR` conductance alignment, zero-padded unavailable `BVP` (`0.0`), and tight `[0, 1]` face crops.)*

| Model | Samples ($n$) | Accuracy | Precision | Recall | F1-Score | ROC AUC |
|---|---:|---:|---:|---:|---:|---:|
| **FacialNet** *(Webcam)* | 222 | 63.06% | 63.03% | 63.06% | 62.97% | 0.662 |
| **PhysioNet v1** *(Wearable)* | 84 | 53.57% | 65.95% | 53.57% | 42.39% | 0.691 |
| **FusionNet** *(Multimodal)* | **84** | **70.24%** | **71.73%** | **70.24%** | **69.72%** | **0.704** |

- **Session-Level Discrimination (`14 sessions`):** **64.29% Accuracy**, **0.837 ROC AUC**
- **Directional Stress Detection:** **7 / 7 subjects (100%)** showed higher stress probability in Stress vs Resting!

| Subject | FacialNet Acc | PhysioNet Acc | **FusionNet Acc** | Resting $P(\text{Stress})$ $\rightarrow$ Stress $P(\text{Stress})$ | Stress Shift ($\Delta$) |
|---|---:|---:|---:|---:|---:|
| **Navya** | 82.9% | 58.3% | **91.7%** | `6.5%` $\rightarrow$ `64.1%` | **+57.7%** |
| **Arushi** | 66.7% | 66.7% | **75.0%** | `47.5%` $\rightarrow$ `87.5%` | **+40.0%** |
| **kanishka** | 70.4% | 50.0% | **75.0%** | `53.2%` $\rightarrow$ `88.7%` | **+35.5%** |
| **Shatakshi** | 54.3% | 41.7% | **66.7%** | `62.1%` $\rightarrow$ `94.3%` | **+32.2%** |
| **Smridhi** | 42.4% | 58.3% | **66.7%** | `44.1%` $\rightarrow$ `45.5%` | **+1.3%** |
| **Harshita** | 63.9% | 50.0% | **58.3%** | `28.9%` $\rightarrow$ `49.6%` | **+20.6%** |
| **japleen** | 62.5% | 50.0% | **58.3%** | `66.7%` $\rightarrow$ `82.5%` | **+15.8%** |

---

## 7. Key Engineering Challenges Solved

1. **Sampling Rate Alignment (`0.1 Hz` $\rightarrow$ `4.0 Hz`):**  
   Upgraded the collector from 10-second intervals (`0.1 Hz`) to non-blocking background Firebase polling at `4.0 Hz` (`0.25s`), producing `720` samples per 3-minute session cleanly matching `PhysioNet`'s `200`-step window requirement.
2. **GSR Sensor Polarity Mismatch:**  
   Raw ESP32 ADC reads skin *resistance* (which drops during stress: `1472.9 → 1383.7`), opposite to WorkStress3D Empatica *conductance* (`1.187 → 1.634`). Inverting `-GSR` boosted `PhysioNet` real-world ROC AUC from **`0.164` $\rightarrow$ `0.691`**.
3. **Facial Crop & Scaling Alignment:**  
   Matching FER training preprocessing (tight `margin=0.0` Haar face box, `[0, 1]` scaling instead of `[-1, 1]`) boosted `FacialNet` real-world accuracy from **`52.70%` $\rightarrow$ `63.06%`**.
4. **Resting-Face Calibration in Live Web App:**  
   Uncalibrated `FacialNet` scored neutral resting faces at `75%–99%` stress (`91.1%` mean on live resting session). Adding an **8-second logit-space personal baseline calibration** reduced resting false-positives from **`91.1%` (`HIGH`) $\rightarrow$ `29.8%` (`LOW`)** while preserving sensitivity to actual stress increases.

---

## 8. Slide-by-Slide PPT Mapping (Using `yoyoyoyoy/` Graphics)

| Slide | Topic | Key Points to Put on Slide | Image to Insert (`yoyoyoyoy/` or Screenshot) |
|---|---|---|---|
| **1** | Title | Neural Palp — Multimodal Stress Detection System + Team Info | — |
| **2** | Problem & Motivation | Single-modality flaws (motion drift, poker face, subjective surveys) $\rightarrow$ Multimodal Fusion | — |
| **3** | Objectives | Hardware + Firebase, Deep Learning (`PhysioNet`, `FacialNet`, `FusionNet`), Real-World Validation, Live Web UI | — |
| **4** | System Architecture | End-to-end multimodal pipeline & layer details | `fig1_pipeline.png`, `architecture_diagram.png` |
| **5** | DFD & Workflow | Context diagram, Level-1 DFD, Swimlane / Use-case | `dfd_level0.png`, `dfd_level1.png`, `swimlane_diagram.png` |
| **6** | Datasets & Hardware | WorkStress3D (20 subj), 30K Facial (`2,979` test), 7-Subject Hardware Pilot (`10,080` rows @ `4 Hz`) | Firebase Console + Photo/CSV screenshots |
| **7** | Model Architectures | `PhysioNet v1`, `FacialNet` (ResNet-18), `FusionNet` (2-Phase Late Fusion) | `physio_training_curves.png`, `facial_training_curves.png`, `fusion_training_curves.png` |
| **8** | Benchmark Results | FacialNet `84.89%`, FusionNet `81.12%`, PhysioNet `51.00%` | `accuracy_comparison.png`, `facial_confusion_matrix.png`, `fusion_confusion_matrix.png` |
| **9** | Real-World Validation | 7 live subjects, hardware-only inputs: **FusionNet `70.24%` (`0.837` Session AUC), 7/7 stress shift** | `collected_session_stress_shift.png`, `collected_confusion_matrices.png`, `collected_roc_curves.png` |
| **10** | Web Frontend & Storage | 2-Page Minimalist UI, 8s baseline calibration, `LOW/MEDIUM/HIGH`, Wellness Guidance, `user_sessions/` CSV | Screenshots of `http://127.0.0.1:5000` (Page 1 & Page 2) |
| **11** | Conclusion & Future Scope | Validated end-to-end; Future: MAX30102 real PPG sensor, mobile edge TFLite, auto baseline learning | — |

---

## 9. Important Viva Questions & Ready Answers

- **Q1: Why did `FusionNet` get `81.12%` when `FacialNet` alone got `84.89%` on benchmark, while on real hardware `FusionNet` (`70.24%`) beat `FacialNet` (`63.06%`)?**  
  *Answer:* The 30K facial benchmark contains posed/clear emotional images where vision alone is very strong (`84.89%`), whereas `WorkStress3D` physiological data has only 20 subjects (`51%`). However, in **real-world conditions** (neutral/subtle faces during mental math), `FacialNet` drops to `63.06%` — here physiological arousal cues help `FusionNet` recover to **`70.24%`**, outperforming both single modalities!
- **Q2: Why did you need a `200`-sample buffer?**  
  *Answer:* `PhysioNet v1` processes `200` timesteps (`50 seconds` at `4.0 Hz`) to capture temporal trends like gradual sweat (GSR) and temperature shifts rather than single instantaneous values.
- **Q3: Why did you add 8-second baseline calibration in the live web UI?**  
  *Answer:* Every individual has a different resting skin conductance and resting facial expression (e.g., an unsmiling focused face). Subtracting each user's 8-second calm baseline in logit space calibrates the threshold per person, avoiding false `HIGH` alerts at rest while accurately catching upward stress shifts.
- **Q4: How did you prevent data leakage during training & testing?**  
  *Answer:* All physiological splits are strictly **subject-wise** (`1–14` Train, `15–17` Val, `18–20` Test), the 30K facial set uses the official `PrivateTest` split, and our 7-subject real-world hardware test zero-pads unavailable `BVP` so only genuine hardware sensors and webcam frames are evaluated.

---

## 10. Quick Commands Reference

```bash
# Launch 2-Page Web App (Live Monitoring + Data Storage)
python app.py

# Run Real-World 7-Subject Hardware Evaluation
python test_collected_data.py

# Run Benchmark Test Evaluations
python evaluate.py --model facial
python evaluate.py --model physio
python evaluate.py --model fusion

# Run CLI Live Demo
python live_demo.py

# Collect New 4 Hz Hardware Dataset
python collect_data_fast.py
```
