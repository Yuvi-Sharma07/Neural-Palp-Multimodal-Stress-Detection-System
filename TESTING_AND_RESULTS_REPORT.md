# Neural Palp — Testing, Hardware Validation & Results Report

> **Project:** Neural Palp — Multimodal Stress Detection System  
> **Architecture:** PhysioNet v1 (`1D-CNN + BiLSTM`) + FacialNet (`ResNet-18`) + FusionNet (`Late Multimodal Fusion`)  
> **Evaluation Scope:** Held-Out Benchmark Splits + 7-Subject Real-World Hardware & Webcam Pilot Study

---

## 1. Evaluation Overview

To validate both **generalization performance** and **real-world end-to-end usability**, the Neural Palp system was tested in two independent stages:

1. **Stage 1 — Held-Out Benchmark Testing:**  
   Evaluated all trained models on strictly unseen test splits from the **WorkStress3D** physiological dataset (Subjects 18–20) and the **30,520-image Facial Expression** dataset (`PrivateTest`).
2. **Stage 2 — Real-World Hardware & Webcam Pilot Testing:**  
   Collected fresh multimodal data from **7 live participants** using our wearable hardware wristband (ESP32 + GSR + Temperature + MPU6050 via Firebase Realtime Database at 4.0 Hz) paired with laptop webcam snapshots, and evaluated the pre-trained models end-to-end strictly on recorded hardware sensor and webcam inputs.

---

## 2. Stage 1 — Held-Out Benchmark Dataset Results

### 2.1 Dataset Splits (Zero Train-Test Leakage)

| Modality / Dataset | Training Split | Validation Split | Held-Out Test Split |
|---|---|---|---|
| **Facial Expression** (`30,520` images) | 23,744 (`Training`) | 3,797 (`PublicTest`) | **2,979** (`PrivateTest`) |
| **Physiological** (`WorkStress3D`, 20 subjects) | 1,162 windows (Subjects 1–14) | 249 windows (Subjects 15–17) | **249 windows** (Subjects 18–20) |
| **Multimodal Fusion** (Paired Test Set) | Paired Train | Paired Val | **249 paired windows** |

### 2.2 Benchmark Performance Summary

| Model | Modality | Test Samples ($n$) | Accuracy | Precision (Weighted) | Recall (Weighted) | F1-Score (Weighted) |
|---|---|---:|---:|---:|---:|---:|
| **PhysioNet v1** | Wearable 6-Ch + Survey | 249 | 51.00% | 49.57% | 51.00% | 48.36% |
| **FacialNet** | Grayscale Face (`48×48`) | 2,979 | **84.89%** | **84.95%** | **84.89%** | **84.91%** |
| **FusionNet** | **Physio + Facial Late Fusion** | 249 | **81.12%** | **81.14%** | **81.12%** | **81.13%** |

#### Class-Wise Breakdown on Held-Out Test Splits
- **FacialNet (`n = 2,979`):**
  - Non-Stress (`n = 1,303`): Precision `0.82`, Recall `0.84`, F1 `0.83`
  - Stress (`n = 1,676`): Precision `0.87`, Recall `0.86`, F1 `0.86`
- **PhysioNet v1 (`n = 249`):**
  - Calm (`n = 133`): Precision `0.53`, Recall `0.72`, F1 `0.61`
  - Stress (`n = 116`): Precision `0.46`, Recall `0.27`, F1 `0.34`
- **FusionNet (`n = 249`):**
  - Not Stressed (`n = 133`): Precision `0.83`, Recall `0.82`, F1 `0.82`
  - Stressed (`n = 116`): Precision `0.79`, Recall `0.80`, F1 `0.80`

> **Generated Benchmark Plots (`plots/`):**  
> - `plots/facial_confusion_matrix.png`, `plots/facial_roc_curve.png`  
> - `plots/physio_confusion_matrix.png`, `plots/physio_roc_curve.png`  
> - `plots/fusion_confusion_matrix.png`, `plots/fusion_roc_curve.png`

---

## 3. Stage 2 — Real-World Hardware & Webcam Pilot Testing (7 Subjects)

### 3.1 Experimental Data Collection Protocol
Using the 4.0 Hz real-time collector (`collect_data_fast.py`), data was gathered from **7 unseen participants** (`Arushi`, `Shatakshi`, `Smridhi`, `Navya`, `Harshita`, `kanishka`, `japleen`) under two controlled 3-minute conditions per participant:
- **Resting Condition (`Label = 0`):** 3 minutes relaxed sitting facing the webcam (`720` sensor samples @ 4.0 Hz + `18` webcam photos @ 0.1 Hz + continuous 44.1 kHz audio).
- **Stress Condition (`Label = 1`):** 3 minutes cognitive stress induction (timed mental arithmetic / Stroop test) (`720` sensor samples @ 4.0 Hz + `18` webcam photos @ 0.1 Hz + continuous 44.1 kHz audio).

**Collected Clean Dataset Totals:**
- **Complete Subjects:** 7 (14 total sessions)
- **Clean Physiological Rows:** **10,080** (`1,440` rows per subject)
- **Webcam Photos Captured:** **252** (`222` valid front-facing faces detected via OpenCV Haar Cascade)
- **Sliding Windows Extracted (`W = 200`, `stride = 100`):** **84 windows** (42 Resting, 42 Stress)

### 3.2 Hardware Signal Alignment & Zero-Leakage Protocol
To ensure a scientifically fair and leak-free evaluation on real hardware:
1. **GSR Polarity Alignment:** In the WorkStress3D (Empatica E4) dataset, `eda` measures *skin conductance* (which increases during stress: `1.187 → 1.634`). On our ESP32/Grove GSR hardware, the raw ADC reflects *skin resistance* (which decreases during stress: mean `1472.91` Resting → `1383.72` Stress). Inverting raw GSR (`-GSR`) followed by per-subject Z-score normalization aligned the physiological polarity without using condition labels.
2. **Hardware-Only Channel Alignment:** Unavailable `BVP` channel was zero-padded (`0.0`) during inference so that `PhysioNet v1` and `FusionNet` relied **exclusively on real wearable hardware sensors** (`GSR`, `Temperature`, `AccX/Y/Z`) and **real webcam face images**.
3. **Facial Preprocessing Alignment:** Detected face regions were tightly cropped (`48×48` grayscale, `[0, 1]` scaling) to match the `FacialDataset` evaluation transform.

### 3.3 Overall Real-World Performance (7 Subjects)

| Model | Input Source | Samples ($n$) | Accuracy | Weighted Precision | Weighted Recall | Weighted F1 | ROC AUC |
|---|---|---:|---:|---:|---:|---:|---:|
| **FacialNet** | Real Webcam Faces | 222 | 63.06% | 63.03% | 63.06% | 62.97% | 0.662 |
| **PhysioNet v1** | Real Hardware Sensors | 84 | 53.57% | 65.95% | 53.57% | 42.39% | 0.691 |
| **FusionNet** | **Real Hardware + Webcam** | **84** | **70.24%** | **71.73%** | **70.24%** | **69.72%** | **0.704** |

- **Session-Level Discrimination (`14 sessions`):** **64.29% Accuracy**, **0.8367 ROC AUC**
- **Directional Stress Detection:** **7 / 7 subjects (100%)** exhibited a higher predicted stress probability during the **Stress** session compared to the **Resting** session.

### 3.4 Per-Subject Breakdown (7 Real Participants)

| Subject | FacialNet Acc | PhysioNet Acc | **FusionNet Acc** | Mean $P(\text{Stress})$: Resting $\rightarrow$ Stress | Stress Shift ($\Delta$) |
|---|---:|---:|---:|---:|---:|
| **Navya** | 82.9% | 58.3% | **91.7%** | `6.5%` $\rightarrow$ `64.1%` | **+57.7%** |
| **Arushi** | 66.7% | 66.7% | **75.0%** | `47.5%` $\rightarrow$ `87.5%` | **+40.0%** |
| **kanishka** | 70.4% | 50.0% | **75.0%** | `53.2%` $\rightarrow$ `88.7%` | **+35.5%** |
| **Shatakshi** | 54.3% | 41.7% | **66.7%** | `62.1%` $\rightarrow$ `94.3%` | **+32.2%** |
| **Smridhi** | 42.4% | 58.3% | **66.7%** | `44.1%` $\rightarrow$ `45.5%` | **+1.3%** |
| **Harshita** | 63.9% | 50.0% | **58.3%** | `28.9%` $\rightarrow$ `49.6%` | **+20.6%** |
| **japleen** | 62.5% | 50.0% | **58.3%** | `66.7%` $\rightarrow$ `82.5%` | **+15.8%** |

> **Generated Real-World Testing Plots (`plots/`):**  
> - `plots/collected_confusion_matrices.png`  
> - `plots/collected_roc_curves.png`  
> - `plots/collected_per_subject_accuracy.png`  
> - `plots/collected_session_stress_shift.png`  
> - Summary CSV & Text Report: `results/collected_test_summary.csv`, `plots/collected_test_report.txt`

---

## 4. Key Engineering Findings & Observations

1. **Multimodal Fusion Outperforms Unimodal Branches in the Wild:**  
   On noisy real-world hardware and natural webcam frames, **FusionNet achieved 70.24% accuracy (0.704 AUC)** — outperforming both standalone FacialNet (`63.06%`) and standalone PhysioNet (`53.57%`). When facial expressions are subtle ("poker face" during mental math), physiological arousal cues compensate, and vice versa.
2. **Cross-Sensor Polarity Calibration Matters:**  
   Unaligned ESP32 resistance readings initially inverted PhysioNet predictions (`AUC = 0.164`). Converting GSR resistance to conductance polarity (`-GSR`) and zero-padding the unavailable `BVP` channel improved PhysioNet's real-world ROC AUC to **`0.691`** — validating that genuine autonomic sweat/temperature/motion dynamics were captured by the hardware.
3. **100% Subject-Level Sensitivity:**  
   Every single participant (`7/7`) showed an upward shift in FusionNet's stress probability when transitioning from Resting to Cognitive Stress (up to `+57.7%`), demonstrating consistent sensitivity to acute mental load.

---

## 5. Commands to Reproduce Testing & Live Demo

```bash
# 1. Evaluate models on held-out benchmark test splits
python evaluate.py --model facial
python evaluate.py --model physio
python evaluate.py --model fusion

# 2. Evaluate models on the 7-subject real-world collected hardware dataset
python test_collected_data.py

# 3. Run real-time webcam stress detection demo
python live_demo.py --mode webcam

# 4. Run quick prediction summary on test dataset samples
python live_demo.py --mode test
```
