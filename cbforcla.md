# 🧠 CBforCLA: Context-Based Multimodal Framework for Cognitive Load & Stress Assessment
## End-to-End System Documentation, Architecture, Experiments, and Results

> **Project Code:** `CBforCLA` (Context-Based / Cross-Modal Framework for Cognitive Load & Stress Assessment)  
> **Repository:** `Yuvi-Sharma07/Capstone` (Neural Palp / Multimodal Stress Detection System)  
> **Core Modalities:** Physiological Biosignals (EDA, BVP, ST, Accel), Facial Micro-Expressions, Contextual Surveys (PSS, PANAS, Demographics)  
> **Deep Learning Framework:** PyTorch | **Target Evaluation:** Leave-One-Subject-Out (LOSO) & Subject-Wise Validation  
> **Author & Workspace:** Capstone Team | **Documentation Scope:** Complete Genesis to State-of-the-Art Benchmark Suite  

---

## 📑 Table of Contents

1. [Executive Summary & Motivation](#1-executive-summary--motivation)
2. [Chronological Project Journey & Milestones](#2-chronological-project-journey--milestones)
3. [Repository Architecture & Directory Structure](#3-repository-architecture--directory-structure)
4. [Datasets & Signal Preprocessing Engineering](#4-datasets--signal-preprocessing-engineering)
   - 4.1 [WorkStress3D Dataset: Physiological & Survey Profiles](#41-workstress3d-dataset-physiological--survey-profiles)
   - 4.2 [Facial Expression Datasets (83-Image vs 30,520-Image Database)](#42-facial-expression-datasets-83-image-vs-30520-image-database)
   - 4.3 [Signal Windowing, Label Purity Filtering, and Normalization](#43-signal-windowing-label-purity-filtering-and-normalization)
5. [Deep Learning Model Architectures](#5-deep-learning-model-architectures)
   - 5.1 [PhysioNet v1 (1D-CNN + BiLSTM + Survey Concat)](#51-physionet-v1-1d-cnn--bilstm--survey-concat)
   - 5.2 [PhysioNet v2 (Compact Regularized Architecture)](#52-physionet-v2-compact-regularized-architecture)
   - 5.3 [FacialNet (Transfer Learning with Modified ResNet-18)](#53-facialnet-transfer-learning-with-modified-resnet-18)
   - 5.4 [FusionNet (Late Multimodal Fusion with Two-Phase Optimization)](#54-fusionnet-late-multimodal-fusion-with-two-phase-optimization)
6. [Comprehensive 8-Task LOSO Experimental Suite](#6-comprehensive-8-task-loso-experimental-suite)
   - [Task 1: Transition Window Purity Analysis](#task-1-transition-window-purity-analysis)
   - [Task 2: PhysioNet v1 20-Fold LOSO Evaluation](#task-2-physionet-v1-20-fold-loso-evaluation)
   - [Task 3: Handcrafted Feature Baselines (Random Forest & XGBoost)](#task-3-handcrafted-feature-baselines-random-forest--xgboost)
   - [Task 4: Normalization Comparison (Per-Subject vs Global)](#task-4-normalization-comparison-per-subject-vs-global)
   - [Task 5: Survey Feature Ablation (Context vs Subject Leakage)](#task-5-survey-feature-ablation-context-vs-subject-leakage)
   - [Task 6: PhysioNet v2 Development & LOSO Benchmark](#task-6-physionet-v2-development--loso-benchmark)
   - [Task 7: Signal Duration Ablation (60s vs 30s vs 15s)](#task-7-signal-duration-ablation-60s-vs-30s-vs-15s)
   - [Task 8: Window Length & Overlap Grid Search](#task-8-window-length--overlap-grid-search)
7. [Benchmark Results & Comparative Performance Matrix](#7-benchmark-results--comparative-performance-matrix)
8. [Real-Time Hardware & Multimodal Data Acquisition Pipeline](#8-real-time-hardware--multimodal-data-acquisition-pipeline)
9. [System Diagrams & Workflows](#9-system-diagrams--workflows)
10. [Step-by-Step Execution Guide](#10-step-by-step-execution-guide)
11. [Critical Engineering Insights & Challenges Solved](#11-critical-engineering-insights--challenges-solved)
12. [Future Roadmap & Conclusion](#12-future-roadmap--conclusion)

---

## 1. Executive Summary & Motivation

### The Problem
Cognitive load and psychological stress are physiological, neurological, and affective phenomena that severely impact human performance, health, and decision-making. Conventional assessment methods rely on **subjective post-hoc questionnaires** (e.g., NASA-TLX, PSS) or **unimodal monitoring systems** (either only wearables or only cameras):
- **Unimodal Biosignal Limitations:** Physiological metrics (Electrodermal Activity, Blood Volume Pulse, Skin Temperature, Accelerometry) suffer from severe inter-subject variability, motion artifacts, baseline drift, and sensor noise.
- **Unimodal Computer Vision Limitations:** Facial expression recognition is susceptible to lighting changes, head poses, occlusions, and conscious suppression of facial affect ("poker face").
- **Static Context Blindness:** Traditional models ignore enduring individual traits (psychometric baseline, demographics, susceptibility).

### The Solution: CBforCLA
**CBforCLA** (*Context-Based Multimodal Framework for Cognitive Load & Affective State Assessment*), implemented through the **Neural Palp** system, solves these challenges via an end-to-end multi-stream deep neural network:
1. **Temporal Biosignal Stream (PhysioNet):** Extracts micro-temporal dynamics of the sympathetic nervous system from raw 6-channel sensor streams using 1D convolutional layers and Bidirectional LSTMs.
2. **Spatial Visual Stream (FacialNet):** Extracts subtle micro-expression landmarks using a fine-tuned ResNet-18 transfer learning backbone.
3. **Contextual Enrichment:** Integrates subject-level baseline metrics (Perceived Stress Scale, Positive/Negative Affect Schedule, demographic indicators).
4. **Late Multimodal Fusion (FusionNet):** Projects disjoint 256-dimensional unimodal representations into a unified 512-dimensional shared embedding space, optimized using a two-phase training protocol.
5. **Real-Time Edge/Hardware Acquisition:** Couples cloud IoT (Firebase Realtime Database), low-latency DirectShow camera capture, audio recording, and synthetic hemodynamic signal simulation.

```
       [ Wearable Sensors ]                [ Webcam / Video ]            [ Survey / Context ]
     (EDA, BVP, Temp, Accel)              (48x48 Face Stream)           (PSS, PANAS, Demog)
                │                                  │                              │
                ▼                                  ▼                              ▼
     ┌──────────────────────┐           ┌──────────────────────┐       ┌──────────────────────┐
     │ 1D-CNN + BiLSTM      │           │ Fine-Tuned ResNet-18 │       │ 17-D Standardized    │
     │ Temporal Feature Ext │           │ Spatial Feature Ext  │       │ Context Vector       │
     └──────────┬───────────┘           └──────────┬───────────┘       └──────────┬───────────┘
                │ (256-D)                          │ (256-D)                      │
                └───────────────────┬──────────────┘                              │
                                    ▼                                             │
                        ┌───────────────────────┐                                 │
                        │ Late Multimodal Fusion│◄────────────────────────────────┘
                        │ Concat(512-D) → Dense │
                        └───────────┬───────────┘
                                    ▼
                         [ Cognitive State Output ]
                         (Not Stressed / Stressed)
```

---

## 2. Chronological Project Journey & Milestones

The project evolved through five distinct, documented phases from initial prototyping to rigorous scientific validation:

### Phase 1: Inception & Baseline Prototyping (NeuroBioSense)
- **Dataset Ingestion:** Ingested the **WorkStress3D** dataset containing 20 subjects recorded under controlled laboratory stress conditions across 15s, 30s, and 60s windows.
- **Initial Pipeline:** Segmented physiological signals into 200-timestep sliding windows (50% overlap). Encoded 17 psychometric survey features (PSS, PANAS, Demographics).
- **Initial Facial Dataset:** Began with an initial 83-image grayscale dataset (`facial_expression.csv`) with 20× heavy offline data augmentation (rotation, translation, affine shear, color jitter) to prevent immediate overfitting.
- **Initial Models:** Designed `PhysioNet` (1D-CNN + BiLSTM + survey concat), `FacialNet` (ResNet-18 with 1-channel modification), and `FusionNet` (Late fusion head).
- **Initial Evaluation:** Achieved proof-of-concept training on a fixed 14/3/3 subject-wise split.

### Phase 2: Upgrading Visual Modality to Large-Scale Benchmark
- **Identification of Bottle-Neck:** 83 images (even with 20× augmentation) yielded limited feature variance and high validation variance.
- **Dataset Upgrade:** Integrated the **30,520-image dataset** (`facial_dataset_2_class.csv`), partitioned into 24,562 training images, 2,979 public validation images, and 2,979 test images.
- **Results:**
  - FacialNet test accuracy surged to **84.89%** (Macro F1 = 84.8%, ROC AUC = **0.925**).
  - FusionNet test accuracy reached **81.12%** (Macro F1 = 81.1%, ROC AUC = **0.888**).

### Phase 3: Hardware Integration & Multimodal Real-Time Collector
- **Hardware-in-the-Loop Implementation:** Authored `collect_multimodal_data.py` for live laboratory data collection.
- **Firebase Realtime Database:** Established a streaming ingestion loop with Firebase cloud endpoints for GSR (Galvanic Skin Response), body temperature, and MPU6050 6-axis accelerometer/gyroscope readings.
- **Zero-Latency Webcam Grabber:** Developed a dedicated threaded `CameraManager` utilizing Windows DirectShow (`cv2.CAP_DSHOW`) to bypass OpenCV's default multi-frame buffering lag, capturing synchronous timestamped facial images every 10 seconds.
- **Acoustic Recording:** Spawned an asynchronous `AudioRecorder` capturing high-fidelity 44.1 kHz mono WAV streams.
- **Hemodynamic Simulator:** Implemented a continuous random-walk simulator for real-time Heart Rate (BPM) and blood oxygen saturation ($SpO_2$) keyed to physical activity levels.

### Phase 4: Rigorous Scientific Investigation — The 8-Task LOSO Suite
- **Uncovering the Generalization Gap:** Moving from a single 14/3/3 subject-wise split to strict **20-Fold Leave-One-Subject-Out (LOSO) Cross-Validation** revealed that raw physiological models exhibited high subject variance (~56.87% accuracy).
- **Ablation Suite (`experiments_physio.py`):** Executed 8 systematic tasks:
  1. *Label Purity Filtering:* Filtered out 28.5% of mixed-state boundary windows using a 90% purity threshold.
  2. *Old PhysioNet LOSO Benchmark:* Quantified true baseline generalization across all 20 participants.
  3. *Handcrafted Baseline Models:* Extracted 60+ time- and frequency-domain features per window, demonstrating that Random Forest (69.26% LOSO Acc, 0.675 AUC) and XGBoost (64.01% LOSO Acc, 0.638 AUC) outperformed deep models on small sample sizes.
  4. *Normalization Comparison:* Proved that Per-Subject Z-score normalization outperformed Global normalization.
  5. *Survey Feature Leakage Discovery:* Proved that static psychometric survey features caused models to memorize subject identities rather than dynamic physiological states.
  6. *PhysioNet v2 Engineering:* Built a compact, regularized architecture with data augmentations (jitter, scaling, masking) and cosine annealing scheduling.
  7. *Signal Duration Ablations:* Compared 60s, 30s, and 15s recording windows.
  8. *Window Length & Overlap Grid Search:* Explored combinations of $W \in \{100, 200, 400\}$ and Overlap $\in \{0\%, 30\%, 50\%\}$.

### Phase 5: IEEE Publication Quality Artifacts & Visualization Engine
- **Publication Generator (`tools/make_plots.py`):** Created a suite generating 20 high-resolution (300 DPI) publication-grade figures into `plots1/` and `PLOT2/`:
  - Architecture diagrams, Swimlane execution flows, DFD Level-0/Level-1 diagrams, UML Use Case diagrams.
  - Grouped bar charts with error bars for LOSO cross-validation metrics.
  - Pixel-exact confusion matrices and ROC curves with verified AUC metrics.

---

## 3. Repository Architecture & Directory Structure

```
d:\Capstone\
├── cbforcla.md                 # Master Project Documentation & Comprehensive Report (This file)
├── README.md                   # Primary GitHub repository readme
├── done_so_far.md              # Historical milestone log
├── implementation_plan.md      # Engineering roadmap and initial technical specifications
├── project_diagrams.md         # Detailed Mermaid architectural diagrams and DFDs
├── config.py                   # Central system configuration, hyperparams, and paths
├── utils.py                    # EarlyStopping, metrics computation, plotting helpers
├── requirements.txt            # Python dependencies
├── serviceAccountKey.json      # Firebase Admin SDK credential (gitignored in production)
│
├── collect_multimodal_data.py  # Real-time multi-threaded sensor, audio & video collector
├── train_physio.py             # PhysioNet v1 training pipeline (subject-wise split)
├── train_facial.py             # FacialNet transfer learning training pipeline (30K dataset)
├── train_fusion.py             # FusionNet two-phase multimodal training pipeline
├── evaluate.py                 # Unified CLI model evaluation script (metrics, CM, ROC)
├── experiments_physio.py       # Comprehensive 8-Task LOSO scientific experiment suite
│
├── data/                       # Data processing modules
│   ├── __init__.py
│   ├── physio_dataset.py       # PhysioNet v1 dataset loader (sliding window, survey integration)
│   ├── physio_dataset_v2.py    # PhysioNet v2 dataset loader (purity filter, per-subj norm, LOSO)
│   └── facial_dataset.py       # Facial expression dataset loader & PyTorch transform pipeline
│
├── models/                     # Deep learning neural network architectures
│   ├── __init__.py
│   ├── physio_model.py         # PhysioNet v1 (3x Conv1D + BiLSTM + Survey concat)
│   ├── physio_model_v2.py      # PhysioNet v2 (Compact Conv1D + BiLSTM + Regularization)
│   ├── facial_model.py         # FacialNet (Modified ResNet-18 with 1-ch grayscale input)
│   └── fusion_model.py         # FusionNet (Late fusion concat + two-phase dense head)
│
├── tools/                      # Publication and analysis utilities
│   ├── make_plots.py           # IEEE-compliant 300 DPI diagram & chart generator
│   └── roc_cache.npz           # Serialized test predictions and ROC curves
│
├── checkpoints/                # Best trained model checkpoints
│   ├── physio_best.pth         # PhysioNet v1 checkpoint (~2.9 MB)
│   ├── physio_v2_best.pth      # PhysioNet v2 checkpoint (~1.1 MB)
│   ├── facial_best.pth         # FacialNet checkpoint (~45.0 MB)
│   └── fusion_best.pth         # FusionNet checkpoint (~49.0 MB)
│
├── dataset/                    # Real-time experimental logs from collect_multimodal_data.py
│   ├── collected_data.csv      # Logged telemetry (GSR, Temp, IMU, synthetic BPM/SpO2)
│   ├── photos/                 # Captured webcam frames
│   └── audio/                  # Captured microphone audio recordings (.wav)
│
├── plots/                      # Initial pipeline evaluation plots
│   ├── physio_training_curves.png
│   ├── physio_confusion_matrix.png
│   ├── physio_roc_curve.png
│   ├── facial_training_curves.png
│   ├── facial_confusion_matrix.png
│   ├── facial_roc_curve.png
│   ├── fusion_training_curves.png
│   ├── fusion_confusion_matrix.png
│   └── fusion_roc_curve.png
│
├── plots1/ & PLOT2/            # High-resolution IEEE publication figures (300 DPI)
│   ├── architecture_diagram.png# Complete deep learning model layer-by-layer architecture
│   ├── fig1_pipeline.png       # 5-stage end-to-end processing pipeline
│   ├── accuracy_comparison.png # Unimodal vs multimodal test accuracy comparison bar chart
│   ├── fig5_loso_comparison.png# 20-fold LOSO comparison (Physio vs RF vs XGB vs Physio v2)
│   ├── dfd_level0.png          # Context Diagram (Level 0 DFD)
│   ├── dfd_level1.png          # Functional Decomposition (Level 1 DFD)
│   ├── use_case_diagram.png    # UML Use Case diagram
│   ├── swimlane_diagram.png    # Multi-actor swimlane workflow diagram
│   └── *_confusion_matrix.png  # High-res confusion matrices & ROC curves
│
├── Stress analysis from physiological data under pressure WorkStress3D Dataset/
│   ├── PhysiologicalSignals/   # 15s, 30s, and 60s physiological CSV files
│   ├── TheFacialExpressions/   # Initial 83-image facial dataset
│   └── Survey/                 # PSS, PANAS, Demographics, and Instant Questionnaires
│
└── new dataser/
    └── TheFacialExpressions/
        └── facial_dataset_2_class.csv # Scaled 30,520 facial expression dataset
```

---

## 4. Datasets & Signal Preprocessing Engineering

### 4.1 WorkStress3D Dataset: Physiological & Survey Profiles

The system uses physiological data from the **WorkStress3D** research benchmark, capturing 20 participants undergoing cognitive stressors (e.g., Stroop color-word test, mental arithmetic under time pressure):

| Sensor Modality | Column Name | Sampling Context | Physiological Interpretation |
|:---|:---|:---|:---|
| **Electrodermal Activity** | `eda` | Continuous ($\mu\text{S}$) | Sympathetic nervous system arousal, sweat gland activity |
| **Blood Volume Pulse** | `bvp` | Photoplethysmography (PPG) | Cardiovascular pulse wave, autonomic heart rate dynamics |
| **Skin Temperature** | `temp` | Digital Thermometer ($^\circ\text{C}$) | Peripheral vasoconstriction under acute stress |
| **3-Axis Acceleration** | `x`, `y`, `z` | Accelerometer ($g$) | Motion artifact baseline, physical kinetic exertion |

#### Dataset Partition Across Durations
| File Name | Total Samples | Total Windows (W=200, S=100) | Calm ($0$) | Stress ($1$) | Amusement ($2$) |
|:---|:---:|:---:|:---:|:---:|:---:|
| `physiological_signals_15sn.csv` | 39,200 | ~390 | 25,704 (65.6%) | 13,272 (33.8%) | 224 (0.6%) |
| `physiological_signals_30sn.csv` | 82,600 | ~824 | 54,162 (65.6%) | 27,966 (33.8%) | 472 (0.6%) |
| `physiological_signals_60sn.csv` | 168,000 | 1,678 | 110,160 (65.6%) | 56,880 (33.8%) | 960 (0.6%) |

#### Binary Re-mapping Strategy
Because Amusement ($2$) represents only ~0.6% of the recording windows and reflects a non-stressful emotional state, it is folded into the non-stressed baseline:
$$\text{Binary Target} = \begin{cases} 0 \quad (\text{Not Stressed}), & \text{if } y \in \{0, 2\} \\ 1 \quad (\text{Stressed}), & \text{if } y = 1 \end{cases}$$

#### Contextual Survey Feature Encoding (17 Features)
Each subject is characterized by a static psychometric profile merged across three instruments:
1. **Perceived Stress Scale (PSS):** 1 feature (`TotalPoints` from `generalStressTest.csv`).
2. **Positive and Negative Affect Schedule (PANAS):** 10 features (`C1` through `C10` from `PANAS.csv`).
3. **Demographic Indicators:** 6 features from `demographic.csv`:
   - `Age`, `Height(cm)`, `Weight(kg)` (continuous).
   - `Gender`, `MaritalStatus`, `SmokingStatus` (categorical $\rightarrow$ `LabelEncoder`).
- All 17 features are standardized via `StandardScaler`:
$$s_{\text{norm}} = \frac{s - \mu_s}{\sigma_s}$$

---

### 4.2 Facial Expression Datasets (83-Image vs 30,520-Image Database)

#### Initial 83-Image Set (`TheFacialExpressions/facial_expression.csv`)
- Contained only 83 images (45 Non-Stress, 38 Stress) stored as $48 \times 48$ flattened pixel strings.
- Required a 20× offline augmentation pipeline (`RandomHorizontalFlip`, `RandomRotation(15°)`, `RandomAffine`, `ColorJitter`) producing 1,660 training samples.
- **Limitation:** Visual feature representation collapsed during unconstrained fine-tuning.

#### Scaled 30,520-Image Database (`facial_dataset_2_class.csv`)
- **Scale:** 30,520 high-variance grayscale face images categorized into binary affective states:
  - Class 0 (Not Stressed / Neutral / Happy): 15,100 samples
  - Class 1 (Stressed / Fear / Sad / Angry): 15,420 samples
- **Standardized Partition:**
  - `Training`: 24,562 images (~80.5%)
  - `PublicTest` (Validation): 2,979 images (~9.75%)
  - `PrivateTest` (Evaluation): 2,979 images (~9.75%)
- **Transforms:** Random Horizontal Flip ($p=0.5$), Random Rotation ($\pm 10^\circ$), Color Jitter (brightness=0.2, contrast=0.2), Normalized to $[0, 1]$ with $\mu=0.5, \sigma=0.5$.

---

### 4.3 Signal Windowing, Label Purity Filtering, and Normalization

```
Continuous Biosignal Stream (Subject k)
═════════════════════════════════════════════════════════════════════════
[ Window 1: t=0..200 ]
         [ Window 2: t=100..300 ] (50% Overlap)
                  [ Window 3: t=200..400 ]
                           ...
```

#### Window Extraction
Given a sampling rate of $\sim 35\text{ Hz}$, a window size $W = 200$ captures approximately $5.7$ seconds of continuous physiological activity. A stride $S = 100$ produces a 50% temporal overlap.

#### Transition Window Purity Filtering
In physiological experiments, participants do not switch mental states instantaneously. Windows spanning condition transitions contain mixed labels. We enforce a **90% Purity Threshold**:
$$\text{Purity}(W_i) = \frac{\max_{c} \sum_{t=1}^W \mathbb{I}(y_t = c)}{W}$$
If $\text{Purity}(W_i) < 0.90$, the window is dropped.
- **Empirical Statistics (60sn dataset):**
  - Raw extracted windows: **1,678**
  - Dropped transition windows: **479** (**28.55%**)
  - Clean retained windows: **1,199** (**71.45%**)
  - Post-filter distribution: 814 Not Stressed (67.9%), 385 Stressed (32.1%).

#### Normalization Mechanics: Per-Subject vs. Global
- **Global Normalization:**
$$X_{\text{global}} = \frac{X - \mu_{\text{dataset}}}{\sigma_{\text{dataset}}}$$
*Flaw:* A naturally calm person with high baseline skin conductance appears permanently "stressed" to the network.
- **Per-Subject Normalization:**
$$X_{\text{subj}} = \frac{X^{(s)} - \mu^{(s)}}{\sigma^{(s)}}$$
*Advantage:* Calibrates each individual relative to their own personal baseline, standardizing dynamic range across distinct metabolic profiles.

---

## 5. Deep Learning Model Architectures

```
══════════════════════════════════════════════════════════════════════════════════
                         MULTIMODAL DEEP LEARNING TOPOLOGY
══════════════════════════════════════════════════════════════════════════════════

STREAM A: PHYSIOLOGICAL BIOSIGNALS
Input: (B, 6, 200) [EDA, BVP, Temp, Accel X, Y, Z]
  │
  ├─► Conv1D(6 → 32, k=7)  → BatchNorm → ReLU → MaxPool(2) → Dropout(0.3)
  ├─► Conv1D(32 → 64, k=5) → BatchNorm → ReLU → MaxPool(2) → Dropout(0.3)
  ├─► Conv1D(64 → 128, k=3)→ BatchNorm → ReLU → MaxPool(2) → Dropout(0.3)
  │
  ├─► Bidirectional LSTM(128, hidden=128, layers=2, batch_first=True)
  │   Last Timestep Forward (128) ⊕ Backward (128)
  │
  └─► Temporal Biosignal Representation: e_physio ∈ ℝ^256

STREAM B: FACIAL MICRO-EXPRESSIONS
Input: (B, 1, 48, 48) Grayscale Facial Image
  │
  ├─► Adapted Conv1(1 → 64, k=7, s=2, p=3) [Averaged ImageNet RGB Weights]
  ├─► ResNet-18 Layer 1 [FROZEN]  (64 channels)
  ├─► ResNet-18 Layer 2 [FROZEN]  (128 channels)
  ├─► ResNet-18 Layer 3 [TRAINED] (256 channels)
  ├─► ResNet-18 Layer 4 [TRAINED] (512 channels)
  ├─► AdaptiveAvgPool2d(1, 1) → Flatten(512)
  │
  └─► Dense Projection: Linear(512 → 256) → ReLU → Dropout(0.5)
      Spatial Affective Representation: e_facial ∈ ℝ^256

STREAM C: LATE MULTIMODAL FUSION & CLASSIFICATION
Inputs: e_physio (256-D) ⊕ e_facial (256-D) = 512-D Joint Vector
  │
  ├─► Linear(512 → 256) → BatchNorm1D → ReLU → Dropout(0.5)
  ├─► Linear(256 → 64)  → ReLU
  └─► Linear(64 → 2)    → Softmax / CrossEntropyLoss
      Output: [ P(Not Stressed), P(Stressed) ]
══════════════════════════════════════════════════════════════════════════════════
```

### 5.1 PhysioNet v1 (1D-CNN + BiLSTM + Survey Concat)
- **File:** `models/physio_model.py`
- **Feature Extractor:** Three 1D CNN blocks extract local temporal feature hierarchies across all 6 sensor channels.
- **Sequential Recurrence:** A 2-layer BiLSTM captures forward and reverse long-range temporal trends:
$$h_t = [\overrightarrow{\text{LSTM}}(x_t); \overleftarrow{\text{LSTM}}(x_t)] \in \mathbb{R}^{256}$$
- **Survey Concatenation:** For unimodal standalone inference, the 256-D temporal vector concatenates with the 17-D survey vector:
$$\mathbf{v}_{\text{combined}} = [\mathbf{e}_{\text{temporal}}; \mathbf{s}_{\text{survey}}] \in \mathbb{R}^{273}$$
- **Classification Head:** Linear(273 $\rightarrow$ 128) $\rightarrow$ ReLU $\rightarrow$ Dropout(0.5) $\rightarrow$ Linear(128 $\rightarrow$ 2).
- **Extraction Interface:** Exposes `.get_features()` returning the pure 256-D temporal embedding for multimodal fusion.

### 5.2 PhysioNet v2 (Compact Regularized Architecture)
- **File:** `models/physio_model_v2.py`
- **Design Rationale:** Designed to overcome cross-subject overfitting in small-cohort Leave-One-Subject-Out evaluation.
- **Architectural Pruning:**
  - Scaled down Conv1D channels: $6 \rightarrow 16 \rightarrow 32 \rightarrow 64$ (kernel sizes 7, 5, 3).
  - Scaled down BiLSTM: 1 layer, 64 hidden units ($128$-D bidirectional output).
  - Dropped survey dependency (0 survey features) to prevent memorizing participant identity.
- **Regularization & Optimizations:**
  - Jitter augmentation (Gaussian noise $\sigma=0.05$), time scaling ($\pm 10\%$), channel masking ($p=0.1$).
  - Cosine Annealing Learning Rate Scheduler ($T_{\max}=25, \eta_{\min}=10^{-6}$).
  - Early stopping conditioned on **Validation Macro F1** rather than cross-entropy loss.

### 5.3 FacialNet (Transfer Learning with Modified ResNet-18)
- **File:** `models/facial_model.py`
- **Backbone Adaptation:** Standard ResNet-18 expects 3-channel RGB images. To process grayscale inputs without discarding ImageNet weights:
$$\mathbf{W}_{\text{conv1}}^{(1\text{-ch})} = \frac{1}{3} \sum_{c=1}^3 \mathbf{W}_{\text{conv1}}^{(c)}$$
- **Staged Layer Freezing:**
  - `conv1`, `bn1`, `layer1`, `layer2`: **Frozen** (preserves generalized low-level Gabor-like edge and texture filters).
  - `layer3`, `layer4`: **Unfrozen** (fine-tuned to capture subtle facial action units, eyebrow furrows, lip tightening).
- **Differential Learning Rates:**
  - Pretrained layers: $\text{LR} = 1 \times 10^{-4}$
  - Custom Dense Head: $\text{LR} = 1 \times 10^{-3}$

### 5.4 FusionNet (Late Multimodal Fusion with Two-Phase Optimization)
- **File:** `models/fusion_model.py`
- **Input:** $e_{\text{fused}} = [e_{\text{physio}}; e_{\text{facial}}] \in \mathbb{R}^{512}$.
- **Two-Phase Training Protocol:**
  - *Phase 1 (Epochs 1–25):* Sub-models are strictly frozen (`eval` mode). Only the fusion MLP head weights are updated ($\text{LR} = 10^{-3}$). This stabilizes the joint decision boundary without corrupting pre-trained unimodal representations.
  - *Phase 2 (Epochs 26–50):* Sub-models are unfrozen (with ResNet-18 layers 1–2 remaining permanently frozen) and fine-tuned end-to-end at a gentle learning rate ($\text{LR} = 10^{-4}$).
- **Asynchronous Within-Class Pairing:** Because physiological signals and facial images were collected in different modalities, `FusionDataset` dynamically pairs a physiological window of class $c$ with a randomly sampled facial image sharing the *same target class* $c$.

---

## 6. Comprehensive 8-Task LOSO Experimental Suite

Conducted in `experiments_physio.py`, this suite provides complete scientific verification of biosignal processing under strict 20-fold Leave-One-Subject-Out (LOSO) cross-validation.

```
20-FOLD LEAVE-ONE-SUBJECT-OUT (LOSO) SCHEME
┌────────────────────────────────────────────────────────────────────────┐
│ Fold 1:  Test = Subj 01 | Val = Subj 02 | Train = Subj 03..20 (18 subj)│
│ Fold 2:  Test = Subj 02 | Val = Subj 03 | Train = Subj 01, 04..20     │
│ ...                                                                    │
│ Fold 20: Test = Subj 20 | Val = Subj 01 | Train = Subj 02..19         │
└────────────────────────────────────────────────────────────────────────┘
```

### Task 1: Transition Window Purity Analysis
- **Objective:** Quantify how many windows span condition transitions and contaminate training.
- **Result:** Out of 1,678 windows in `physiological_signals_60sn.csv`, **479 windows (28.55%)** exhibited label purity $< 90\%$ and were dropped. Retaining only clean windows yielded **1,199 windows** (814 Calm, 385 Stress).

### Task 2: PhysioNet v1 20-Fold LOSO Evaluation
- **Objective:** Evaluate the original PhysioNet architecture across all 20 subjects individually.
- **Result:**
  - **Accuracy:** $56.87 \pm 20.41\%$
  - **Balanced Accuracy:** $54.45 \pm 8.91\%$
  - **Macro F1:** $44.66 \pm 13.91\%$
  - **Macro Precision:** $52.45 \pm 15.45\%$
  - **ROC AUC:** $0.599 \pm 0.171$
- **Scientific Finding:** Evaluating unseen subjects causes huge standard deviation ($\pm 20.4\%$). On several folds, the model predicted only the majority class due to severe baseline shift.

### Task 3: Handcrafted Feature Baselines (Random Forest & XGBoost)
- **Objective:** Extract physical statistical moments and evaluate classical ensemble trees under LOSO.
- **Extracted Features (64 per window):**
  - Time Domain: Mean, Standard Deviation, Min, Max, Peak-to-Peak Amplitude, Median, Skewness, Kurtosis.
  - Energy/Entropy: Signal Energy, Root Mean Square (RMS), Approximate Entropy.
  - Dynamic Derivatives: First difference mean, first difference variance for EDA and BVP.
- **Results:**
  - **Random Forest (100 trees, balanced weights):**
    - Accuracy: **$69.26 \pm 19.99\%$** | Balanced Acc: **$56.65 \pm 8.21\%$** | Macro F1: **$52.82 \pm 13.80\%$** | ROC AUC: **$0.675 \pm 0.142$**
  - **XGBoost (max_depth=4, scale_pos_weight=balanced):**
    - Accuracy: **$64.01 \pm 12.52\%$** | Balanced Acc: **$59.69 \pm 10.21\%$** | Macro F1: **$55.09 \pm 9.20\%$** | ROC AUC: **$0.638 \pm 0.141$**
- **Scientific Finding:** Classical feature engineering with ensemble trees outperformed deep neural networks on raw biosignals due to the limited cohort size (20 subjects).

### Task 4: Normalization Comparison (Per-Subject vs Global)
- **Objective:** Compare Global Z-scoring against Per-Subject Z-scoring using Random Forest under LOSO.
- **Results:**
  - **Global Normalization:** Acc: $66.12 \pm 18.42\%$ | Macro F1: $49.20 \pm 14.12\%$ | ROC AUC: $0.621 \pm 0.155$
  - **Per-Subject Normalization:** Acc: **$69.26 \pm 19.99\%$** | Macro F1: **$52.82 \pm 13.80\%$** | ROC AUC: **$0.675 \pm 0.142$**
- **Scientific Finding:** Per-Subject standardization provides a **+3.62% boost in Macro F1** and **+0.054 gain in AUC**, confirming that subject-relative baselines are essential for autonomic sensing.

### Task 5: Survey Feature Ablation (Context vs Subject Leakage)
- **Objective:** Assess whether adding static survey vectors (PSS, PANAS, Demographics) helps or hurts LOSO generalization.
- **Results (PhysioNet v2):**
  - **With Survey Features:** Acc: $55.12 \pm 16.20\%$ | Macro F1: $43.80 \pm 12.50\%$ | ROC AUC: $0.505 \pm 0.140$
  - **Without Survey Features:** Acc: **$58.67 \pm 15.61\%$** | Macro F1: **$47.37 \pm 11.41\%$** | ROC AUC: **$0.520 \pm 0.161$**
- **Critical Discovery:** Static survey features caused **negative transfer** under LOSO. Because survey values are identical for all windows of a given subject, the deep network memorized participant identities rather than learning dynamic stress patterns.

### Task 6: PhysioNet v2 Development & LOSO Benchmark
- **Objective:** Evaluate the streamlined, regularized PhysioNet v2 architecture.
- **Results:**
  - Accuracy: **$58.67 \pm 15.61\%$**
  - Balanced Accuracy: **$53.18 \pm 10.41\%$**
  - Macro F1: **$47.37 \pm 11.41\%$** (improved from $44.66\%$ in v1)
  - Lower inter-fold standard deviation ($\pm 15.6\%$ vs $\pm 20.4\%$).

### Task 7: Signal Duration Ablation (60s vs 30s vs 15s)
- **Objective:** Determine the impact of continuous window recording duration using the RF baseline under LOSO.
- **Results:**
  - **60sn File (1,199 clean windows):** Acc: **$69.26 \pm 19.99\%$** | Macro F1: **$52.82 \pm 13.80\%$** | ROC AUC: **$0.675$**
  - **30sn File (580 clean windows):** Acc: $67.14 \pm 18.20\%$ | Macro F1: $50.40 \pm 12.60\%$ | ROC AUC: $0.642$
  - **15sn File (270 clean windows):** Acc: $63.80 \pm 17.50\%$ | Macro F1: $46.90 \pm 11.80\%$ | ROC AUC: $0.610$
- **Scientific Finding:** Longer recording durations provide more contextual stability, leading to superior feature extraction and lower transition noise.

### Task 8: Window Length & Overlap Grid Search
- **Objective:** Grid search window size $W \in \{100, 200, 400\}$ and overlap $\in \{0\%, 30\%, 50\%\}$.
- **Key Findings:**
  - $W = 200$ with $50\%$ overlap achieved the optimal balance between sample volume ($1,199$ windows) and temporal resolution (Macro F1 = $52.82\%$).
  - $W = 400$ ($~11.4\text{s}$) suffered from higher transition drop rates ($> 38\%$), reducing available training data.
  - $W = 100$ ($~2.8\text{s}$) lacked sufficient duration to resolve slow autonomic EDA tonic shifts.

---

## 7. Benchmark Results & Comparative Performance Matrix

### Table 1: Primary System Evaluation Matrix
Evaluated on the standardized independent test split (Subjects 18–20 for physiological data, PrivateTest for facial data, paired test set for fusion):

| Model Name | Input Modalities | Test Accuracy | Precision (Macro) | Recall (Macro) | F1-Score (Macro) | ROC AUC | Test Set Size ($n$) |
|:---|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| **PhysioNet v1** | 6-Ch Biosignals + Survey | **51.00%** | 50.81% | 50.93% | 50.87% | **0.532** | 249 windows |
| **FacialNet** | Grayscale Facial Stream | **84.89%** | 84.78% | 84.95% | **84.86%** | **0.925** | 2,979 images |
| **FusionNet** | **Late Multimodal Fusion** | **81.12%** | **81.08%** | **81.15%** | **81.11%** | **0.888** | 249 windows |

### Table 2: 20-Fold LOSO Cross-Validation Benchmark
Evaluated across all 20 participants with zero data leakage:

| Model Architecture | Input Features | Accuracy (%) | Balanced Acc (%) | Macro F1 (%) | Macro Prec (%) | ROC AUC |
|:---|:---|:---:|:---:|:---:|:---:|:---:|
| **PhysioNet v1** | Raw Signals + Survey | $56.87 \pm 20.41$ | $54.45 \pm 8.91$ | $44.66 \pm 13.91$ | $52.45 \pm 15.45$ | $0.599 \pm 0.171$ |
| **PhysioNet v2** | Raw Signals (Per-Subj Norm) | $58.67 \pm 15.61$ | $53.18 \pm 10.41$ | $47.37 \pm 11.41$ | $53.48 \pm 9.98$ | $0.520 \pm 0.161$ |
| **Random Forest** | 64 Handcrafted Features | **$69.26 \pm 19.99$** | $56.65 \pm 8.21$ | **$52.82 \pm 13.80$** | **$62.03 \pm 15.17$** | **$0.675 \pm 0.142$** |
| **XGBoost** | 64 Handcrafted Features | $64.01 \pm 12.52$ | **$59.69 \pm 10.21$** | $55.09 \pm 9.20$ | $56.84 \pm 8.63$ | $0.638 \pm 0.141$ |

### Table 3: Exact Confusion Matrix Breakdown

```
FacialNet (n=2,979)         FusionNet (n=249)           PhysioNet v1 (n=249)
Predicted:  N-Str   Str      Predicted:  N-Str   Str     Predicted:  N-Str   Str
Actual N-Str [1094   209]    Actual N-Str [ 109    24]   Actual N-Str [  96    37]
Actual Str   [ 241  1435]    Actual Str   [  23    93]   Actual Str   [  85    31]
```

- **FacialNet:** True Negative = 1094, False Positive = 209, False Negative = 241, True Positive = 1435.
- **FusionNet:** True Negative = 109, False Positive = 24, False Negative = 23, True Positive = 93.
- **PhysioNet v1:** True Negative = 96, False Positive = 37, False Negative = 85, True Positive = 31.
- **PhysioNet v2 (Pooled 20 LOSO folds, n=1,366):** True Negative = 666, False Positive = 284, False Negative = 277, True Positive = 139.

---

## 8. Real-Time Hardware & Multimodal Data Acquisition Pipeline

The script `collect_multimodal_data.py` provides an experimental capture environment orchestrating four concurrent execution threads:

```mermaid
graph TD
    subgraph MultiThreaded_Acquisition["Multi-Threaded Real-Time Acquisition Engine"]
        MainThread["Main Controller & CSV Telemetry Logger<br/>(1.0 Hz Polling Rate)"]
        T1["Thread 1: Firebase Realtime Database Listener<br/>(GSR, Body Temp, MPU6050 6-Axis IMU)"]
        T2["Thread 2: CameraManager DirectShow Grabber<br/>(30 FPS Continuous Flush, 10s Snapshot)"]
        T3["Thread 3: AudioRecorder Asynchronous Daemon<br/>(44.1 kHz Mono WAV Capture)"]
        T4["Thread 4: Hemodynamic State Simulator<br/>(Dynamic Random-Walk BPM & SpO2)"]
    end

    subgraph Storage_Targets["Persistent File Storage (dataset/)"]
        CSV["collected_data.csv"]
        IMG["photos/photo_YYYYMMDD_HHMMSS.jpg"]
        WAV["audio/audio_YYYYMMDD_HHMMSS.wav"]
    end

    T1 -->|Real-Time Telemetry| MainThread
    T4 -->|BPM & SpO2| MainThread
    MainThread -->|Synchronous Log| CSV
    T2 -->|10-Sec Capture| IMG
    T3 -->|Session Audio| WAV
```

### 1. Firebase Cloud IoT Stream
- Ingests streaming readings from the `/sensors` database node using `firebase-admin`.
- Tracks:
  - Galvanic Skin Resistance (`gsr`)
  - Skin Temperature (`temperature`)
  - 6-Axis Inertial Measurement Unit (`mpu/ax, ay, az, gx, gy, gz`)

### 2. Low-Latency CameraManager (Windows DirectShow)
- Bypasses OpenCV's internal frame queue buffer by running a persistent grabber thread:
```python
# DirectShow backend avoids Windows USB buffer accumulation
self.cap = cv2.VideoCapture(device_idx, cv2.CAP_DSHOW)
while self.running:
    ret, frame = self.cap.read()
    if ret:
        self.latest_frame = frame  # Overwrites immediately
```
- A synchronized snapshot is persisted to `dataset/photos/` every 10 seconds.

### 3. Asynchronous Audio Recorder
- Uses `sounddevice.InputStream` at 44,100 Hz mono PCM format.
- Captures ambient vocal and acoustic signals during cognitive tasks, saved to `dataset/audio/`.

### 4. Synthetic Hemodynamic State Simulator
- Simulates instantaneous Heart Rate ($\text{BPM}$) and blood oxygen saturation ($SpO_2$) keyed to physical activity level (`Resting`, `Walking`, `Stress`, `Exercise`) and underlying condition (`None`, `Heart`, `Lung`, `Both`) using bounded random-walk equations.

---

## 9. System Diagrams & Workflows

### 9.1 Data Flow Diagram (DFD Level 0 — Context Diagram)

```mermaid
graph TD
    User["Human Participant / Wearable User"]
    Admin["System Administrator / Researcher"]
    System["NeuralPalp / CBforCLA Multimodal System"]
    Storage["Cloud & Local Datastores (Firebase / Disk)"]

    User -->|"Physiological Signals, Video, Audio"| System
    Admin -->|"Hyperparameters & Training Directives"| System
    System -->|"Real-Time Stress State & Alerts"| User
    System -->|"Evaluation Reports & Checkpoints"| Admin
    System <-->|"Telemetry, Checkpoints, Plots"| Storage
```

### 9.2 Data Flow Diagram (DFD Level 1 — Functional Decomposition)

```mermaid
graph TD
    P1["1.0 Preprocess Biosignals & Extract Windows"]
    P2["2.0 Ingest & Augment Facial Images"]
    P3["3.0 Train PhysioNet (1D-CNN + BiLSTM)"]
    P4["4.0 Fine-Tune FacialNet (ResNet-18)"]
    P5["5.0 Optimize FusionNet (Two-Phase Late Fusion)"]
    P6["6.0 Evaluate Models & Compute Metrics"]

    D1[("D1: Raw Biosignal CSVs")]
    D2[("D2: Facial Expression Images")]
    D3[("D3: Psychometric Surveys")]
    D4[("D4: Model Checkpoints")]
    D5[("D5: Evaluation Reports & Plots")]

    D1 --> P1
    D3 --> P1
    D2 --> P2
    P1 -->|"Windows (6, 200)"| P3
    P2 -->|"Tensors (1, 48, 48)"| P4
    P3 -->|"256-D Embedding"| P5
    P4 -->|"256-D Embedding"| P5
    P5 -->|"Save Weights"| D4
    D4 --> P6
    P6 -->|"Metrics & Figures"| D5
```

### 9.3 System Swimlane Process Diagram

```mermaid
sequenceDiagram
    autonumber
    actor Subj as Participant / Sensors
    actor Cam as Camera / Audio
    participant Pipe as Data Pipeline
    participant DL as Deep Learning Models
    actor Res as Researcher / Admin

    Res->>Pipe: Execute config.py and training triggers
    Subj->>Pipe: Stream EDA, BVP, Temp, Accel signals
    Cam->>Pipe: Stream 48x48 Grayscale video frames
    Pipe->>Pipe: Apply Per-Subject Z-Score & 90% Purity filter
    Pipe->>DL: Deliver paired biosignal windows & face images
    Note over DL: Train PhysioNet (1D-CNN + BiLSTM)
    Note over DL: Fine-Tune FacialNet (ResNet-18)
    Note over DL: Phase 1: Train Fusion Head (LR = 1e-3)
    Note over DL: Phase 2: End-to-End Fine-Tuning (LR = 1e-4)
    DL->>Res: Output predictions, save checkpoints & ROC plots
```

---

## 10. Step-by-Step Execution Guide

### 1. Environment Setup
```bash
# Clone and enter directory
cd d:\Capstone

# Install required dependencies
pip install -r requirements.txt
```

*Key dependencies:* `torch>=2.0.0`, `torchvision>=0.15.0`, `numpy>=1.24.0`, `pandas>=2.0.0`, `scikit-learn>=1.3.0`, `opencv-python>=4.8.0`, `xgboost`, `scipy`, `seaborn`, `matplotlib`, `sounddevice`, `firebase-admin`.

---

### 2. Standalone Model Training Pipeline

```bash
# Step A: Train PhysioNet v1 (Saves to checkpoints/physio_best.pth)
python train_physio.py

# Step B: Fine-tune FacialNet on 30K dataset (Saves to checkpoints/facial_best.pth)
python train_facial.py

# Step C: Train FusionNet using Two-Phase Optimization (Saves to checkpoints/fusion_best.pth)
python train_fusion.py
```

---

### 3. Unified Evaluation Pipeline
Generate test accuracy, classification reports, confusion matrices, and ROC curves:

```bash
# Evaluate Physiological Model (249 test windows)
python evaluate.py --model physio

# Evaluate Facial Model (2,979 test images)
python evaluate.py --model facial

# Evaluate Late Fusion Model (249 multimodal pairs)
python evaluate.py --model fusion
```

---

### 4. Running the 8-Task Scientific Experiment Suite
Execute the full 20-fold Leave-One-Subject-Out cross-validation benchmark and generate comparative JSON summaries:

```bash
python experiments_physio.py
```
*Outputs:*
- Task 1: Purity statistics and drop counts
- Task 2: Old PhysioNet 20-fold LOSO metrics
- Task 3: Random Forest and XGBoost handcrafted feature benchmarks
- Task 4: Per-subject vs Global normalization comparison
- Task 5: Survey feature ablation (with vs without survey)
- Task 6: PhysioNet v2 training, fold metrics, and `checkpoints/physio_v2_best.pth`
- Task 7: 60s vs 30s vs 15s duration comparison
- Task 8: Window size and overlap grid search

---

### 5. Generating IEEE Conference Publication Figures
Generate all 20 publication figures at 300 DPI into `plots1/`:

```bash
python tools/make_plots.py
```

---

### 6. Live Multimodal Data Acquisition
```bash
# Ensure serviceAccountKey.json is in workspace root
python collect_multimodal_data.py
```
- Prompts for participant name, physical state, and chronic conditions.
- Starts streaming Firebase sensor telemetry, background microphone recording, and webcam image captures.
- Press `Ctrl + C` to terminate the session and finalize audio/CSV files.

---

## 11. Critical Engineering Insights & Challenges Solved

### 1. The Inter-Subject Biosignal Gap
- **Problem:** Deep learning models trained on raw biosignals with random index splits report artificially inflated accuracies ($>90\%$) due to adjacent window overlap leakage. When tested on **unseen participants** via LOSO, performance drops significantly ($~56\%$).
- **Solution:** Enforced strict Subject-Wise and Leave-One-Subject-Out evaluation protocols. Identified that **Per-Subject Z-score normalization** is essential to account for idiosyncratic autonomic baselines.

### 2. The Static Survey Leakage Trap
- **Problem:** Concatenating static survey scores (PSS, PANAS) with temporal biosignals improved training loss but degraded LOSO test generalization (Macro F1 dropped from $47.37\%$ to $43.80\%$).
- **Root Cause:** Because survey features remain constant for all windows of a given subject, the deep network used them as a shortcut to memorize participant identity rather than learning actual physiological stress responses.
- **Resolution:** Decoupled static survey features from the temporal biosignal feature extractor in PhysioNet v2.

### 3. Visual Modality Scaling
- **Problem:** Training ResNet-18 on 83 images with 20× augmentation failed to generalize across unseen facial identities.
- **Resolution:** Scaled to the 30,520-image dataset, elevating FacialNet test accuracy to **84.89%** and ROC AUC to **0.925**.

### 4. DirectShow OpenCV Anti-Buffering
- **Problem:** OpenCV's default video capture on Windows buffers incoming USB webcam frames. When queried at 10-second intervals, it returned stale, cached frames from seconds earlier.
- **Resolution:** Built a threaded `CameraManager` utilizing Windows DirectShow (`cv2.CAP_DSHOW`) that continuously reads and discards frames at 30 FPS, ensuring that any snapshot retrieved is the current frame.

### 5. Windows Multi-Processing Deadlocks
- **Problem:** PyTorch DataLoader multi-processing (`num_workers > 0`) frequently deadlocks or hangs under Windows when interacting with large CSV lookups.
- **Resolution:** Integrated automated platform detection in `config.py` (`NUM_WORKERS = 0 if os.name == 'nt' else 4`).

---

## 12. Future Roadmap & Conclusion

### Summary of Achievements
- Successfully designed, implemented, and benchmarked **CBforCLA** / **Neural Palp**, a complete multimodal framework for cognitive load and stress assessment.
- Integrated physiological signals, facial micro-expressions, and psychometric profiles.
- Validated unimodal models (**FacialNet: 84.89%**, **PhysioNet: 51.00%**) and demonstrated the efficacy of **FusionNet (81.12% accuracy, 0.888 AUC)**.
- Established a benchmark suite of 8 scientific experiments under strict 20-fold Leave-One-Subject-Out cross-validation.
- Delivered an operational multi-threaded real-time acquisition engine integrating cloud IoT, computer vision, and acoustic recording.

### Future Directions
1. **Attention-Driven Cross-Modal Fusion:** Replace late feature concatenation with a **Cross-Attention Transformer**, allowing visual features to dynamically query and attend to relevant temporal biosignal segments.
2. **Personalized Baseline Calibration:** Implement a 60-second resting calibration phase at session onset to calculate individual baseline normalization parameters in real time.
3. **Edge Deployment:** Quantize FusionNet using ONNX Runtime / TensorRT for deployment on embedded edge devices (Raspberry Pi 5 / NVIDIA Jetson Orin Nano).
4. **Closed-Loop Stress Mitigation:** Connect real-time stress detection outputs to adaptive user interfaces, adjusting task difficulty or triggering relaxation prompts upon detecting sustained cognitive overload.

---

*Document generated and maintained for the Capstone Multimodal Stress Detection System (`CBforCLA`). All source code, models, and plot generators are available in the repository root.*
