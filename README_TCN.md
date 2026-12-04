# 🧠 PhysioTCN & Switchable Multimodal Stress Detection Pipeline

This document explains the implementation, verification, and benchmark evaluation of the **Temporal Convolutional Network (TCN)** branch for the physiological stream in the **Capstone (Neural Palp / CBforCLA)** repository.

---

## 📌 1. Summary of Changes

### ✅ What Was Added (Brand New Files Only)
- **`models/physio_tcn.py`**: The `PhysioTCN` model class implementing causal dilated 1D residual blocks (dilations 1, 2, 4, 8), dual global pooling (mean ⊕ max), 256-d embedding projection, and the `.get_features(x)` extraction interface for downstream fusion.
- **`models/registry.py`**: Unified switchable model registry exposing `build_physio_model(name)` (`physionet_v1`, `physionet_v2`, `tcn`) and default checkpoint resolution.
- **`train_physio_tcn.py`**: Fixed subject-split training script (Subjects 1–14 Train, 15–17 Val, 18–20 Test) with strict assertions (249 test windows: 133 Not Stressed, 116 Stressed).
- **`experiments_physio_tcn.py`**: 20-fold Leave-One-Subject-Out (LOSO) cross-validation script with 90% purity filtering and strict sample verification (1,366 pooled windows).
- **`compare_physio_models.py`**: Comprehensive benchmark script comparing all five models (PhysioNet v1, PhysioNet v2, Random Forest, XGBoost, PhysioTCN) and generating side-by-side tables, charts, confusion matrices, and paired Wilcoxon signed-rank tests.
- **`results/physio_tcn/dataset_check.json`**: Empirical verification of the real dataset sampling rate (~4.0 Hz vs. documented 35 Hz).
- **`results/physio_tcn/`**: Output directory for TCN fixed split and LOSO evaluation metrics, confusion matrices, ROC curves, and training logs.
- **`results/comparison/`**: Side-by-side comparison tables (`physio_comparison.md`, `.csv`), IEEE publication-ready charts (`loso_comparison.png`, `per_fold_accuracy.png`, `confusion_matrices.png`), and `SUMMARY.md`.

### 🛡️ What Was Left Untouched & Preserved (Zero Degradation)
- **Original Checkpoints Preserved**: `checkpoints/physio_best.pth`, `checkpoints/physio_v2_best.pth`, `checkpoints/facial_best.pth`, and `checkpoints/fusion_best.pth` were **NOT modified, renamed, or overwritten**. Checksums are verified byte-identical.
- **Existing Models Preserved**: `models/physio_model.py` and `models/physio_model_v2.py` remain untouched.
- **Original Plot Directories Preserved**: `plots/`, `plots1/`, and `PLOT2/` were preserved intact.
- **Pre-TCN Backups Created**:
  - `checkpoints_backup_pre_tcn/` contains byte-identical copies of all original model weights.
  - `results_backup_pre_tcn/` created.
  - Git tag `pre-tcn` committed to the repository history.

### 🔄 Minimal Additive Edits to Existing Files
- **`config.py`**: Added `ACTIVE_PHYSIO_MODEL = "physionet_v1"` as the default, with dynamic runtime overrides via CLI flag `--physio_model`, environment variable `ACTIVE_PHYSIO_MODEL`, and helper `get_fusion_checkpoint()`.
- **`models/fusion_model.py`**: Updated `FusionNet.__init__` to accept an optional `physio_model` or `physio_model_name`, maintaining identical default behaviour when none is specified.
- **`train_fusion.py`**: Integrated `--physio_model` argument parsing so the active physio model is built via the registry, and checkpoints save to `fusion_best_<physio_model>.pth` (e.g. `checkpoints/fusion_best_tcn.pth`), guaranteeing `fusion_best.pth` is never overwritten.
- **`evaluate.py`**: Added `--physio_model` CLI argument support to allow evaluating unimodal physio models and multimodal fusion models using the chosen backbone.
- **`tools/make_plots.py`**: Added import integration with `models.registry`.

---

## 🔍 2. Dataset & Sampling Rate Truth

An empirical inspection of `physiological_signals_60sn.csv`, `30sn.csv`, and `15sn.csv` resolved the sampling rate discrepancy:

| Signal File | Duration per Condition | Samples per Block | Inferred Sampling Rate | 200-Step Window Duration |
|:---|:---:|:---:|:---:|:---:|
| `physiological_signals_60sn.csv` | 60 s | 240 samples | **4.0 Hz** | **50.0 seconds** |
| `physiological_signals_30sn.csv` | 30 s | 118 samples | **3.93 Hz** | **50.8 seconds** |
| `physiological_signals_15sn.csv` | 15 s | 56 samples | **3.73 Hz** | **53.6 seconds** |

> ⚠️ **Key Finding:** While past documentation referenced $\sim 35\text{ Hz}$ ($5.7\text{ s}$ per 200-step window), empirical calculations prove the real rate is **$\sim 4.0\text{ Hz}$**. A 200-step sliding window spans **50.0 seconds** of continuous autonomic recording, fitting cleanly inside the 60-second condition blocks of `physiological_signals_60sn.csv`. This data analysis is recorded in `results/physio_tcn/dataset_check.json`.

---

## 🏗️ 3. PhysioTCN Architecture

- **Input Dimension:** `(B, 6, 200)` (6 raw channels: EDA, BVP, Temp, Accel X, Y, Z).
- **Dilated Causal Backbone:** 4 residual blocks with channel depths `[32, 64, 128, 128]`, kernel size $k=3$, dilations $d \in [1, 2, 4, 8]$, and dropout $0.3$.
  - Each block: $2 \times [\text{Dilated Conv1d} \rightarrow \text{Chomp1d} \rightarrow \text{BatchNorm1d} \rightarrow \text{ReLU} \rightarrow \text{Dropout}(0.3)] + 1 \times 1\text{ Conv residual shortcut}$.
- **Receptive Field:**
  $$\text{RF} = 1 + \sum_{i=1}^4 2(k-1)d_i = 1 + 2(2)(1 + 2 + 4 + 8) = 61\text{ steps} \approx 15.25\text{ seconds at } 4.0\text{ Hz}$$
- **Dual Global Pooling:** Concat(Global Mean Pool, Global Max Pool) $\rightarrow 128 + 128 = 256\text{-d}$.
- **Latent Projection:** $\text{Linear}(256 \rightarrow 256) \rightarrow \text{ReLU} \rightarrow \text{Dropout}(0.5) \rightarrow 256\text{-d embedding}$.
- **Downstream Fusion Interface:** Exposes `.get_features(x)` returning the exact $256\text{-d}$ vector expected by `FusionNet`.
- **Parameter Count:** **273,186 parameters** (vs. 731,618 in PhysioNet v1 and 84,658 in PhysioNet v2).

---

## 🎛️ 4. How to Switch the Active Physio Model

The pipeline is switchable through three distinct methods, with **zero code edits required**:

### Option 1: Command-Line Flag (Per Execution)
```bash
# Evaluate unimodal physiological models
python evaluate.py --model physio --physio_model tcn
python evaluate.py --model physio --physio_model physionet_v2
python evaluate.py --model physio --physio_model physionet_v1

# Train multimodal FusionNet with chosen physio branch
python train_fusion.py --physio_model tcn
python train_fusion.py --physio_model physionet_v1

# Evaluate multimodal FusionNet with chosen physio branch
python evaluate.py --model fusion --physio_model tcn
python evaluate.py --model fusion --physio_model physionet_v1
```

### Option 2: Environment Variable (Session-Wide)
In PowerShell:
```powershell
$env:ACTIVE_PHYSIO_MODEL = "tcn"
python train_fusion.py
python evaluate.py --model fusion
```
In Command Prompt:
```cmd
set ACTIVE_PHYSIO_MODEL=tcn
python train_fusion.py
python evaluate.py --model fusion
```

### Option 3: Central Config Assignment
Edit `config.py` line 59:
```python
ACTIVE_PHYSIO_MODEL = "tcn"  # Options: 'physionet_v1', 'physionet_v2', 'tcn'
```
Whichever option is chosen, everything downstream (`FusionNet`, checkpoint loader, test evaluation, reports) automatically switches to that model.

---

## 🚀 5. Exact Commands to Reproduce Everything

```bash
# 1. Train PhysioTCN on the fixed subject split (Saves checkpoints/physio_tcn_best.pth)
python train_physio_tcn.py

# 2. Run 20-fold Leave-One-Subject-Out (LOSO) cross-validation for PhysioTCN
python experiments_physio_tcn.py

# 3. Generate side-by-side comparison tables, plots, and Wilcoxon test
python compare_physio_models.py

# 4. Train late fusion with PhysioTCN branch (saves checkpoints/fusion_best_tcn.pth)
python train_fusion.py --physio_model tcn

# 5. Evaluate the complete multimodal pipeline
python evaluate.py --model fusion --physio_model tcn
```
