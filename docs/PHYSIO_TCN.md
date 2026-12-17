# 🧠 PhysioTCN & Switchable Multimodal Stress Detection Pipeline

This document explains the implementation, verification, and benchmark evaluation of the **Temporal Convolutional Network (TCN)** branch for the physiological stream of **Neural Palp**. Full benchmark numbers: [`results/comparison/SUMMARY.md`](../results/comparison/SUMMARY.md).

---

## 🔍 1. Dataset & Sampling Rate Truth

An empirical inspection of `physiological_signals_60sn.csv`, `30sn.csv`, and `15sn.csv` resolved the sampling rate discrepancy:

| Signal File | Duration per Condition | Samples per Block | Inferred Sampling Rate | 200-Step Window Duration |
|:---|:---:|:---:|:---:|:---:|
| `physiological_signals_60sn.csv` | 60 s | 240 samples | **4.0 Hz** | **50.0 seconds** |
| `physiological_signals_30sn.csv` | 30 s | 118 samples | **3.93 Hz** | **50.8 seconds** |
| `physiological_signals_15sn.csv` | 15 s | 56 samples | **3.73 Hz** | **53.6 seconds** |

> ⚠️ **Key Finding:** While past documentation referenced $\sim 35\text{ Hz}$ ($5.7\text{ s}$ per 200-step window), empirical calculations prove the real rate is **$\sim 4.0\text{ Hz}$**. A 200-step sliding window spans **50.0 seconds** of continuous autonomic recording, fitting cleanly inside the 60-second condition blocks of `physiological_signals_60sn.csv`. This data analysis is recorded in `results/physio_tcn/dataset_check.json`.

---

## 🏗️ 2. PhysioTCN Architecture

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

## 🎛️ 3. How to Switch the Active Physio Model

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

## 🚀 4. Exact Commands to Reproduce Everything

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
