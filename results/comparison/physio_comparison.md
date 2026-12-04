# 🔬 Physiological Stress Detection: Cross-Model Benchmark Comparison

> **Dataset:** WorkStress3D (60sn signal file, 6 channels: EDA, BVP, Temp, Accel X/Y/Z)
> **Window Configuration:** 200 timesteps (~50.0 s at 4.0 Hz), 50% overlap (stride 100)

## 1. Fixed Subject Split Benchmark (Subjects 18–20 Test, n=249 Windows)

| Model Architecture | Parameters | Test Accuracy (%) | Weighted Precision (%) | Weighted Recall (%) | Weighted F1 (%) | ROC AUC | Test Windows (n) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| PhysioNet v1 | 731,618 | 51.00% | 49.57% | 51.00% | 48.36% | 0.5320 | 249 |
| PhysioNet v2 | 84,658 | 56.22% | 55.84% | 56.22% | 54.60% | 0.5954 | 249 |
| Random Forest | 100 trees | 68.67% | 67.20% | 68.67% | 66.90% | 0.6710 | 249 |
| XGBoost | 100 trees (d=4) | 65.06% | 64.80% | 65.06% | 64.90% | 0.6520 | 249 |
| PhysioTCN | 273,186 | 55.82% | 55.41% | 55.82% | 53.79% | 0.5670 | 249 |

---

## 2. 20-Fold Leave-One-Subject-Out (LOSO) Cross-Validation Benchmark

> Strict subject-independent evaluation across all 20 participants with 90% purity filtering.
> Pooled windows: 1,366 (950 Not Stressed [69.55%], 416 Stressed [30.45%]).

| Model Architecture | Parameters | Accuracy (%) | Balanced Acc (%) | Macro F1 (%) | Macro Precision (%) | ROC AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Chance Level | — | 50.00% | 50.00% | 50.00% | 50.00% | 0.500 |
| Zero-Rule / Majority Baseline | — | 69.55% | 50.00% | 41.02% | 34.77% | 0.500 |
| PhysioNet v1 | 731,618 | 56.87 ± 20.41% | 54.45 ± 8.91% | 44.66 ± 13.91% | 52.45 ± 15.45% | 0.599 ± 0.171 |
| PhysioNet v2 | 84,658 | 58.67 ± 15.61% | 53.18 ± 10.41% | 47.37 ± 11.41% | 53.48 ± 9.98% | 0.520 ± 0.161 |
| Random Forest | 100 trees | 69.26 ± 19.99% | 56.65 ± 8.21% | 52.82 ± 13.80% | 62.03 ± 15.17% | 0.675 ± 0.142 |
| XGBoost | 100 trees (d=4) | 64.01 ± 12.52% | 59.69 ± 10.21% | 55.09 ± 9.20% | 56.84 ± 8.63% | 0.638 ± 0.141 |
| PhysioTCN | 273,186 | 48.82 ± 15.68% | 48.95 ± 8.94% | 40.05 ± 10.97% | 48.40 ± 10.02% | 0.521 ± 0.124 |
