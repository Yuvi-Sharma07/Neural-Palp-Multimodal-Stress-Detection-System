"""
20-Fold Leave-One-Subject-Out (LOSO) Cross-Validation for PhysioTCN.

Evaluation Protocol:
    - 20-fold LOSO: each fold uses 1 test subject, 1 validation subject, 18 train subjects
    - 60sn file, 200-step windows, stride 100 (50% overlap), per-subject z-score normalization
    - 90% purity filter -> pooled windows: 1,366 (950 Not Stressed, 416 Stressed)
    - Inverse-frequency class weights computed per training fold
    - CosineAnnealingLR (T_max=25, eta_min=1e-6), AdamW (lr 1e-4, wd 1e-4)
    - Early stopping on validation Macro F1 (patience 7)
    - Jitter/scale/shift augmentations applied strictly to training folds
    - Saves all fold metrics, confusion matrices, and ROC values to results/physio_tcn/loso_tcn.json
"""

import os
import sys
import time
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score,
    precision_score, recall_score, roc_auc_score,
    confusion_matrix
)

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import config
from utils import set_seed, plot_confusion_matrix, plot_roc_curve
from data.physio_dataset_v2 import (
    load_raw_physio, extract_windows_from_df,
    load_survey_dict, PhysioTorchDataset
)
from models.physio_tcn import PhysioTCN, get_model_summary


def parse_args():
    parser = argparse.ArgumentParser(description="20-Fold LOSO Evaluation for PhysioTCN")
    parser.add_argument("--epochs", type=int, default=25, help="Epochs per fold (default 25)")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate (default 1e-4)")
    parser.add_argument("--wd", type=float, default=1e-4, help="Weight decay (default 1e-4)")
    parser.add_argument("--batch_size", type=int, default=64, help="Batch size (default 64)")
    parser.add_argument("--patience", type=int, default=7, help="Early stopping patience (default 7)")
    parser.add_argument("--use_survey", action="store_true", default=False, help="Include survey features (default False)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default 42)")
    return parser.parse_args()


def compute_fold_metrics(y_true, y_pred, y_probs):
    acc = accuracy_score(y_true, y_pred)
    bacc = balanced_accuracy_score(y_true, y_pred)
    mf1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    mprec = precision_score(y_true, y_pred, average="macro", zero_division=0)
    mrec = recall_score(y_true, y_pred, average="macro", zero_division=0)

    try:
        if len(np.unique(y_true)) > 1:
            auc = roc_auc_score(y_true, y_probs[:, 1])
        else:
            auc = float("nan")
    except Exception:
        auc = float("nan")

    return {
        "accuracy": float(acc),
        "balanced_accuracy": float(bacc),
        "macro_f1": float(mf1),
        "macro_precision": float(mprec),
        "macro_recall": float(mrec),
        "roc_auc": float(auc)
    }


def aggregate_metrics(metrics_list):
    keys = ["accuracy", "balanced_accuracy", "macro_f1", "macro_precision", "macro_recall", "roc_auc"]
    summary = {}
    for k in keys:
        vals = [m[k] for m in metrics_list if not np.isnan(m[k])]
        summary[f"{k}_mean"] = float(np.mean(vals)) if len(vals) > 0 else 0.0
        summary[f"{k}_std"] = float(np.std(vals)) if len(vals) > 0 else 0.0
    return summary


def main():
    args = parse_args()
    set_seed(args.seed)
    device = config.DEVICE

    out_dir = Path("results/physio_tcn")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "loso_tcn.json"

    print("=" * 70)
    print("  PHYSIO TCN 20-FOLD LEAVE-ONE-SUBJECT-OUT (LOSO) CROSS-VALIDATION")
    print(f"  Device:           {device}")
    print(f"  Random Seed:      {args.seed}")
    print(f"  Survey Features:  {'Enabled (17)' if args.use_survey else 'Disabled (0)'}")
    print(f"  Output Artifact:  {out_json}")
    print("=" * 70)

    # 1. Load Data with 90% purity filter
    print("\n[1/4] Loading physiological signals and filtering for 90% label purity...")
    df_60 = load_raw_physio("physiological_signals_60sn.csv")
    windows, labels, subjects, stats = extract_windows_from_df(
        df_60, window_size=config.WINDOW_SIZE, stride=config.WINDOW_STRIDE,
        purity_thresh=0.9, norm_type="per_subject"
    )

    survey_dict = None
    num_survey = 0
    if args.use_survey:
        survey_dict, num_survey = load_survey_dict()

    n_total = len(windows)
    c0 = int((labels == 0).sum())
    c1 = int((labels == 1).sum())
    print(f"  Total windows extracted: {stats['total_windows']}")
    print(f"  Dropped transition windows (<90% purity): {stats['dropped_windows']} ({stats['drop_rate']:.2f}%)")
    print(f"  Retained pooled windows: {n_total} (Not Stressed: {c0}, Stressed: {c1})")

    # STRICT ASSERTIONS ON POOLED LOSO WINDOW COUNTS
    if n_total == 1366 and c0 == 950 and c1 == 416:
        print("  [OK] Retained windows match expected benchmark exactly: 1,366 (950 Not Stressed, 416 Stressed).")
    else:
        print(f"  [WARN] Window counts differ from standard: got {n_total} (c0={c0}, c1={c1}). Expected 1366 (950 / 416).")

    all_subjects = np.unique(subjects)
    n_folds = len(all_subjects)
    print(f"\n[2/4] Executing 20-Fold LOSO (each fold: 1 test subject, 1 validation subject, 18 train subjects)...")

    fold_metrics = []
    all_test_preds = []
    all_test_labels = []
    all_test_probs = []

    t_all_start = time.time()

    for fold_idx, test_subj in enumerate(all_subjects):
        t_fold = time.time()

        # Deterministic partition: 1 test subject, 1 validation subject, 18 train subjects
        train_pool = [s for s in all_subjects if s != test_subj]
        val_subj = train_pool[0]
        train_subjs = train_pool[1:]

        train_mask = np.isin(subjects, train_subjs)
        val_mask = subjects == val_subj
        test_mask = subjects == test_subj

        # Class weights on training fold
        tr_lbl = labels[train_mask]
        w0 = len(tr_lbl) / (2.0 * max(1, (tr_lbl == 0).sum()))
        w1 = len(tr_lbl) / (2.0 * max(1, (tr_lbl == 1).sum()))
        class_weights = torch.tensor([w0, w1], dtype=torch.float32).to(device)

        # Datasets & Loaders
        ds_tr = PhysioTorchDataset(windows[train_mask], labels[train_mask], subjects[train_mask], survey_dict, augment=True)
        ds_va = PhysioTorchDataset(windows[val_mask], labels[val_mask], subjects[val_mask], survey_dict, augment=False)
        ds_te = PhysioTorchDataset(windows[test_mask], labels[test_mask], subjects[test_mask], survey_dict, augment=False)

        ldr_tr = DataLoader(ds_tr, batch_size=args.batch_size, shuffle=True)
        ldr_va = DataLoader(ds_va, batch_size=args.batch_size, shuffle=False)
        ldr_te = DataLoader(ds_te, batch_size=args.batch_size, shuffle=False)

        # Model instance
        model = PhysioTCN(
            num_physio_channels=6,
            num_classes=2,
            num_channels=(32, 64, 128, 128),
            kernel_size=3,
            dropout=0.3,
            num_survey_features=num_survey
        ).to(device)

        criterion = nn.CrossEntropyLoss(weight=class_weights)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

        best_val_f1 = -1.0
        best_fold_weights = None
        patience_cnt = 0

        for epoch in range(1, args.epochs + 1):
            model.train()
            for batch in ldr_tr:
                if args.use_survey:
                    x, s, y = batch
                    x, s, y = x.to(device), s.to(device), y.to(device)
                    out = model(x, s)
                else:
                    x, y = batch
                    x, y = x.to(device), y.to(device)
                    out = model(x)

                loss = criterion(out, y)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            scheduler.step()

            # Validation
            model.eval()
            va_preds, va_labels = [], []
            with torch.no_grad():
                for batch in ldr_va:
                    if args.use_survey:
                        x, s, y = batch
                        x, s = x.to(device), s.to(device)
                        out = model(x, s)
                    else:
                        x, y = batch
                        x = x.to(device)
                        out = model(x)
                    preds = out.argmax(dim=1).cpu().numpy()
                    va_preds.extend(preds)
                    va_labels.extend(y.numpy())

            v_f1 = f1_score(va_labels, va_preds, average="macro", zero_division=0)
            if v_f1 > best_val_f1:
                best_val_f1 = v_f1
                best_fold_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                patience_cnt = 0
            else:
                patience_cnt += 1
                if patience_cnt >= args.patience:
                    break

        if best_fold_weights is not None:
            model.load_state_dict({k: v.to(device) for k, v in best_fold_weights.items()})

        # Test Evaluation for this subject
        model.eval()
        fold_te_preds, fold_te_labels, fold_te_probs = [], [], []
        with torch.no_grad():
            for batch in ldr_te:
                if args.use_survey:
                    x, s, y = batch
                    x, s = x.to(device), s.to(device)
                    out = model(x, s)
                else:
                    x, y = batch
                    x = x.to(device)
                    out = model(x)
                probs = torch.softmax(out, dim=1).cpu().numpy()
                preds = probs.argmax(axis=1)
                fold_te_preds.extend(preds)
                fold_te_labels.extend(y.numpy())
                fold_te_probs.extend(probs)

        fold_te_preds = np.array(fold_te_preds)
        fold_te_labels = np.array(fold_te_labels)
        fold_te_probs = np.array(fold_te_probs)

        m = compute_fold_metrics(fold_te_labels, fold_te_preds, fold_te_probs)
        m["fold"] = fold_idx + 1
        m["test_subject"] = int(test_subj)
        m["val_subject"] = int(val_subj)
        m["train_subjects"] = [int(s) for s in train_subjs]
        m["n_test_windows"] = len(fold_te_labels)
        fold_metrics.append(m)

        all_test_preds.extend(fold_te_preds)
        all_test_labels.extend(fold_te_labels)
        all_test_probs.extend(fold_te_probs)

        auc_str = f"{m['roc_auc']:5.3f}" if not np.isnan(m['roc_auc']) else "  N/A"
        print(f"  Fold {fold_idx+1:2d}/{n_folds} (Subj {test_subj:2d}): "
              f"Acc={m['accuracy']*100:5.1f}% | "
              f"BAcc={m['balanced_accuracy']*100:5.1f}% | "
              f"Macro F1={m['macro_f1']*100:5.1f}% | "
              f"AUC={auc_str} "
              f"({time.time()-t_fold:.1f}s, n={len(fold_te_labels)})")

    # Aggregate LOSO Results
    summary = aggregate_metrics(fold_metrics)
    all_test_labels = np.array(all_test_labels)
    all_test_preds = np.array(all_test_preds)
    all_test_probs = np.array(all_test_probs)
    pooled_cm = confusion_matrix(all_test_labels, all_test_preds)

    print("\n" + "=" * 70)
    print("  PHYSIO TCN 20-FOLD LOSO FINAL SUMMARY")
    print("=" * 70)
    print(f"  Accuracy:          {summary['accuracy_mean']*100:5.2f}% ± {summary['accuracy_std']*100:4.2f}%")
    print(f"  Balanced Accuracy: {summary['balanced_accuracy_mean']*100:5.2f}% ± {summary['balanced_accuracy_std']*100:4.2f}%")
    print(f"  Macro F1:          {summary['macro_f1_mean']*100:5.2f}% ± {summary['macro_f1_std']*100:4.2f}%")
    print(f"  Macro Precision:   {summary['macro_precision_mean']*100:5.2f}% ± {summary['macro_precision_std']*100:4.2f}%")
    print(f"  Macro Recall:      {summary['macro_recall_mean']*100:5.2f}% ± {summary['macro_recall_std']*100:4.2f}%")
    print(f"  ROC AUC:           {summary['roc_auc_mean']:5.3f} ± {summary['roc_auc_std']:5.3f}")
    print(f"  Total Time:        {time.time()-t_all_start:.1f}s ({((time.time()-t_all_start)/60):.1f} min)")
    print(f"  Pooled CM (n={len(all_test_labels)}):\n{pooled_cm}")
    print("=" * 70)

    # 4. Save Artifacts
    print("\n[3/4] Saving per-fold results and pooled evaluation artifacts...")
    model_sample = PhysioTCN(num_survey_features=num_survey)
    model_params = sum(p.numel() for p in model_sample.parameters())

    results_data = {
        "model_name": "PhysioTCN",
        "num_folds": n_folds,
        "parameters": model_params,
        "receptive_field_steps": model_sample.compute_receptive_field(),
        "use_survey": args.use_survey,
        "pooled_window_count": len(all_test_labels),
        "pooled_confusion_matrix": pooled_cm.tolist(),
        "summary": summary,
        "folds": fold_metrics
    }

    with open(out_json, "w") as f:
        json.dump(results_data, f, indent=2)
    print(f"  [OK] Saved LOSO metrics to {out_json}")

    # Plot pooled confusion matrix & ROC curve
    plot_confusion_matrix(
        all_test_labels, all_test_preds,
        class_names=["Not Stressed", "Stressed"],
        title="PhysioTCN Pooled LOSO Confusion Matrix (20 Folds)",
        save_path=str(out_dir / "tcn_loso_confusion_matrix.png")
    )

    plot_roc_curve(
        all_test_labels, all_test_probs,
        num_classes=2,
        class_names=["Not Stressed", "Stressed"],
        title="PhysioTCN Pooled LOSO ROC Curve (20 Folds)",
        save_path=str(out_dir / "tcn_loso_roc_curve.png")
    )
    print(f"  [OK] Saved pooled LOSO plots to {out_dir}/")


if __name__ == "__main__":
    main()
