"""
Comprehensive Experiment Suite for PhysioNet Improvement.
Executes Tasks 1 through 8 systematically under Leave-One-Subject-Out (LOSO).
Saves logs, tables, checkpoints, and visualization plots.
"""

import os
import sys
import time
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score,
    precision_score, recall_score, roc_auc_score, confusion_matrix, roc_curve, auc
)
import xgboost as xgb

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
from utils import set_seed, plot_confusion_matrix, plot_roc_curve, plot_training_curves
from data.physio_dataset_v2 import (
    load_raw_physio, extract_windows_from_df,
    extract_handcrafted_features, load_survey_dict, PhysioTorchDataset
)
from models.physio_model import PhysioNet
from models.physio_model_v2 import PhysioNetV2

PLOT_DIR = Path("plots")
CHECKPOINT_DIR = Path("checkpoints")
PLOT_DIR.mkdir(exist_ok=True)
CHECKPOINT_DIR.mkdir(exist_ok=True)


def compute_fold_metrics(y_true, y_pred, y_probs):
    """Compute all standard evaluation metrics for a single fold."""
    acc = accuracy_score(y_true, y_pred)
    bacc = balanced_accuracy_score(y_true, y_pred)
    mf1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    prec = precision_score(y_true, y_pred, average="macro", zero_division=0)
    rec = recall_score(y_true, y_pred, average="macro", zero_division=0)

    try:
        if len(np.unique(y_true)) > 1:
            roc = roc_auc_score(y_true, y_probs[:, 1])
        else:
            roc = float("nan")
    except Exception:
        roc = float("nan")

    return {
        "accuracy": acc,
        "balanced_accuracy": bacc,
        "macro_f1": mf1,
        "precision": prec,
        "recall": rec,
        "roc_auc": roc
    }


def aggregate_metrics(fold_metrics_list):
    """Aggregate metrics across 20 LOSO folds into mean and std."""
    keys = ["accuracy", "balanced_accuracy", "macro_f1", "precision", "recall", "roc_auc"]
    summary = {}
    for k in keys:
        vals = [m[k] for m in fold_metrics_list if not np.isnan(m[k])]
        summary[f"{k}_mean"] = float(np.mean(vals))
        summary[f"{k}_std"] = float(np.std(vals))
    return summary


def format_summary_row(name, summary):
    """Format summary row for display table."""
    return (
        f"{name:<25} | "
        f"{summary['accuracy_mean']*100:5.2f} ± {summary['accuracy_std']*100:4.2f}% | "
        f"{summary['balanced_accuracy_mean']*100:5.2f} ± {summary['balanced_accuracy_std']*100:4.2f}% | "
        f"{summary['macro_f1_mean']*100:5.2f} ± {summary['macro_f1_std']*100:4.2f}% | "
        f"{summary['precision_mean']*100:5.2f} ± {summary['precision_std']*100:4.2f}% | "
        f"{summary['recall_mean']*100:5.2f} ± {summary['recall_std']*100:4.2f}% | "
        f"{summary['roc_auc_mean']:5.3f} ± {summary['roc_auc_std']:5.3f}"
    )


# ─────────────────────────────────────────────────────────────
# TASK 1: Window Labeling & Dropping Statistics
# ─────────────────────────────────────────────────────────────
def run_task1():
    print("\n" + "=" * 70)
    print("TASK 1: Window Labeling on 60sn File (90% Purity Threshold)")
    print("=" * 70)

    df_60 = load_raw_physio("physiological_signals_60sn.csv")
    windows, labels, subjects, stats = extract_windows_from_df(
        df_60, window_size=200, stride=100, purity_thresh=0.9, norm_type="none"
    )

    c0 = int((labels == 0).sum())
    c1 = int((labels == 1).sum())

    print(f"Total windows extracted: {stats['total_windows']}")
    print(f"Dropped windows (< 90% purity): {stats['dropped_windows']} ({stats['drop_rate']:.2f}%)")
    print(f"Retained windows: {stats['kept_windows']} ({100.0 - stats['drop_rate']:.2f}%)")
    print(f"Class distribution after filtering: Not Stressed = {c0} ({c0/len(labels)*100:.1f}%), Stressed = {c1} ({c1/len(labels)*100:.1f}%)")

    return stats


# ─────────────────────────────────────────────────────────────
# TASK 2: Old PhysioNet with LOSO Cross-Validation
# ─────────────────────────────────────────────────────────────
def run_task2(device=None):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("\n" + "=" * 70)
    print("TASK 2: Old PhysioNet (1D-CNN + BiLSTM + Survey) under 20-fold LOSO")
    print("=" * 70)

    set_seed(42)
    df_60 = load_raw_physio("physiological_signals_60sn.csv")
    survey_dict, n_survey = load_survey_dict()

    # Old PhysioNet used global normalization
    windows, labels, subjects, _ = extract_windows_from_df(
        df_60, window_size=200, stride=100, purity_thresh=0.9, norm_type="global"
    )

    all_subjects = np.unique(subjects)
    fold_metrics = []
    all_test_preds, all_test_labels, all_test_probs = [], [], []

    print(f"Evaluating {len(all_subjects)} subjects with LOSO...")
    for fold_idx, test_subj in enumerate(all_subjects):
        t0 = time.time()
        # Train pool = remaining 19 subjects
        train_pool_subjs = [s for s in all_subjects if s != test_subj]
        val_subj = train_pool_subjs[0]  # Deterministic inner validation subject
        train_subjs = train_pool_subjs[1:]

        train_mask = np.isin(subjects, train_subjs)
        val_mask = subjects == val_subj
        test_mask = subjects == test_subj

        # Class weights on training fold
        train_labels = labels[train_mask]
        c0 = (train_labels == 0).sum()
        c1 = (train_labels == 1).sum()
        w0 = len(train_labels) / (2.0 * max(1, c0))
        w1 = len(train_labels) / (2.0 * max(1, c1))
        class_weights = torch.tensor([w0, w1], dtype=torch.float32).to(device)

        # Datasets & Loaders
        ds_train = PhysioTorchDataset(windows[train_mask], labels[train_mask], subjects[train_mask], survey_dict, augment=False)
        ds_val = PhysioTorchDataset(windows[val_mask], labels[val_mask], subjects[val_mask], survey_dict, augment=False)
        ds_test = PhysioTorchDataset(windows[test_mask], labels[test_mask], subjects[test_mask], survey_dict, augment=False)

        loader_train = DataLoader(ds_train, batch_size=64, shuffle=True)
        loader_val = DataLoader(ds_val, batch_size=64, shuffle=False)
        loader_test = DataLoader(ds_test, batch_size=64, shuffle=False)

        # Model: Old PhysioNet architecture
        model = PhysioNet(num_physio_channels=6, num_survey_features=n_survey, num_classes=2, dropout=0.5).to(device)
        criterion = nn.CrossEntropyLoss(weight=class_weights)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

        # Early stopping on val loss (Old PhysioNet setup, patience=7)
        best_val_loss = float("inf")
        best_weights = None
        patience = 7
        patience_counter = 0

        for epoch in range(1, 25):  # up to 25 epochs
            model.train()
            for x, s, y in loader_train:
                x, s, y = x.to(device), s.to(device), y.to(device)
                optimizer.zero_grad()
                out = model(x, s)
                loss = criterion(out, y)
                loss.backward()
                optimizer.step()

            # Validate
            model.eval()
            val_loss = 0.0
            val_total = 0
            with torch.no_grad():
                for x, s, y in loader_val:
                    x, s, y = x.to(device), s.to(device), y.to(device)
                    out = model(x, s)
                    val_loss += criterion(out, y).item() * len(y)
                    val_total += len(y)
            val_loss /= max(1, val_total)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    break

        # Load best weights
        if best_weights is not None:
            model.load_state_dict({k: v.to(device) for k, v in best_weights.items()})

        # Test evaluation
        model.eval()
        fold_preds, fold_labels, fold_probs = [], [], []
        with torch.no_grad():
            for x, s, y in loader_test:
                x, s = x.to(device), s.to(device)
                out = model(x, s)
                probs = torch.softmax(out, dim=1).cpu().numpy()
                preds = probs.argmax(axis=1)
                fold_preds.extend(preds)
                fold_labels.extend(y.numpy())
                fold_probs.extend(probs)

        fold_preds = np.array(fold_preds)
        fold_labels = np.array(fold_labels)
        fold_probs = np.array(fold_probs)

        m = compute_fold_metrics(fold_labels, fold_preds, fold_probs)
        fold_metrics.append(m)

        all_test_preds.extend(fold_preds)
        all_test_labels.extend(fold_labels)
        all_test_probs.extend(fold_probs)

        print(f"  Fold {fold_idx+1:2d} (Subj {test_subj:2d}): Acc={m['accuracy']*100:5.1f}%, BAcc={m['balanced_accuracy']*100:5.1f}%, F1={m['macro_f1']*100:5.1f}%, AUC={m['roc_auc']:5.3f} ({time.time()-t0:.1f}s)")

    summary = aggregate_metrics(fold_metrics)
    print("\nOld PhysioNet LOSO Summary:")
    print(format_summary_row("Old PhysioNet (LOSO)", summary))
    return summary, fold_metrics, (all_test_labels, all_test_preds, all_test_probs)


# ─────────────────────────────────────────────────────────────
# TASK 3: Hand-crafted Feature Baseline (RF & XGBoost under LOSO)
# ─────────────────────────────────────────────────────────────
def run_task3():
    print("\n" + "=" * 70)
    print("TASK 3: Hand-crafted Features with RandomForest & XGBoost (LOSO)")
    print("=" * 70)

    set_seed(42)
    df_60 = load_raw_physio("physiological_signals_60sn.csv")

    # Extract windows without normalization first to extract raw physics features
    windows, labels, subjects, _ = extract_windows_from_df(
        df_60, window_size=200, stride=100, purity_thresh=0.9, norm_type="none"
    )

    print("Extracting hand-crafted features for all windows...")
    t0 = time.time()
    X_feats = extract_handcrafted_features(windows)
    print(f"Extracted {X_feats.shape[1]} features for {len(X_feats)} windows in {time.time()-t0:.1f}s.")

    all_subjects = np.unique(subjects)

    rf_metrics = []
    xgb_metrics = []

    for fold_idx, test_subj in enumerate(all_subjects):
        train_mask = subjects != test_subj
        test_mask = subjects == test_subj

        X_train, y_train = X_feats[train_mask], labels[train_mask]
        X_test, y_test = X_feats[test_mask], labels[test_mask]

        # Standard scale features using train statistics only
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        # 1. Random Forest
        rf = RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=42, n_jobs=-1)
        rf.fit(X_train_scaled, y_train)
        rf_probs = rf.predict_proba(X_test_scaled)
        rf_preds = rf_probs.argmax(axis=1)
        m_rf = compute_fold_metrics(y_test, rf_preds, rf_probs)
        rf_metrics.append(m_rf)

        # 2. XGBoost
        # Compute scale_pos_weight
        c0 = (y_train == 0).sum()
        c1 = (y_train == 1).sum()
        spw = c0 / max(1, c1)
        model_xgb = xgb.XGBClassifier(
            n_estimators=100, learning_rate=0.05, max_depth=4,
            scale_pos_weight=spw, random_state=42, eval_metric="logloss"
        )
        model_xgb.fit(X_train_scaled, y_train)
        xgb_probs = model_xgb.predict_proba(X_test_scaled)
        xgb_preds = xgb_probs.argmax(axis=1)
        m_xgb = compute_fold_metrics(y_test, xgb_preds, xgb_probs)
        xgb_metrics.append(m_xgb)

        print(f"  Fold {fold_idx+1:2d} (Subj {test_subj:2d}): RF Acc={m_rf['accuracy']*100:5.1f}% F1={m_rf['macro_f1']*100:5.1f}% | XGB Acc={m_xgb['accuracy']*100:5.1f}% F1={m_xgb['macro_f1']*100:5.1f}%")

    rf_summary = aggregate_metrics(rf_metrics)
    xgb_summary = aggregate_metrics(xgb_metrics)

    print("\nBaseline LOSO Results:")
    print(format_summary_row("RandomForest (LOSO)", rf_summary))
    print(format_summary_row("XGBoost (LOSO)", xgb_summary))

    return rf_summary, xgb_summary, rf_metrics, xgb_metrics


# ─────────────────────────────────────────────────────────────
# TASK 4: Normalization Comparison (Per-Subject vs Global)
# ─────────────────────────────────────────────────────────────
def run_task4():
    print("\n" + "=" * 70)
    print("TASK 4: Normalization Comparison: Per-Subject vs Global (using RF & XGB)")
    print("=" * 70)

    set_seed(42)
    df_60 = load_raw_physio("physiological_signals_60sn.csv")

    # 1. Global Normalization
    win_g, labels_g, subjs_g, _ = extract_windows_from_df(
        df_60, window_size=200, stride=100, purity_thresh=0.9, norm_type="global"
    )
    X_g = extract_handcrafted_features(win_g)

    # 2. Per-Subject Normalization
    win_p, labels_p, subjs_p, _ = extract_windows_from_df(
        df_60, window_size=200, stride=100, purity_thresh=0.9, norm_type="per_subject"
    )
    X_p = extract_handcrafted_features(win_p)

    all_subjects = np.unique(subjs_g)

    def eval_loso_rf(X, y, subjs):
        metrics = []
        for test_s in all_subjects:
            tr_m, te_m = subjs != test_s, subjs == test_s
            scaler = StandardScaler()
            X_tr = scaler.fit_transform(X[tr_m])
            X_te = scaler.transform(X[te_m])
            rf = RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=42, n_jobs=-1)
            rf.fit(X_tr, y[tr_m])
            probs = rf.predict_proba(X_te)
            preds = probs.argmax(axis=1)
            metrics.append(compute_fold_metrics(y[te_m], preds, probs))
        return aggregate_metrics(metrics)

    g_summary = eval_loso_rf(X_g, labels_g, subjs_g)
    p_summary = eval_loso_rf(X_p, labels_p, subjs_p)

    print("Normalization Comparison (RF Baseline under LOSO):")
    print(format_summary_row("Global Normalization", g_summary))
    print(format_summary_row("Per-Subject Normalization", p_summary))

    return {"global": g_summary, "per_subject": p_summary}


# ─────────────────────────────────────────────────────────────
# TASK 5: Survey Features Ablation (With vs Without Survey)
# ─────────────────────────────────────────────────────────────
def run_task5(device=None):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("\n" + "=" * 70)
    print("TASK 5: Survey Features Ablation: With Survey vs Without Survey (PhysioNetV2)")
    print("=" * 70)

    set_seed(42)
    df_60 = load_raw_physio("physiological_signals_60sn.csv")
    survey_dict, n_survey = load_survey_dict()

    win, labels, subjects, _ = extract_windows_from_df(
        df_60, window_size=200, stride=100, purity_thresh=0.9, norm_type="per_subject"
    )
    all_subjects = np.unique(subjects)

    def train_and_eval(use_survey=True):
        fold_metrics = []
        for test_s in all_subjects:
            train_pool = [s for s in all_subjects if s != test_s]
            val_s = train_pool[0]
            train_s = train_pool[1:]

            tr_m = np.isin(subjects, train_s)
            va_m = subjects == val_s
            te_m = subjects == test_s

            tr_lbl = labels[tr_m]
            w0 = len(tr_lbl) / (2.0 * max(1, (tr_lbl == 0).sum()))
            w1 = len(tr_lbl) / (2.0 * max(1, (tr_lbl == 1).sum()))
            cw = torch.tensor([w0, w1], dtype=torch.float32).to(device)

            s_dict = survey_dict if use_survey else None
            ds_tr = PhysioTorchDataset(win[tr_m], labels[tr_m], subjects[tr_m], s_dict, augment=True)
            ds_va = PhysioTorchDataset(win[va_m], labels[va_m], subjects[va_m], s_dict, augment=False)
            ds_te = PhysioTorchDataset(win[te_m], labels[te_m], subjects[te_m], s_dict, augment=False)

            ldr_tr = DataLoader(ds_tr, batch_size=64, shuffle=True)
            ldr_va = DataLoader(ds_va, batch_size=64, shuffle=False)
            ldr_te = DataLoader(ds_te, batch_size=64, shuffle=False)

            model = PhysioNetV2(
                num_physio_channels=6,
                num_survey_features=n_survey if use_survey else 0,
                num_classes=2,
                dropout=0.5
            ).to(device)

            criterion = nn.CrossEntropyLoss(weight=cw)
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)

            best_mf1 = -1.0
            best_weights = None
            patience = 8
            patience_cnt = 0

            for epoch in range(1, 25):
                model.train()
                for batch in ldr_tr:
                    if use_survey:
                        x, s, y = batch
                        x, s, y = x.to(device), s.to(device), y.to(device)
                        optimizer.zero_grad()
                        out = model(x, s)
                    else:
                        x, y = batch
                        x, y = x.to(device), y.to(device)
                        optimizer.zero_grad()
                        out = model(x)
                    loss = criterion(out, y)
                    loss.backward()
                    optimizer.step()

                # Validate macro F1
                model.eval()
                v_preds, v_labels = [], []
                with torch.no_grad():
                    for batch in ldr_va:
                        if use_survey:
                            x, s, y = batch
                            x, s = x.to(device), s.to(device)
                            out = model(x, s)
                        else:
                            x, y = batch
                            x = x.to(device)
                            out = model(x)
                        preds = out.argmax(dim=1).cpu().numpy()
                        v_preds.extend(preds)
                        v_labels.extend(y.numpy())
                v_f1 = f1_score(v_labels, v_preds, average="macro", zero_division=0)

                if v_f1 > best_mf1:
                    best_mf1 = v_f1
                    best_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                    patience_cnt = 0
                else:
                    patience_cnt += 1
                    if patience_cnt >= patience:
                        break

            if best_weights is not None:
                model.load_state_dict({k: v.to(device) for k, v in best_weights.items()})

            # Evaluate on test
            model.eval()
            t_preds, t_labels, t_probs = [], [], []
            with torch.no_grad():
                for batch in ldr_te:
                    if use_survey:
                        x, s, y = batch
                        x, s = x.to(device), s.to(device)
                        out = model(x, s)
                    else:
                        x, y = batch
                        x = x.to(device)
                        out = model(x)
                    probs = torch.softmax(out, dim=1).cpu().numpy()
                    preds = probs.argmax(axis=1)
                    t_preds.extend(preds)
                    t_labels.extend(y.numpy())
                    t_probs.extend(probs)

            fold_metrics.append(compute_fold_metrics(np.array(t_labels), np.array(t_preds), np.array(t_probs)))

        return aggregate_metrics(fold_metrics)

    print("Running with survey features...")
    with_survey_summary = train_and_eval(use_survey=True)
    print("Running without survey features...")
    no_survey_summary = train_and_eval(use_survey=False)

    print("\nSurvey Feature Ablation Results:")
    print(format_summary_row("With Survey Features", with_survey_summary))
    print(format_summary_row("Without Survey Features", no_survey_summary))

    return {"with_survey": with_survey_summary, "no_survey": no_survey_summary}


# ─────────────────────────────────────────────────────────────
# TASK 6: Train & Evaluate PhysioNet v2 (Comprehensive LOSO)
# ─────────────────────────────────────────────────────────────
def run_task6(device=None):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("\n" + "=" * 70)
    print("TASK 6: PhysioNet v2 (Compact, Augmentations, Per-Subject Norm, Macro F1 Stopping)")
    print("=" * 70)

    set_seed(42)
    df_60 = load_raw_physio("physiological_signals_60sn.csv")

    win, labels, subjects, _ = extract_windows_from_df(
        df_60, window_size=200, stride=100, purity_thresh=0.9, norm_type="per_subject"
    )
    all_subjects = np.unique(subjects)

    fold_metrics = []
    all_test_preds, all_test_labels, all_test_probs = [], [], []

    best_global_f1 = -1.0
    best_global_state = None

    # Track curves for a representative fold to plot
    sample_train_losses, sample_val_losses = [], []
    sample_train_accs, sample_val_accs = [], []

    for fold_idx, test_s in enumerate(all_subjects):
        t0 = time.time()
        train_pool = [s for s in all_subjects if s != test_s]
        val_s = train_pool[0]
        train_s = train_pool[1:]

        tr_m = np.isin(subjects, train_s)
        va_m = subjects == val_s
        te_m = subjects == test_s

        # Class weights
        tr_lbl = labels[tr_m]
        w0 = len(tr_lbl) / (2.0 * max(1, (tr_lbl == 0).sum()))
        w1 = len(tr_lbl) / (2.0 * max(1, (tr_lbl == 1).sum()))
        cw = torch.tensor([w0, w1], dtype=torch.float32).to(device)

        # Datasets
        ds_tr = PhysioTorchDataset(win[tr_m], labels[tr_m], subjects[tr_m], survey_dict=None, augment=True)
        ds_va = PhysioTorchDataset(win[va_m], labels[va_m], subjects[va_m], survey_dict=None, augment=False)
        ds_te = PhysioTorchDataset(win[te_m], labels[te_m], subjects[te_m], survey_dict=None, augment=False)

        ldr_tr = DataLoader(ds_tr, batch_size=64, shuffle=True)
        ldr_va = DataLoader(ds_va, batch_size=64, shuffle=False)
        ldr_te = DataLoader(ds_te, batch_size=64, shuffle=False)

        # PhysioNet v2 model: 0 survey features
        model = PhysioNetV2(
            num_physio_channels=6,
            num_survey_features=0,
            num_classes=2,
            dropout=0.5
        ).to(device)

        criterion = nn.CrossEntropyLoss(weight=cw)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=25, eta_min=1e-6)

        best_val_f1 = -1.0
        best_fold_weights = None
        patience = 8
        patience_cnt = 0

        fold_tr_losses, fold_va_losses = [], []
        fold_tr_accs, fold_va_accs = [], []

        for epoch in range(1, 26):
            model.train()
            tr_loss, tr_corr, tr_tot = 0.0, 0, 0
            for x, y in ldr_tr:
                x, y = x.to(device), y.to(device)
                optimizer.zero_grad()
                out = model(x)
                loss = criterion(out, y)
                loss.backward()
                optimizer.step()

                tr_loss += loss.item() * len(y)
                tr_corr += (out.argmax(dim=1) == y).sum().item()
                tr_tot += len(y)

            scheduler.step()

            # Validation
            model.eval()
            va_loss, va_corr, va_tot = 0.0, 0, 0
            v_preds, v_labels = [], []
            with torch.no_grad():
                for x, y in ldr_va:
                    x, y = x.to(device), y.to(device)
                    out = model(x)
                    loss = criterion(out, y)
                    va_loss += loss.item() * len(y)
                    preds = out.argmax(dim=1)
                    va_corr += (preds == y).sum().item()
                    va_tot += len(y)
                    v_preds.extend(preds.cpu().numpy())
                    v_labels.extend(y.cpu().numpy())

            v_f1 = f1_score(v_labels, v_preds, average="macro", zero_division=0)

            fold_tr_losses.append(tr_loss / max(1, tr_tot))
            fold_va_losses.append(va_loss / max(1, va_tot))
            fold_tr_accs.append(tr_corr / max(1, tr_tot))
            fold_va_accs.append(va_corr / max(1, va_tot))

            if v_f1 > best_val_f1:
                best_val_f1 = v_f1
                best_fold_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                patience_cnt = 0
            else:
                patience_cnt += 1
                if patience_cnt >= patience:
                    break

        if fold_idx == 0:
            sample_train_losses = fold_tr_losses
            sample_val_losses = fold_va_losses
            sample_train_accs = fold_tr_accs
            sample_val_accs = fold_va_accs

        if best_fold_weights is not None:
            model.load_state_dict({k: v.to(device) for k, v in best_fold_weights.items()})

        # Test evaluation
        model.eval()
        t_preds, t_labels, t_probs = [], [], []
        with torch.no_grad():
            for x, y in ldr_te:
                x = x.to(device)
                out = model(x)
                probs = torch.softmax(out, dim=1).cpu().numpy()
                preds = probs.argmax(axis=1)
                t_preds.extend(preds)
                t_labels.extend(y.numpy())
                t_probs.extend(probs)

        t_preds = np.array(t_preds)
        t_labels = np.array(t_labels)
        t_probs = np.array(t_probs)

        m = compute_fold_metrics(t_labels, t_preds, t_probs)
        fold_metrics.append(m)

        all_test_preds.extend(t_preds)
        all_test_labels.extend(t_labels)
        all_test_probs.extend(t_probs)

        if m["macro_f1"] > best_global_f1:
            best_global_f1 = m["macro_f1"]
            best_global_state = best_fold_weights

        print(f"  Fold {fold_idx+1:2d} (Subj {test_s:2d}): Acc={m['accuracy']*100:5.1f}%, BAcc={m['balanced_accuracy']*100:5.1f}%, F1={m['macro_f1']*100:5.1f}%, AUC={m['roc_auc']:5.3f} ({time.time()-t0:.1f}s)")

    # Save best checkpoint
    if best_global_state is not None:
        best_ckpt_path = CHECKPOINT_DIR / "physio_v2_best.pth"
        torch.save(best_global_state, best_ckpt_path)
        print(f"\n[OK] Saved best PhysioNet v2 checkpoint to {best_ckpt_path}")

    # Save training curves plot
    if len(sample_train_losses) > 0:
        plot_training_curves(
            sample_train_losses, sample_val_losses, sample_train_accs, sample_val_accs,
            title="PhysioNet v2 Training Curves",
            save_path=str(PLOT_DIR / "physio_v2_training_curves.png")
        )

    # Save Confusion Matrix plot (aggregated across all 20 test folds)
    all_test_labels = np.array(all_test_labels)
    all_test_preds = np.array(all_test_preds)
    all_test_probs = np.array(all_test_probs)

    plot_confusion_matrix(
        all_test_labels, all_test_preds,
        class_names=["Not Stressed", "Stressed"],
        title="PhysioNet v2 LOSO Confusion Matrix",
        save_path=str(PLOT_DIR / "physio_v2_confusion_matrix.png")
    )

    # Save ROC Curve plot
    plot_roc_curve(
        all_test_labels, all_test_probs,
        num_classes=2,
        class_names=["Not Stressed", "Stressed"],
        title="PhysioNet v2 LOSO ROC Curve",
        save_path=str(PLOT_DIR / "physio_v2_roc_curve.png")
    )

    summary = aggregate_metrics(fold_metrics)
    print("\nPhysioNet v2 LOSO Summary:")
    print(format_summary_row("PhysioNet v2 (LOSO)", summary))

    return summary, fold_metrics


# ─────────────────────────────────────────────────────────────
# TASK 7: Ablation on 30sn and 15sn Files
# ─────────────────────────────────────────────────────────────
def run_task7():
    print("\n" + "=" * 70)
    print("TASK 7: Ablation on 60sn vs 30sn vs 15sn Files (RF Baseline under LOSO)")
    print("=" * 70)

    files = [
        ("60sn", "physiological_signals_60sn.csv"),
        ("30sn", "physiological_signals_30sn.csv"),
        ("15sn", "physiological_signals_15sn.csv")
    ]

    results = {}
    for name, fname in files:
        df = load_raw_physio(fname)
        win, labels, subjects, stats = extract_windows_from_df(
            df, window_size=200, stride=100, purity_thresh=0.9, norm_type="per_subject"
        )
        print(f"File {name}: {stats['kept_windows']} valid windows (dropped {stats['dropped_windows']} = {stats['drop_rate']:.1f}%)")

        X = extract_handcrafted_features(win)
        all_subjects = np.unique(subjects)

        metrics = []
        for test_s in all_subjects:
            tr_m, te_m = subjects != test_s, subjects == test_s
            scaler = StandardScaler()
            X_tr = scaler.fit_transform(X[tr_m])
            X_te = scaler.transform(X[te_m])

            rf = RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=42, n_jobs=-1)
            rf.fit(X_tr, labels[tr_m])
            probs = rf.predict_proba(X_te)
            preds = probs.argmax(axis=1)
            metrics.append(compute_fold_metrics(labels[te_m], preds, probs))

        summ = aggregate_metrics(metrics)
        results[name] = summ
        print(format_summary_row(f"{name} file", summ))

    return results


# ─────────────────────────────────────────────────────────────
# TASK 8: Window Length & Overlap Ablation
# ─────────────────────────────────────────────────────────────
def run_task8():
    print("\n" + "=" * 70)
    print("TASK 8: Window Length & Overlap Ablation (using 60sn file, RF Baseline under LOSO)")
    print("=" * 70)

    df_60 = load_raw_physio("physiological_signals_60sn.csv")
    window_sizes = [100, 200, 400]
    overlap_ratios = [0.0, 0.3, 0.5]

    grid_results = []

    for w_size in window_sizes:
        for overlap in overlap_ratios:
            # stride = int(w_size * (1 - overlap))
            stride = max(1, int(w_size * (1.0 - overlap)))
            win, labels, subjects, stats = extract_windows_from_df(
                df_60, window_size=w_size, stride=stride, purity_thresh=0.9, norm_type="per_subject"
            )

            if len(win) == 0:
                continue

            X = extract_handcrafted_features(win)
            all_subjects = np.unique(subjects)

            metrics = []
            for test_s in all_subjects:
                tr_m, te_m = subjects != test_s, subjects == test_s
                if len(np.unique(labels[tr_m])) < 2 or len(labels[te_m]) == 0:
                    continue
                scaler = StandardScaler()
                X_tr = scaler.fit_transform(X[tr_m])
                X_te = scaler.transform(X[te_m])

                rf = RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=42, n_jobs=-1)
                rf.fit(X_tr, labels[tr_m])
                probs = rf.predict_proba(X_te)
                preds = probs.argmax(axis=1)
                metrics.append(compute_fold_metrics(labels[te_m], preds, probs))

            summ = aggregate_metrics(metrics)
            tag = f"W={w_size}, Overlap={int(overlap*100)}%"
            grid_results.append({
                "window_size": w_size,
                "overlap": overlap,
                "stride": stride,
                "windows_count": len(win),
                "drop_rate": stats["drop_rate"],
                "summary": summ
            })
            print(format_summary_row(tag, summ))

    return grid_results


if __name__ == "__main__":
    t_start = time.time()
    results_all = {}

    # Task 1
    t1_stats = run_task1()
    results_all["task1"] = t1_stats

    # Task 2
    t2_summary, t2_folds, t2_raw = run_task2()
    results_all["task2"] = t2_summary

    # Task 3
    rf_summ, xgb_summ, _, _ = run_task3()
    results_all["task3_rf"] = rf_summ
    results_all["task3_xgb"] = xgb_summ

    # Task 4
    t4_res = run_task4()
    results_all["task4"] = t4_res

    # Task 5
    t5_res = run_task5()
    results_all["task5"] = t5_res

    # Task 6
    t6_summ, t6_folds = run_task6()
    results_all["task6"] = t6_summ

    # Task 7
    t7_res = run_task7()
    results_all["task7"] = t7_res

    # Task 8
    t8_res = run_task8()
    results_all["task8"] = t8_res

    # Save all raw results to JSON
    with open("experiments_results.json", "w") as f:
        json.dump(results_all, f, indent=2)

    print(f"\nAll experiments successfully completed in {time.time()-t_start:.1f}s!")
