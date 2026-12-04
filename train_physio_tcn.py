"""
Train PhysioTCN on Fixed Subject Split (Subjects 1-14 Train, 15-17 Val, 18-20 Test).

Protocol:
    - 200-step windows, stride 100 (50% overlap), per-subject z-score normalization
    - Binary labels: 0 Calm & 2 Amusement -> 0 (Not Stressed), 1 Stress -> 1 (Stressed)
    - Test split: exactly 249 windows (133 Not Stressed, 116 Stressed)
    - Early stopping on validation Macro F1 (patience 7)
    - AdamW (lr 1e-4, wd 1e-4), Cosine Annealing, data augmentation on train fold
    - Saves checkpoints/physio_tcn_best.pth and evaluation plots into results/physio_tcn/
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
import seaborn as sns

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score,
    precision_score, recall_score, roc_auc_score,
    confusion_matrix, classification_report
)

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import config
from utils import set_seed, plot_training_curves, plot_confusion_matrix, plot_roc_curve
from data.physio_dataset_v2 import (
    load_raw_physio, extract_windows_from_df,
    load_survey_dict, PhysioTorchDataset
)
from models.physio_tcn import PhysioTCN, get_model_summary


def parse_args():
    parser = argparse.ArgumentParser(description="Train PhysioTCN on Fixed Split")
    parser.add_argument("--epochs", type=int, default=25, help="Maximum training epochs (default 25)")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate (default 1e-4)")
    parser.add_argument("--wd", type=float, default=1e-4, help="Weight decay (default 1e-4)")
    parser.add_argument("--batch_size", type=int, default=64, help="Batch size (default 64)")
    parser.add_argument("--patience", type=int, default=7, help="Early stopping patience (default 7)")
    parser.add_argument("--use_survey", action="store_true", default=False, help="Include 17 survey features (default False)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default 42)")
    return parser.parse_args()


def train_one_epoch(model, loader, criterion, optimizer, device, use_survey=False):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for batch in loader:
        if use_survey:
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

        total_loss += loss.item() * len(y)
        preds = out.argmax(dim=1)
        correct += (preds == y).sum().item()
        total += len(y)

    return total_loss / max(1, total), correct / max(1, total)


def evaluate(model, loader, criterion, device, use_survey=False):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    all_preds, all_labels, all_probs = [], [], []

    with torch.no_grad():
        for batch in loader:
            if use_survey:
                x, s, y = batch
                x, s, y = x.to(device), s.to(device), y.to(device)
                out = model(x, s)
            else:
                x, y = batch
                x, y = x.to(device), y.to(device)
                out = model(x)

            loss = criterion(out, y)
            total_loss += loss.item() * len(y)
            probs = torch.softmax(out, dim=1)
            preds = probs.argmax(dim=1)
            correct += (preds == y).sum().item()
            total += len(y)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(y.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    avg_loss = total_loss / max(1, total)
    acc = correct / max(1, total)
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)

    mf1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    bacc = balanced_accuracy_score(all_labels, all_preds)
    return avg_loss, acc, mf1, bacc, all_preds, all_labels, all_probs


def main():
    args = parse_args()
    set_seed(args.seed)
    device = config.DEVICE

    out_dir = Path("results/physio_tcn")
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = Path(config.CHECKPOINT_DIR)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / "physio_tcn_best.pth"

    print("=" * 65)
    print("  TRAINING PhysioTCN ON FIXED SUBJECT SPLIT")
    print(f"  Device:           {device}")
    print(f"  Random Seed:      {args.seed}")
    print(f"  Survey Features:  {'Enabled (17 features)' if args.use_survey else 'Disabled (0 features, recommended)'}")
    print(f"  Target Checkpoint:{ckpt_path}")
    print("=" * 65)

    # 1. Load Data
    print("\n[1/5] Loading 60s physiological data...")
    df_60 = load_raw_physio("physiological_signals_60sn.csv")
    windows, labels, subjects, stats = extract_windows_from_df(
        df_60, window_size=config.WINDOW_SIZE, stride=config.WINDOW_STRIDE,
        purity_thresh=0.0, norm_type="per_subject"
    )

    survey_dict = None
    num_survey = 0
    if args.use_survey:
        survey_dict, num_survey = load_survey_dict()

    # 2. Partition Fixed Splits
    train_mask = np.isin(subjects, config.TRAIN_SUBJECTS)
    val_mask = np.isin(subjects, config.VAL_SUBJECTS)
    test_mask = np.isin(subjects, config.TEST_SUBJECTS)

    # STRICT ASSERTIONS ON TEST SPLIT
    n_test = test_mask.sum()
    n_test_c0 = (labels[test_mask] == 0).sum()
    n_test_c1 = (labels[test_mask] == 1).sum()
    print(f"  Train windows: {train_mask.sum()} (Subjects {config.TRAIN_SUBJECTS})")
    print(f"  Val windows:   {val_mask.sum()} (Subjects {config.VAL_SUBJECTS})")
    print(f"  Test windows:  {n_test} (Subjects {config.TEST_SUBJECTS}) | Calm/Not-Stressed: {n_test_c0}, Stressed: {n_test_c1}")

    assert n_test == 249, f"Expected 249 test windows, but found {n_test}!"
    assert n_test_c0 == 133, f"Expected 133 Not Stressed windows, but found {n_test_c0}!"
    assert n_test_c1 == 116, f"Expected 116 Stressed windows, but found {n_test_c1}!"
    print("  [OK] Test split assertions strictly verified (249 windows: 133 Calm, 116 Stress).")

    # 3. Datasets & Loaders
    ds_train = PhysioTorchDataset(windows[train_mask], labels[train_mask], subjects[train_mask], survey_dict, augment=True)
    ds_val = PhysioTorchDataset(windows[val_mask], labels[val_mask], subjects[val_mask], survey_dict, augment=False)
    ds_test = PhysioTorchDataset(windows[test_mask], labels[test_mask], subjects[test_mask], survey_dict, augment=False)

    loader_train = DataLoader(ds_train, batch_size=args.batch_size, shuffle=True)
    loader_val = DataLoader(ds_val, batch_size=args.batch_size, shuffle=False)
    loader_test = DataLoader(ds_test, batch_size=args.batch_size, shuffle=False)

    # Class weights for training fold (inverse frequency)
    train_labels = labels[train_mask]
    c0 = (train_labels == 0).sum()
    c1 = (train_labels == 1).sum()
    w0 = len(train_labels) / (2.0 * max(1, c0))
    w1 = len(train_labels) / (2.0 * max(1, c1))
    class_weights = torch.tensor([w0, w1], dtype=torch.float32).to(device)
    print(f"  Train class weights: Not Stressed={w0:.3f}, Stressed={w1:.3f}")

    # 4. Model Architecture & Optimization
    print("\n[2/5] Building PhysioTCN architecture...")
    model = PhysioTCN(
        num_physio_channels=6,
        num_classes=2,
        num_channels=(32, 64, 128, 128),
        kernel_size=3,
        dropout=0.3,
        num_survey_features=num_survey
    ).to(device)

    summary_info = get_model_summary(model)
    print(f"  Total Parameters: {summary_info['total_parameters']:,}")
    print(f"  Receptive Field:  {summary_info['receptive_field_steps']} steps (~{summary_info['receptive_field_steps']/4.0:.2f} s at 4 Hz)")

    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    # 5. Training Loop with Macro F1 Early Stopping
    print(f"\n[3/5] Starting training (max {args.epochs} epochs, patience {args.patience})...")
    best_val_f1 = -1.0
    best_weights = None
    patience_counter = 0

    train_losses, val_losses = [], []
    train_accs, val_accs = [], []

    t_start = time.time()
    for epoch in range(1, args.epochs + 1):
        t_ep = time.time()
        tr_loss, tr_acc = train_one_epoch(model, loader_train, criterion, optimizer, device, args.use_survey)
        scheduler.step()

        va_loss, va_acc, va_f1, va_bacc, _, _, _ = evaluate(model, loader_val, criterion, device, args.use_survey)

        train_losses.append(tr_loss); val_losses.append(va_loss)
        train_accs.append(tr_acc); val_accs.append(va_acc)

        is_best = va_f1 > best_val_f1
        if is_best:
            best_val_f1 = va_f1
            best_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
            flag = "(*)"
        else:
            patience_counter += 1
            flag = f"({patience_counter}/{args.patience})"

        print(f"  Epoch {epoch:2d}/{args.epochs:2d} | "
              f"Train L:{tr_loss:.4f} A:{tr_acc*100:5.1f}% | "
              f"Val L:{va_loss:.4f} A:{va_acc*100:5.1f}% F1:{va_f1*100:5.1f}% BAcc:{va_bacc*100:5.1f}% | "
              f"{time.time()-t_ep:.1f}s {flag}")

        if patience_counter >= args.patience:
            print(f"\n  [EARLY STOP] Validation Macro F1 did not improve for {args.patience} epochs.")
            break

    print(f"\n  Training completed in {time.time()-t_start:.1f}s. Best Val Macro F1: {best_val_f1*100:.2f}%")

    # Save best checkpoint
    if best_weights is not None:
        torch.save(best_weights, ckpt_path)
        print(f"  [OK] Saved best checkpoint to {ckpt_path}")
        model.load_state_dict({k: v.to(device) for k, v in best_weights.items()})

    # 6. Evaluation on Test Set
    print("\n[4/5] Evaluating best PhysioTCN on held-out test split (Subjects 18-20)...")
    _, test_acc, test_mf1, test_bacc, test_preds, test_labels, test_probs = evaluate(
        model, loader_test, criterion, device, args.use_survey
    )

    test_prec_w = precision_score(test_labels, test_preds, average="weighted", zero_division=0)
    test_rec_w = recall_score(test_labels, test_preds, average="weighted", zero_division=0)
    test_f1_w = f1_score(test_labels, test_preds, average="weighted", zero_division=0)
    test_prec_m = precision_score(test_labels, test_preds, average="macro", zero_division=0)
    test_rec_m = recall_score(test_labels, test_preds, average="macro", zero_division=0)
    test_auc = roc_auc_score(test_labels, test_probs[:, 1])
    cm = confusion_matrix(test_labels, test_preds)

    report_str = classification_report(test_labels, test_preds, target_names=["Not Stressed", "Stressed"], digits=4)

    print("\n" + "=" * 55)
    print("  PHYSIO TCN FIXED SPLIT TEST RESULTS (n=249)")
    print("=" * 55)
    print(f"  Accuracy:          {test_acc*100:5.2f}%")
    print(f"  Balanced Accuracy: {test_bacc*100:5.2f}%")
    print(f"  Macro F1:          {test_mf1*100:5.2f}%")
    print(f"  Weighted F1:       {test_f1_w*100:5.2f}%")
    print(f"  Weighted Prec:     {test_prec_w*100:5.2f}%")
    print(f"  Weighted Recall:   {test_rec_w*100:5.2f}%")
    print(f"  ROC AUC:           {test_auc:6.4f}")
    print("\nClassification Report:\n", report_str)
    print(f"Confusion Matrix:\n{cm}")
    print("=" * 55)

    # 7. Generate Visualizations & JSON
    print("\n[5/5] Generating figures and structured JSON artifacts...")
    plot_training_curves(
        train_losses, val_losses, train_accs, val_accs,
        title="PhysioTCN Training Curves (Fixed Split)",
        save_path=str(out_dir / "tcn_training_curves.png")
    )

    plot_confusion_matrix(
        test_labels, test_preds,
        class_names=["Not Stressed", "Stressed"],
        title="PhysioTCN Test Confusion Matrix (Fixed Split)",
        save_path=str(out_dir / "tcn_confusion_matrix.png")
    )

    plot_roc_curve(
        test_labels, test_probs,
        num_classes=2,
        class_names=["Not Stressed", "Stressed"],
        title="PhysioTCN Test ROC Curve (Fixed Split)",
        save_path=str(out_dir / "tcn_roc_curve.png")
    )

    # Save text report
    with open(out_dir / "fixed_split_report.txt", "w") as f:
        f.write("==================================================\n")
        f.write(f"  Accuracy:          {test_acc:.4f}\n")
        f.write(f"  Balanced Accuracy: {test_bacc:.4f}\n")
        f.write(f"  Weighted Prec:     {test_prec_w:.4f}\n")
        f.write(f"  Weighted Recall:   {test_rec_w:.4f}\n")
        f.write(f"  Weighted F1:       {test_f1_w:.4f}\n")
        f.write(f"  Macro F1:          {test_mf1:.4f}\n")
        f.write(f"  ROC AUC:           {test_auc:.4f}\n")
        f.write("==================================================\n\n")
        f.write("Classification Report:\n" + report_str + "\n\n")
        f.write(f"Confusion Matrix:\n{cm.tolist()}\n")

    # Save JSON summary
    results_json = {
        "model_name": "PhysioTCN",
        "split_type": "fixed",
        "train_subjects": config.TRAIN_SUBJECTS,
        "val_subjects": config.VAL_SUBJECTS,
        "test_subjects": config.TEST_SUBJECTS,
        "test_window_count": int(n_test),
        "test_class_distribution": {"not_stressed": int(n_test_c0), "stressed": int(n_test_c1)},
        "use_survey": args.use_survey,
        "parameters": summary_info["total_parameters"],
        "receptive_field_steps": summary_info["receptive_field_steps"],
        "metrics": {
            "accuracy": float(test_acc),
            "balanced_accuracy": float(test_bacc),
            "macro_f1": float(test_mf1),
            "macro_precision": float(test_prec_m),
            "macro_recall": float(test_rec_m),
            "weighted_precision": float(test_prec_w),
            "weighted_recall": float(test_rec_w),
            "weighted_f1": float(test_f1_w),
            "roc_auc": float(test_auc)
        },
        "confusion_matrix": cm.tolist()
    }

    with open(out_dir / "fixed_split_results.json", "w") as f:
        json.dump(results_json, f, indent=2)

    print(f"  [OK] Saved outputs into {out_dir}/")


if __name__ == "__main__":
    main()
