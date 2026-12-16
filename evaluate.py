"""
Evaluate trained models — metrics, confusion matrix, ROC curve.

Supports evaluating PhysioNet, FacialNet, or FusionNet independently.

Usage:
    python evaluate.py --model physio
    python evaluate.py --model facial
    python evaluate.py --model fusion
"""

import os, sys, argparse
import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
from utils import (set_seed, compute_metrics, plot_confusion_matrix,
                    plot_roc_curve, get_class_weights)
from data.physio_dataset import get_physio_dataloaders
from data.facial_dataset import get_facial_dataloaders
from models.physio_model import PhysioNet
from models.facial_model import FacialNet
from models.fusion_model import FusionNet
from models.registry import build_physio_model, normalize_model_name


def evaluate_physio(physio_model_name=None):
    """Evaluate physiological model on test set."""
    physio_model_name = normalize_model_name(physio_model_name or config.get_active_physio_model())
    print("\n" + "=" * 60)
    print(f"  EVALUATING Physiological Branch: {physio_model_name} (2-Class)")
    print("=" * 60)

    _, _, test_loader, n_survey = get_physio_dataloaders(binary_mode=True)
    device = config.DEVICE

    model, ckpt_path = build_physio_model(
        physio_model_name,
        num_classes=config.PHYSIO_NUM_CLASSES,
        num_physio_channels=len(config.PHYSIO_FEATURES),
        num_survey_features=n_survey if physio_model_name == "physionet_v1" else 0
    )
    model = model.to(device)

    if not os.path.exists(ckpt_path):
        print(f"  [ERROR] Checkpoint not found: {ckpt_path}")
        return

    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    model.eval()

    all_preds, all_labels, all_probs = [], [], []
    with torch.no_grad():
        for physio, survey, labels in tqdm(test_loader, desc=f"  Evaluating {physio_model_name}"):
            physio, survey, labels = physio.to(device), survey.to(device), labels.to(device)
            if physio_model_name == "physionet_v1":
                out = model(physio, survey)
            else:
                out = model(physio)
            probs = torch.softmax(out, dim=1)
            all_preds.extend(out.argmax(1).cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    all_preds, all_labels, all_probs = np.array(all_preds), np.array(all_labels), np.array(all_probs)
    class_names = ["Calm", "Stress"]

    out_prefix = "plots/physio" if physio_model_name == "physionet_v1" else f"results/physio_tcn/tcn_eval"
    if physio_model_name == "physionet_v2":
        out_prefix = "plots/physio_v2_eval"

    compute_metrics(all_labels, all_preds, config.PHYSIO_NUM_CLASSES, class_names,
                    f"{out_prefix}_evaluation_report.txt")
    plot_confusion_matrix(all_labels, all_preds, class_names, f"{physio_model_name} Confusion Matrix",
                          f"{out_prefix}_confusion_matrix.png")
    plot_roc_curve(all_labels, all_probs, config.PHYSIO_NUM_CLASSES, class_names, f"{physio_model_name} ROC Curve",
                   f"{out_prefix}_roc_curve.png")


def evaluate_facial():
    """Evaluate FacialNet on test set."""
    print("\n" + "=" * 60)
    print("  EVALUATING FacialNet (2-Class)")
    print("=" * 60)

    _, _, test_loader = get_facial_dataloaders()
    device = config.DEVICE

    model = FacialNet(config.FACIAL_NUM_CLASSES, pretrained=False).to(device)
    model.load_state_dict(torch.load(config.FACIAL_CHECKPOINT, map_location=device, weights_only=True))
    model.eval()

    all_preds, all_labels, all_probs = [], [], []
    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc="  Evaluating"):
            images, labels = images.to(device), labels.to(device)
            out = model(images)
            probs = torch.softmax(out, dim=1)
            all_preds.extend(out.argmax(1).cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    all_preds, all_labels, all_probs = np.array(all_preds), np.array(all_labels), np.array(all_probs)
    class_names = ["Non-Stress", "Stress"]

    compute_metrics(all_labels, all_preds, config.FACIAL_NUM_CLASSES, class_names,
                    os.path.join(config.PLOT_DIR, "facial_evaluation_report.txt"))
    plot_confusion_matrix(all_labels, all_preds, class_names, "FacialNet Confusion Matrix",
                          os.path.join(config.PLOT_DIR, "facial_confusion_matrix.png"))
    plot_roc_curve(all_labels, all_probs, config.FACIAL_NUM_CLASSES, class_names, "FacialNet ROC Curve",
                   os.path.join(config.PLOT_DIR, "facial_roc_curve.png"))
def evaluate_fusion(physio_model_name=None):
    """Evaluate FusionNet on test set with specified physiological backbone."""
    physio_model_name = normalize_model_name(physio_model_name or config.get_active_physio_model())
    print("\n" + "=" * 60)
    print(f"  EVALUATING FusionNet with Physio Branch: {physio_model_name} (Binary)")
    print("=" * 60)

    from train_fusion import FusionDataset

    physio_train, physio_val, physio_test, n_survey = get_physio_dataloaders(binary_mode=True)
    facial_train, facial_val, facial_test = get_facial_dataloaders()

    fusion_test_ds = FusionDataset(physio_test.dataset, facial_test.dataset)
    test_loader = torch.utils.data.DataLoader(
        fusion_test_ds, batch_size=config.FUSION_BATCH_SIZE, shuffle=False,
        num_workers=config.NUM_WORKERS, pin_memory=True)

    device = config.DEVICE

    physio_model, _ = build_physio_model(
        physio_model_name,
        num_classes=config.PHYSIO_NUM_CLASSES,
        num_physio_channels=len(config.PHYSIO_FEATURES),
        num_survey_features=n_survey if physio_model_name == "physionet_v1" else 0
    )

    fusion_ckpt = config.get_fusion_checkpoint(physio_model_name)
    if not os.path.exists(fusion_ckpt):
        print(f"  [ERROR] Fusion checkpoint not found: {fusion_ckpt}")
        print(f"  Please train FusionNet with --physio_model {physio_model_name} first!")
        return

    model = FusionNet(
        num_physio_channels=len(config.PHYSIO_FEATURES),
        num_survey_features=n_survey if physio_model_name == "physionet_v1" else 0,
        physio_classes=config.PHYSIO_NUM_CLASSES,
        facial_classes=config.FACIAL_NUM_CLASSES,
        fusion_classes=config.FUSION_NUM_CLASSES,
        freeze_submodels=False,
        physio_model=physio_model,
        pretrained_backbone=False,
    ).to(device)

    model.load_state_dict(torch.load(fusion_ckpt, map_location=device, weights_only=True))
    model.eval()

    all_preds, all_labels, all_probs = [], [], []
    with torch.no_grad():
        for physio, survey, facial, labels in tqdm(test_loader, desc=f"  Evaluating Fusion ({physio_model_name})"):
            physio, survey = physio.to(device), survey.to(device)
            facial, labels = facial.to(device), labels.to(device)
            out = model(physio, survey, facial)
            probs = torch.softmax(out, dim=1)
            all_preds.extend(out.argmax(1).cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    all_preds, all_labels, all_probs = np.array(all_preds), np.array(all_labels), np.array(all_probs)
    class_names = ["Not Stressed", "Stressed"]

    report_path = os.path.join(config.PLOT_DIR, f"fusion_{physio_model_name}_evaluation_report.txt") if physio_model_name != "physionet_v1" else os.path.join(config.PLOT_DIR, "fusion_evaluation_report.txt")
    cm_path = os.path.join(config.PLOT_DIR, f"fusion_{physio_model_name}_confusion_matrix.png") if physio_model_name != "physionet_v1" else os.path.join(config.PLOT_DIR, "fusion_confusion_matrix.png")
    roc_path = os.path.join(config.PLOT_DIR, f"fusion_{physio_model_name}_roc_curve.png") if physio_model_name != "physionet_v1" else os.path.join(config.PLOT_DIR, "fusion_roc_curve.png")

    compute_metrics(all_labels, all_preds, config.FUSION_NUM_CLASSES, class_names, report_path)
    plot_confusion_matrix(all_labels, all_preds, class_names, f"FusionNet ({physio_model_name}) Confusion Matrix", cm_path)
    plot_roc_curve(all_labels, all_probs, config.FUSION_NUM_CLASSES, class_names, f"FusionNet ({physio_model_name}) ROC Curve", roc_path)


def main():
    parser = argparse.ArgumentParser(description="Evaluate stress detection models")
    parser.add_argument("--model", type=str, required=True, choices=["physio", "facial", "fusion"],
                        help="Model to evaluate: physio, facial, or fusion")
    parser.add_argument("--physio_model", type=str, default=config.get_active_physio_model(),
                        help="Physiological backbone model (physionet_v1, physionet_v2, tcn)")
    args = parser.parse_args()

    set_seed(config.RANDOM_SEED)

    if args.model == "physio":
        evaluate_physio(args.physio_model)
    elif args.model == "facial":
        evaluate_facial()
    elif args.model == "fusion":
        evaluate_fusion(args.physio_model)


if __name__ == "__main__":
    main()
