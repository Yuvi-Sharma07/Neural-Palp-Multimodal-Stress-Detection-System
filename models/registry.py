"""
Switchable Model Registry for Physiological Stress Detection Models.

Provides unified factory functions to instantiate and retrieve checkpoint
paths for:
    - PhysioNet v1 ("physionet_v1" / "physio")
    - PhysioNet v2 ("physionet_v2" / "physio_v2")
    - PhysioTCN    ("tcn" / "physio_tcn")
"""

import os
import sys
from pathlib import Path
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import config
from models.physio_model import PhysioNet
from models.physio_model_v2 import PhysioNetV2
from models.physio_tcn import PhysioTCN

MODEL_REGISTRY = {
    "physionet_v1": {
        "class": PhysioNet,
        "default_checkpoint": os.path.join(config.CHECKPOINT_DIR, "physio_best.pth"),
        "description": "PhysioNet v1 (1D-CNN + BiLSTM + Survey concat)",
        "output_dim": 256,
        "requires_survey_default": True
    },
    "physionet_v2": {
        "class": PhysioNetV2,
        "default_checkpoint": os.path.join(config.CHECKPOINT_DIR, "physio_v2_best.pth"),
        "description": "PhysioNet v2 (Compact regularized 1D-CNN + 1-layer BiLSTM)",
        "output_dim": 128,
        "requires_survey_default": False
    },
    "tcn": {
        "class": PhysioTCN,
        "default_checkpoint": os.path.join(config.CHECKPOINT_DIR, "physio_tcn_best.pth"),
        "description": "PhysioTCN (Causal Dilated Residual Conv1D with Dual Pooling)",
        "output_dim": 256,
        "requires_survey_default": False
    }
}

# Alias mapping
ALIASES = {
    "physio": "physionet_v1",
    "v1": "physionet_v1",
    "physio_v1": "physionet_v1",
    "physionet": "physionet_v1",
    "v2": "physionet_v2",
    "physio_v2": "physionet_v2",
    "physio_tcn": "tcn",
    "tcn_model": "tcn"
}


def normalize_model_name(name):
    """Normalize model string or alias to canonical registry key."""
    if name is None:
        return "physionet_v1"
    key = str(name).strip().lower()
    return ALIASES.get(key, key)


def list_available_physio_models():
    """Returns list of canonical registered physio model names."""
    return list(MODEL_REGISTRY.keys())


def get_physio_checkpoint_path(name=None):
    """Get the standard checkpoint path for a given physio model."""
    name = normalize_model_name(name)
    if name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown physio model '{name}'. Available: {list_available_physio_models()}")
    return MODEL_REGISTRY[name]["default_checkpoint"]


def build_physio_model(name=None, num_classes=2, num_physio_channels=6, num_survey_features=None, **kwargs):
    """
    Build a physiological model and return (model, checkpoint_path).

    Args:
        name: Name of model ('physionet_v1', 'physionet_v2', 'tcn')
        num_classes: Number of classification targets (default 2)
        num_physio_channels: Input raw sensor channels (default 6)
        num_survey_features: Number of survey features (default based on model type)
        **kwargs: Additional model-specific kwargs

    Returns:
        (model, checkpoint_path)
    """
    canonical_name = normalize_model_name(name)
    if canonical_name not in MODEL_REGISTRY:
        raise ValueError(
            f"Unsupported physio model '{name}'. Available models: {list_available_physio_models()}"
        )

    info = MODEL_REGISTRY[canonical_name]
    ckpt_path = info["default_checkpoint"]

    if canonical_name == "physionet_v1":
        s_dim = config.SURVEY_FEATURE_DIM if num_survey_features is None else num_survey_features
        model = PhysioNet(
            num_physio_channels=num_physio_channels,
            num_survey_features=s_dim,
            num_classes=num_classes,
            dropout=kwargs.get("dropout", config.DROPOUT_RATE)
        )
    elif canonical_name == "physionet_v2":
        s_dim = 0 if num_survey_features is None else num_survey_features
        model = PhysioNetV2(
            num_physio_channels=num_physio_channels,
            num_survey_features=s_dim,
            num_classes=num_classes,
            dropout=kwargs.get("dropout", 0.5)
        )
    elif canonical_name == "tcn":
        s_dim = 0 if num_survey_features is None else num_survey_features
        model = PhysioTCN(
            num_physio_channels=num_physio_channels,
            num_classes=num_classes,
            num_channels=kwargs.get("num_channels", (32, 64, 128, 128)),
            kernel_size=kwargs.get("kernel_size", 3),
            dropout=kwargs.get("dropout", 0.3),
            num_survey_features=s_dim
        )

    return model, ckpt_path


if __name__ == "__main__":
    print("Available physiological models:", list_available_physio_models())
    for m_name in list_available_physio_models():
        m, ckpt = build_physio_model(m_name)
        params = sum(p.numel() for p in m.parameters())
        print(f"  [{m_name}] -> {m.__class__.__name__} ({params:,} params) | Checkpoint: {ckpt}")
