"""
Temporal Convolutional Network (TCN) for Physiological Signal Classification.

Processes 6-channel time-series biosensor data (EDA, BVP, Temperature,
Accelerometer X/Y/Z) using stacked dilated causal residual convolutions.

Architecture:
    Input: (B, 6, 200)
    Stack of 4 Causal Dilated Residual Blocks:
        Channels: 32 -> 64 -> 128 -> 128
        Dilations: 1, 2, 4, 8 (kernel_size=3)
        Each block: 2x [Dilated Conv1d -> Chomp1d -> BatchNorm1d -> ReLU -> Dropout(0.3)]
                    + 1x1 Conv residual projection when in_channels != out_channels
    Temporal Pooling: Concat(Global Mean Pool, Global Max Pool) -> (B, 256)
    Projection: Linear(256, 256) -> ReLU -> Dropout(0.5) -> 256-d embedding
    Classification Head: Linear(256, 2)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class Chomp1d(nn.Module):
    """
    Slices off the trailing padding timesteps to enforce temporal causality.
    Ensures output at timestep t depends strictly on input timesteps <= t.
    """
    def __init__(self, chomp_size):
        super(Chomp1d, self).__init__()
        self.chomp_size = chomp_size

    def forward(self, x):
        if self.chomp_size == 0:
            return x
        return x[:, :, :-self.chomp_size].contiguous()


class TemporalResidualBlock(nn.Module):
    """
    Causal Dilated Residual Block:
    2x [Dilated Conv1d -> Chomp1d -> BatchNorm1d -> ReLU -> Dropout]
    + 1x1 Residual Convolution if in_channels != out_channels.
    """
    def __init__(self, in_channels, out_channels, kernel_size=3, dilation=1, dropout=0.3):
        super(TemporalResidualBlock, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.dilation = dilation

        padding = (kernel_size - 1) * dilation

        # First convolutional branch
        self.conv1 = nn.Conv1d(
            in_channels, out_channels, kernel_size,
            stride=1, padding=padding, dilation=dilation
        )
        self.chomp1 = Chomp1d(padding)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.relu1 = nn.ReLU(inplace=True)
        self.dropout1 = nn.Dropout(dropout)

        # Second convolutional branch
        self.conv2 = nn.Conv1d(
            out_channels, out_channels, kernel_size,
            stride=1, padding=padding, dilation=dilation
        )
        self.chomp2 = Chomp1d(padding)
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.relu2 = nn.ReLU(inplace=True)
        self.dropout2 = nn.Dropout(dropout)

        # 1x1 Residual projection when channel dimensions mismatch
        if in_channels != out_channels:
            self.residual_conv = nn.Conv1d(in_channels, out_channels, kernel_size=1)
        else:
            self.residual_conv = None

        self.relu_out = nn.ReLU(inplace=True)

    def forward(self, x):
        # Residual shortcut
        residual = x if self.residual_conv is None else self.residual_conv(x)

        # Main branch
        out = self.conv1(x)
        out = self.chomp1(out)
        out = self.bn1(out)
        out = self.relu1(out)
        out = self.dropout1(out)

        out = self.conv2(out)
        out = self.chomp2(out)
        out = self.bn2(out)
        out = self.relu2(out)
        out = self.dropout2(out)

        return self.relu_out(out + residual)


class PhysioTCN(nn.Module):
    """
    Temporal Convolutional Network for 6-channel physiological time-series.
    """
    def __init__(
        self,
        num_physio_channels=6,
        num_classes=2,
        num_channels=(32, 64, 128, 128),
        kernel_size=3,
        dropout=0.3,
        num_survey_features=0
    ):
        super(PhysioTCN, self).__init__()
        self.num_physio_channels = num_physio_channels
        self.num_classes = num_classes
        self.num_channels = list(num_channels)
        self.kernel_size = kernel_size
        self.dropout = dropout
        self.num_survey_features = num_survey_features

        # Build causal dilated residual blocks
        layers = []
        dilations = [2**i for i in range(len(self.num_channels))]  # [1, 2, 4, 8]
        self.dilations = dilations

        for i, out_ch in enumerate(self.num_channels):
            in_ch = num_physio_channels if i == 0 else self.num_channels[i - 1]
            d = dilations[i]
            layers.append(
                TemporalResidualBlock(
                    in_channels=in_ch,
                    out_channels=out_ch,
                    kernel_size=kernel_size,
                    dilation=d,
                    dropout=dropout
                )
            )

        self.tcn_backbone = nn.Sequential(*layers)

        # Receptive field calculation:
        # Each block has 2 conv layers with (k-1)*d receptive field growth
        # RF = 1 + sum_i(2 * (kernel_size - 1) * dilation_i)
        self.receptive_field = 1 + sum(2 * (kernel_size - 1) * d for d in dilations)

        # Pooling: Concat(Global Mean, Global Max) -> 128 + 128 = 256
        last_channels = self.num_channels[-1]
        pooled_dim = last_channels * 2  # 256

        # Projection to 256-d embedding
        self.embedding_head = nn.Sequential(
            nn.Linear(pooled_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5)
        )
        self.feature_dim = 256

        # Classification Head (supports optional survey features if enabled)
        clf_dim = 256 + num_survey_features if num_survey_features > 0 else 256
        self.classifier = nn.Linear(clf_dim, num_classes)

    def compute_receptive_field(self):
        """Returns the receptive field of the network in timesteps."""
        return self.receptive_field

    def get_features(self, physio_input, survey_input=None):
        """
        Extract the 256-d feature embedding from physiological signals.
        Compatible with FusionNet interface.

        Args:
            physio_input: (batch, 6, window_size)
            survey_input: optional (batch, survey_dim) or None

        Returns:
            embedding: (batch, 256)
        """
        # Pass through causal dilated backbone: (B, 6, T) -> (B, 128, T)
        feat_map = self.tcn_backbone(physio_input)

        # Global average pool + global max pool across temporal dimension (dim=2)
        mean_pooled = feat_map.mean(dim=2)                     # (B, 128)
        max_pooled = feat_map.max(dim=2).values                # (B, 128)
        pooled = torch.cat([mean_pooled, max_pooled], dim=1)   # (B, 256)

        # 256-d latent embedding
        embedding = self.embedding_head(pooled)                # (B, 256)
        return embedding

    def extract_features(self, physio_input, survey_input=None):
        """Alias for extract_features to match PhysioNet and PhysioNetV2 conventions."""
        embed = self.get_features(physio_input, survey_input)
        if self.num_survey_features > 0 and survey_input is not None:
            return torch.cat([embed, survey_input], dim=1)
        return embed

    def forward(self, physio_input, survey_input=None):
        """
        Full forward pass: features -> classifier -> logits.

        Args:
            physio_input: (batch, 6, window_size)
            survey_input: optional (batch, survey_dim)

        Returns:
            logits: (batch, num_classes)
        """
        features = self.extract_features(physio_input, survey_input)
        logits = self.classifier(features)
        return logits


def get_model_summary(model=None):
    """Prints and returns parameter count and receptive field info."""
    if model is None:
        model = PhysioTCN()
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    rf = model.compute_receptive_field()
    summary = {
        "model_name": "PhysioTCN",
        "total_parameters": total_params,
        "trainable_parameters": trainable_params,
        "receptive_field_steps": rf,
        "dilations": model.dilations,
        "kernel_size": model.kernel_size,
        "channels": model.num_channels
    }
    return summary


if __name__ == "__main__":
    tcn = PhysioTCN()
    summary = get_model_summary(tcn)
    print("=" * 60)
    print("PHYSIO TCN MODEL SUMMARY")
    print("=" * 60)
    print(f"  Total Parameters:     {summary['total_parameters']:,}")
    print(f"  Trainable Parameters: {summary['trainable_parameters']:,}")
    print(f"  Receptive Field:      {summary['receptive_field_steps']} steps (approx. {summary['receptive_field_steps']/4.0:.2f} s at 4 Hz)")
    print(f"  Dilations:            {summary['dilations']}")
    print(f"  Channels:             {summary['channels']}")
    print("=" * 60)

    # Sanity check forward pass
    dummy_x = torch.randn(4, 6, 200)
    out = tcn(dummy_x)
    feats = tcn.get_features(dummy_x)
    print(f"Input:    {dummy_x.shape}")
    print(f"Features: {feats.shape}")
    print(f"Output:   {out.shape}")
    assert feats.shape == (4, 256), f"Features shape mismatch: {feats.shape}"
    assert out.shape == (4, 2), f"Output shape mismatch: {out.shape}"
    print("[OK] Sanity check passed successfully!")
