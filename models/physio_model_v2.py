"""
PhysioNet v2: Compact 1D-CNN + BiLSTM for Physiological Signal Classification.

Architecture improvements:
- Fewer CNN filters (16 -> 32 -> 64 instead of 32 -> 64 -> 128)
- 1-layer BiLSTM with 64 hidden units (128-dim temporal embedding)
- Optional survey feature integration (allows comparing with/without survey)
- Dropout = 0.5
- Significantly reduced capacity to prevent cross-subject overfitting
"""

import torch
import torch.nn as nn


class PhysioNetV2(nn.Module):
    """
    Compact 1D-CNN + BiLSTM architecture designed for subject-independent generalization.
    """

    def __init__(
        self,
        num_physio_channels=6,
        num_survey_features=0,  # 0 if survey features are excluded
        num_classes=2,
        dropout=0.5
    ):
        super(PhysioNetV2, self).__init__()

        self.num_survey_features = num_survey_features
        self.num_classes = num_classes

        # ── Compact 1D Convolutional Feature Extractor ──
        self.conv_block1 = nn.Sequential(
            nn.Conv1d(num_physio_channels, 16, kernel_size=7, padding=3),
            nn.BatchNorm1d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2),
            nn.Dropout(0.2),
        )
        self.conv_block2 = nn.Sequential(
            nn.Conv1d(16, 32, kernel_size=5, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2),
            nn.Dropout(0.2),
        )
        self.conv_block3 = nn.Sequential(
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2),
            nn.Dropout(0.2),
        )

        # ── 1-Layer BiLSTM (64 hidden -> 128 output) ──
        self.lstm = nn.LSTM(
            input_size=64,
            hidden_size=64,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )

        self.temporal_dim = 128  # 64 * 2 (bidirectional)
        total_feature_dim = self.temporal_dim + num_survey_features

        # ── Classifier Head ──
        self.classifier = nn.Sequential(
            nn.Linear(total_feature_dim, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes)
        )

    def extract_features(self, physio_input, survey_input=None):
        """
        Extract feature embeddings from physiological data (and optional survey).
        physio_input: (batch, 6, window_size)
        survey_input: (batch, survey_dim) or None
        """
        # CNN: (batch, 6, T) -> (batch, 64, T//8)
        x = self.conv_block1(physio_input)
        x = self.conv_block2(x)
        x = self.conv_block3(x)

        # Permute for LSTM: (batch, time, channels)
        x = x.permute(0, 2, 1)

        # BiLSTM
        lstm_out, (h_n, _) = self.lstm(x)
        # h_n shape: (2, batch, 64) -> forward and backward
        h_forward = h_n[0]
        h_backward = h_n[1]
        temporal_features = torch.cat([h_forward, h_backward], dim=1)  # (batch, 128)

        if self.num_survey_features > 0 and survey_input is not None:
            return torch.cat([temporal_features, survey_input], dim=1)
        return temporal_features

    def get_features(self, physio_input, survey_input=None):
        """Embedding method for downstream multimodal fusion."""
        return self.extract_features(physio_input, survey_input)

    def forward(self, physio_input, survey_input=None):
        features = self.extract_features(physio_input, survey_input)
        logits = self.classifier(features)
        return logits
