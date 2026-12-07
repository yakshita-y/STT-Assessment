
import torch
import torch.nn as nn


class SpeechRecognitionModel(nn.Module):

    def __init__(
        self,
        num_classes=29,
        hidden_size=128
    ):

        super().__init__()

        # -----------------------------------------
        # 1. CNN feature extractor
        # -----------------------------------------

        self.cnn = nn.Sequential(

            # Input: [B, 1, 80, T]
            nn.Conv2d(
                in_channels=1,
                out_channels=32,
                kernel_size=3,
                stride=2,
                padding=1
            ),

            nn.BatchNorm2d(32),
            nn.ReLU(),

            # Input frequency: 40
            nn.Conv2d(
                in_channels=32,
                out_channels=64,
                kernel_size=3,
                stride=2,
                padding=1
            ),

            nn.BatchNorm2d(64),
            nn.ReLU()
        )

        # -----------------------------------------
        # 2. Bidirectional LSTM
        # -----------------------------------------

        self.lstm = nn.LSTM(

            input_size=64 * 20,

            hidden_size=hidden_size,

            num_layers=2,

            batch_first=True,

            bidirectional=True,

            dropout=0.0
        )

        # -----------------------------------------
        # 3. Character classifier
        # -----------------------------------------

        self.classifier = nn.Linear(
            hidden_size * 2,
            num_classes
        )

    def forward(self, x, input_lengths):

        # CNN feature extraction
        x = self.cnn(x)

        # [B, C, F, T] -> [B, T, C, F]
        x = x.permute(0, 3, 1, 2)

        batch_size, time_steps, channels, freq_bins = x.shape

        # Combine CNN channels and frequency bins
        # [B, T, 64, 20] -> [B, T, 1280]
        x = x.reshape(
            batch_size,
            time_steps,
            channels * freq_bins
        )

        # Sequence modelling
        x, _ = self.lstm(x)

        # Character predictions
        logits = self.classifier(x)

        # CNN downsamples time dimension twice.
        # Each convolution produces ceil(input / 2).
        output_lengths = (input_lengths + 3) // 4

        return logits, output_lengths
