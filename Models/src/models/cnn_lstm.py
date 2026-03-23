import torch
import torch.nn as nn
import torch.nn.functional as F

class MaxNormConstraint:
    def __init__(self, param: nn.Parameter, max_norm: float, dim: int = 0):
        self.param    = param
        self.max_norm = max_norm
        self.dim      = dim

    def __call__(self):
        with torch.no_grad():
            norms = self.param.norm(2, dim=self.dim, keepdim=True).clamp(min=1e-8)
            scale = (norms / self.max_norm).clamp(min=1.0)
            self.param.div_(scale)


class CNNLSTM(nn.Module):
    def __init__(
        self,
        n_classes: int = 4,
        n_channels: int = 22,
        n_timepoints: int = 256,
        sfreq: int = 128,
        F1: int = 32,
        F2: int = 64,
        lstm_hidden: int = 128,
        lstm_layers: int = 2,
        dropout_rate: float = 0.5,
    ):
        super().__init__()

        self.n_channels = n_channels
        self.n_timepoints = n_timepoints
        self.lstm_hidden = lstm_hidden

        temporal_kernel = sfreq // 2 
        padding = temporal_kernel // 2

        # -------------------------------------------------------------------
        # Stage 1: Temporal convolution
        # Kernel slides along time axis only.
        # temporal_kernel = sfreq // 2 (64 at 128 Hz) guarantees that the
        # filter covers at least one full cycle of the lowest frequency (2 Hz),
        # matching the EEGNet / CNN-GRU design convention.
        # track_running_stats=False: use per-batch stats at eval time —
        # correct for cross-subject evaluation where distribution shifts.
        # -------------------------------------------------------------------
        self.temporal_conv = nn.Sequential(
            nn.Conv2d(1, F1, kernel_size=(1, temporal_kernel), padding=(0, padding), bias=False),
            nn.BatchNorm2d(F1, track_running_stats=False),
            nn.ELU()
        )

        # -------------------------------------------------------------------
        # Stage 2: Depthwise spatial convolution
        # Kernel (n_channels, 1) collapses the electrode dimension.
        # groups=F1 means each temporal filter gets its own spatial filter
        # (depthwise — no cross-filter mixing yet).
        # Followed by pooling to reduce time from T -> T/4.
        # -------------------------------------------------------------------
        self.spatial_conv = nn.Sequential(
            nn.Conv2d(F1, F2, kernel_size=(n_channels, 1), groups=F1, bias=False),
            nn.BatchNorm2d(F2, track_running_stats=False),
            nn.ELU(),
            nn.AvgPool2d(kernel_size=(1, 4)),
            nn.Dropout(dropout_rate),
        )

        # -------------------------------------------------------------------
        # Stage 3: LSTM
        # Input: (batch, seq_len=T/4, input_size=F2).
        # At 128 Hz: T=256 -> seq_len=64 after pooling.
        # batch_first=True so input/output are (batch, seq, features)
        # dropout between LSTM layers when lstm_layers > 1
        # -------------------------------------------------------------------
        self.lstm = nn.LSTM(
            input_size=F2,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            dropout=dropout_rate if lstm_layers > 1 else 0.0
        )

        # -------------------------------------------------------------------
        # Classifier
        # -------------------------------------------------------------------
        self.classifier = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(lstm_hidden, n_classes),
        )

        self._dw_constraint = MaxNormConstraint(
            self.spatial_conv[0].weight, max_norm=1.0, dim=0
        )
        self._cls_constraint = MaxNormConstraint(
            self.classifier[1].weight, max_norm=0.25, dim=1
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, n_channels, n_timepoints) or (batch, 1, n_channels, n_timepoints)
        Returns:
            logits: (batch, n_classes)
        """
        if x.dim() == 3:
            x = x.unsqueeze(1)

        # CNN stages
        x = self.temporal_conv(x)   # (batch, F1, n_channels, T)
        x = self.spatial_conv(x)    # (batch, F2, 1, T/4)

        # Reshape for LSTM: (batch, F2, 1, T/4) → (batch, T/4, F2)
        x = x.squeeze(2)            # (batch, F2, T/4)
        x = x.permute(0, 2, 1)     # (batch, T/4, F2)

        # LSTM: mean-pool over all timesteps
        x, _ = self.lstm(x)
        x = x.mean(dim=1)

        return self.classifier(x)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def apply_constraints(self):
        self._dw_constraint()
        self._cls_constraint()

    def apply_max_norm_(self) -> None:
        self.apply_constraints()


# sanity check
if __name__ == "__main__":
    model = CNNLSTM(sfreq=128, n_timepoints=256)
    x = torch.randn(8, 22, 256)    # batch of 8, 128 Hz input
    out = model(x)
    print(f"Input:           {tuple(x.shape)}")
    print(f"Output:          {tuple(out.shape)}")
    print(f"Parameters:      {model.count_parameters():,}")
    print(f"Temporal kernel: {model.temporal_conv[0].kernel_size}")  # expect (1, 64)
    assert out.shape == (8, 4), "Unexpected output shape"
    assert model.temporal_conv[0].kernel_size == (1, 64), "Temporal kernel should be 64 at 128 Hz"
    print("CNN+LSTM (128 Hz alternative) sanity check passed")
