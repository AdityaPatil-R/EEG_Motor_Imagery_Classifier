import torch
import torch.nn as nn
import torch.nn.functional as F

# Attention pooling - learns to weight GRU timesteps by relevance
class TemporalAttentionPool(nn.Module):
    def __init__(self, hidden_dim: int, attn_dim: int = 48):
        super().__init__()
        self.project = nn.Linear(hidden_dim, attn_dim, bias=True)
        self.context = nn.Linear(attn_dim, 1, bias=False)

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        e = torch.tanh(self.project(h))    
        scores = self.context(e).squeeze(-1)  
        weights = F.softmax(scores, dim=-1) 
        context = torch.bmm(weights.unsqueeze(1), h).squeeze(1) 

        return context, weights

# CNN + GRU Hybrid
class CNNGRU(nn.Module):
    def __init__(
        self,
        n_classes: int = 4,
        n_channels: int = 22,
        n_timepoints: int = 256,
        sfreq: int = 128,
        F1: int = 8,
        D: int = 2,
        cnn_dropout: float = 0.4,
        gru_hidden: int = 48,
        gru_layers: int = 2,
        gru_dropout: float = 0.3,
        attn_dim: int = 48,
        fc_dropout: float = 0.5,
        bidirectional: bool = True,
    ):
        super().__init__()

        self.n_classes = n_classes
        self.n_channels = n_channels
        self.n_timepoints = n_timepoints
        self.gru_hidden = gru_hidden
        self.bidirectional = bidirectional

        F2 = F1 * D 

        # CNN Block 1: temporal + depthwise spatial filtering
        temporal_kernel = sfreq // 2 

        self.cnn_block1 = nn.Sequential(
            # Temporal convolution -- frequency-specific feature extraction
            nn.Conv2d(
                1, F1,
                kernel_size=(1, temporal_kernel),
                padding=(0, temporal_kernel // 2),
                bias=False,
            ),
            nn.BatchNorm2d(F1, track_running_stats = False),

            # Depthwise spatial convolution -- learns channel (electrode) mixing
            nn.Conv2d(
                F1, F2,
                kernel_size=(n_channels, 1),
                groups=F1,
                bias=False,
            ),
            nn.BatchNorm2d(F2, track_running_stats = False),
            nn.ELU(),
            nn.AvgPool2d(kernel_size=(1, 4)),
            nn.Dropout(cnn_dropout),
        )

        # CNN Block 2: separable convolution for refined features
        sep_kernel = sfreq // 8
        self.cnn_block2 = nn.Sequential(
            nn.Conv2d(
                F2, F2,
                kernel_size=(1, sep_kernel),
                padding=(0, sep_kernel // 2),
                groups=F2,
                bias=False,
            ),
            nn.Conv2d(F2, F2, kernel_size=(1, 1), bias=False),
            nn.BatchNorm2d(F2, track_running_stats = False),
            nn.ELU(),
            nn.AvgPool2d(kernel_size=(1, 8)), 
            nn.Dropout(cnn_dropout),
        )

        # Compute CNN output shape dynamically
        cnn_out_features, _ = self._cnn_output_shape()

        # Bidirectional GRU - temporal dynamics modelling
        self.gru = nn.GRU(
            input_size=cnn_out_features,
            hidden_size=gru_hidden,
            num_layers=gru_layers,
            batch_first=True,
            dropout=gru_dropout if gru_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )

        gru_out_dim = gru_hidden * (2 if bidirectional else 1)
        self.gru_norm = nn.LayerNorm(gru_out_dim)

        # Temporal attention pooling
        self.attention = TemporalAttentionPool(gru_out_dim, attn_dim)

        # Classifier head
        self.classifier = nn.Sequential(
            nn.Dropout(fc_dropout),
            nn.Linear(gru_out_dim, n_classes),
        )

    def _cnn_output_shape(self) -> tuple[int, int]:
        with torch.no_grad():
            dummy = torch.zeros(1, 1, self.n_channels, self.n_timepoints)
            out = self.cnn_block2(self.cnn_block1(dummy))
            _, C, H, T = out.shape
            features = C * H 

            return features, T

    # Forward
    def forward(
        self, x: torch.Tensor, return_attention: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if x.dim() == 3:
            x = x.unsqueeze(1)

        # CNN feature extraction
        x = self.cnn_block1(x)
        x = self.cnn_block2(x)

        B, C, H, T = x.shape
        x = x.permute(0, 3, 1, 2).reshape(B, T, C * H) 

        # GRU temporal modelling
        x, _ = self.gru(x) 
        x = self.gru_norm(x)

        # Attention pooling
        context, attn_weights = self.attention(x) 

        # Classification
        logits = self.classifier(context)

        if return_attention:
            return logits, attn_weights
        
        return logits

    # Utilities
    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def get_cnn_features(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 3:
            x = x.unsqueeze(1)

        x = self.cnn_block2(self.cnn_block1(x))
        B, C, H, T = x.shape

        return x.permute(0, 3, 1, 2).reshape(B, T, C * H)

# Sanity check
if __name__ == "__main__":
    print("CNN+GRU Hybrid Sanity Check")

    model = CNNGRU()
    x = torch.randn(8, 1, 22, model.n_timepoints)

    # Forward pass
    logits = model(x)
    print(f"Input shape:        {tuple(x.shape)}")
    print(f"Output shape:       {tuple(logits.shape)}")
    print(f"Trainable params:   {model.count_parameters():,}")
    assert logits.shape == (8, 4), f"Unexpected output shape: {logits.shape}"

    # Forward with attention weights
    logits2, attn_w = model(x, return_attention=True)
    print(f"Attention weights:  {tuple(attn_w.shape)}")
    assert attn_w.shape[0] == 8, "Attention batch mismatch"
    assert torch.allclose(attn_w.sum(dim=-1), torch.ones(8), atol=1e-5), (
        "Attention weights don't sum to 1"
    )

    # 3-D input convenience
    x_3d = torch.randn(4, 22, model.n_timepoints)
    logits3 = model(x_3d)
    assert logits3.shape == (4, 4), "3-D input handling failed"

    # CNN feature extraction probe
    feats = model.get_cnn_features(x)
    print(f"CNN features:       {tuple(feats.shape)}")

    print("All sanity checks passed")

    # Architecture summary
    print("\nLayer breakdown")
    for name, module in model.named_children():
        n_params = sum(p.numel() for p in module.parameters() if p.requires_grad)
        print(f"  {name:20s}  {n_params:>8,} params")