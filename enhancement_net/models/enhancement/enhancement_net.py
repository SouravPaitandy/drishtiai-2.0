"""
DrishtiEnhance V1 - Lightweight Image Enhancement Network
==========================================================
Project  : DrishtiAI2 (successor to VisionClearAI / DrishtiAI)
Module   : enhancement_net.models.enhancement_net
Purpose  : A residual-learning CNN that enhances degraded images
           while preserving the original spatial dimensions.

Design Constraints
------------------
- No pooling          → spatial resolution is never reduced
- No upsampling       → no decoder / transpose-conv needed
- No BatchNorm        → safe for single-image / small-batch inference
- Only Conv2d + ReLU  → simple, portable, hardware-friendly
- Residual output     → network learns the *correction*, not the image
"""

import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def count_parameters(model: nn.Module) -> int:
    """Return the total number of trainable parameters in *model*."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
# Network
# ---------------------------------------------------------------------------

class DrishtiEnhance(nn.Module):
    """
    Lightweight residual image-enhancement network.

    Architecture (all Conv2d layers use kernel=3, padding=1 → same spatial size):

        Input  (B, 3, H, W)
            │
            ▼
        Conv(3 → 32) + ReLU      ← feature extraction
            │
            ▼
        Conv(32 → 32) + ReLU     ← feature refinement  #1
            │
            ▼
        Conv(32 → 32) + ReLU     ← feature refinement  #2
            │
            ▼
        Conv(32 → 32) + ReLU     ← feature refinement  #3
            │
            ▼
        Conv(32 → 3)             ← project back to RGB residual (no ReLU)
            │
            ▼  residual = above output
        output = clamp(input + residual, 0, 1)

    The network predicts a *residual correction map* in RGB space.
    Adding it back to the original input implements global residual learning,
    which is known to accelerate convergence and stabilise training.
    """

    def __init__(self) -> None:
        super().__init__()

        # ------------------------------------------------------------------
        # Feature-extraction block
        # Lifts the 3-channel RGB input into a 32-channel feature space.
        # padding=1 with kernel=3 keeps H and W unchanged (same-padding).
        # ------------------------------------------------------------------
        self.feat_extract = nn.Sequential(
            nn.Conv2d(in_channels=3, out_channels=32,
                      kernel_size=3, padding=1, bias=True),
            nn.ReLU(inplace=True),
        )

        # ------------------------------------------------------------------
        # Feature-refinement blocks
        # Three stacked Conv→ReLU pairs that deepen the representation
        # without changing spatial dimensions.
        # ------------------------------------------------------------------
        self.feat_refine = nn.Sequential(
            # Refinement layer 1
            nn.Conv2d(in_channels=32, out_channels=32,
                      kernel_size=3, padding=1, bias=True),
            nn.ReLU(inplace=True),

            # Refinement layer 2
            nn.Conv2d(in_channels=32, out_channels=32,
                      kernel_size=3, padding=1, bias=True),
            nn.ReLU(inplace=True),

            # Refinement layer 3
            nn.Conv2d(in_channels=32, out_channels=32,
                      kernel_size=3, padding=1, bias=True),
            nn.ReLU(inplace=True),
        )

        # ------------------------------------------------------------------
        # Projection block
        # Collapses 32 feature channels back to 3 (RGB) to produce the
        # residual correction map.  No ReLU here — the residual can be
        # positive (brighten) or negative (darken).
        # ------------------------------------------------------------------
        self.proj = nn.Conv2d(in_channels=32, out_channels=3,
                              kernel_size=3, padding=1, bias=True)

    # ----------------------------------------------------------------------
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : torch.Tensor
            Input image tensor, shape (B, 3, H, W), values in [0, 1].

        Returns
        -------
        torch.Tensor
            Enhanced image tensor, shape (B, 3, H, W), values clamped to [0, 1].
        """
        # Step 1: Extract shallow features from the raw RGB input
        features = self.feat_extract(x)          # (B, 32, H, W)

        # Step 2: Refine features through three deeper conv layers
        features = self.feat_refine(features)    # (B, 32, H, W)

        # Step 3: Project refined features to a 3-channel residual map
        residual = self.proj(features)           # (B,  3, H, W)

        # Step 4: Residual learning — add correction to the original input
        output = x + residual                    # (B,  3, H, W)

        # Step 5: Clamp pixel values to the valid [0, 1] range
        output = torch.clamp(output, min=0.0, max=1.0)

        return output


# ---------------------------------------------------------------------------
# Quick sanity-check
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # Create a random batch: 1 image, 3 channels, 640×640 pixels
    dummy_input = torch.rand(1, 3, 640, 640)

    # Instantiate the model (CPU for portability)
    model = DrishtiEnhance()
    model.eval()

    with torch.no_grad():
        output = model(dummy_input)

    total_params = count_parameters(model)

    print("=" * 50)
    print("  DrishtiEnhance V1 — Sanity Check")
    print("=" * 50)
    print(f"  Input  shape  : {tuple(dummy_input.shape)}")
    print(f"  Output shape  : {tuple(output.shape)}")
    print(f"  Parameters    : {total_params:,}")
    print(f"  Size match    : {dummy_input.shape == output.shape}")
    print("=" * 50)