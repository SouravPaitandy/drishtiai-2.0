"""
tests/test_model.py
===================
Comprehensive Unit Tests for DrishtiEnhance V1.
Project : DrishtiAI2

Run from project root:
    python tests/test_model.py
"""

import sys
import time

import torch

# ---------------------------------------------------------------------------
# Make sure the project root is on the path so the import works from anywhere
# ---------------------------------------------------------------------------
sys.path.insert(0, ".")

from enhancement_net.models.enhancement.enhancement_net import DrishtiEnhance, count_parameters

# ---------------------------------------------------------------------------
# Test harness helpers
# ---------------------------------------------------------------------------

results: dict[str, bool] = {}

def _pass(name: str) -> None:
    results[name] = True
    print(f"  [PASS] {name}")

def _fail(name: str, reason: str) -> None:
    results[name] = False
    print(f"  [FAIL] {name} — {reason}")


# ---------------------------------------------------------------------------
# Shared fixture: single model instance, eval mode
# ---------------------------------------------------------------------------

model = DrishtiEnhance()
model.eval()

# ============================================================
# Test 1 — Output Shape
# ============================================================

def test_shape() -> None:
    """Output tensor must have identical shape to the input tensor."""
    x = torch.rand(1, 3, 640, 640)
    with torch.no_grad():
        y = model(x)

    if x.shape == y.shape:
        _pass("Shape")
    else:
        _fail("Shape", f"input {tuple(x.shape)} → output {tuple(y.shape)}")


# ============================================================
# Test 2 — Value Range  [0, 1]
# ============================================================

def test_value_range() -> None:
    """Every pixel in the output must satisfy 0 ≤ pixel ≤ 1."""
    x = torch.rand(1, 3, 640, 640)
    with torch.no_grad():
        y = model(x)

    if y.min().item() >= 0.0 and y.max().item() <= 1.0:
        _pass("Range")
    else:
        _fail(
            "Range",
            f"min={y.min().item():.6f}  max={y.max().item():.6f}"
        )


# ============================================================
# Test 3 — Gradient Flow
# ============================================================

def test_gradient_flow() -> None:
    """
    Every trainable parameter must receive a gradient after a backward pass.
    The model is temporarily set to train() mode so gradients are tracked.
    """
    model.train()
    x = torch.rand(1, 3, 640, 640, requires_grad=True)
    y = model(x)
    loss = y.mean()
    loss.backward()

    missing = [
        name
        for name, p in model.named_parameters()
        if p.requires_grad and p.grad is None
    ]

    model.eval()  # restore eval mode for remaining tests

    if not missing:
        _pass("Gradients")
    else:
        _fail("Gradients", f"No grad for: {missing}")


# ============================================================
# Test 4 — Parameter Count  (< 100 000)
# ============================================================

PARAM_LIMIT = 100_000

def test_parameter_count() -> None:
    """Total trainable parameters must stay below the lightweight threshold."""
    n = count_parameters(model)
    if n < PARAM_LIMIT:
        _pass("Parameters")
    else:
        _fail("Parameters", f"{n:,} ≥ limit {PARAM_LIMIT:,}")


# ============================================================
# Test 5 — CPU Forward Speed
# ============================================================

SPEED_RUNS = 100

def test_cpu_speed() -> None:
    """Measure average inference time over 100 forward passes and report FPS."""
    x = torch.rand(1, 3, 640, 640)

    # Warm-up pass (not counted)
    with torch.no_grad():
        _ = model(x)

    start = time.perf_counter()
    with torch.no_grad():
        for _ in range(SPEED_RUNS):
            _ = model(x)
    elapsed = time.perf_counter() - start

    avg_ms = (elapsed / SPEED_RUNS) * 1000
    fps = SPEED_RUNS / elapsed

    print(f"         Average inference time : {avg_ms:.2f} ms/image")
    print(f"         FPS estimate           : {fps:.1f}")
    _pass("Speed")


# ============================================================
# Test 6 — Parameter Memory (MB)
# ============================================================

def test_memory() -> None:
    """Report the memory footprint of all trainable parameters in MB."""
    total_bytes = sum(
        p.numel() * p.element_size()
        for p in model.parameters()
        if p.requires_grad
    )
    mb = total_bytes / (1024 ** 2)
    print(f"         Parameter memory       : {mb:.4f} MB")
    _pass("Memory")


# ============================================================
# Runner
# ============================================================

if __name__ == "__main__":
    SEPARATOR = "=" * 52

    print()
    print(SEPARATOR)
    print("  DrishtiEnhance V1 — Comprehensive Unit Tests")
    print(SEPARATOR)

    test_shape()
    test_value_range()
    test_gradient_flow()
    test_parameter_count()
    test_cpu_speed()
    test_memory()

    print(SEPARATOR)

    # ------------------------------------------------------------------
    # Final summary
    # ------------------------------------------------------------------
    labels = {
        "Shape":      "[PASS] Shape",
        "Range":      "[PASS] Range",
        "Gradients":  "[PASS] Gradients",
        "Parameters": "[PASS] Parameters",
        "Speed":      "[PASS] Speed",
        "Memory":     "[PASS] Memory",
    }

    all_passed = True
    for key, label in labels.items():
        status = results.get(key, False)
        print(f"  {label}" if status else f"  [FAIL] {key}")
        if not status:
            all_passed = False

    print(SEPARATOR)
    if all_passed:
        print("  ALL TESTS PASSED")
    else:
        print("  SOME TESTS FAILED")
    print(SEPARATOR)
    print()
