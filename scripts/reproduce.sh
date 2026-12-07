#!/usr/bin/env bash
set -euo pipefail
echo "[AnchorTS] Verifying mathematical invariants (g=0 fallback, 0.0 reverse gradient, monotone quantiles)..."
PYTHONPATH=. pytest -q scripts/test_invariants.py
echo "[AnchorTS] All invariants verified. See DATA_CARD.md for FreeTextEventBench & Time-MMD evaluation protocols."
