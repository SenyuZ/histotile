"""histotile — H&E histopathology tile classification.

A compact, reproducible package for classifying colorectal tissue tiles
(NCT-CRC-HE-100K) with a focus on the questions a computational-pathology
reviewer actually asks: does **stain normalisation** improve **cross-patient
generalisation**, and *where* does the model look (**Grad-CAM**)?

The ML engine (training engine, metrics, Grad-CAM, manifest-based splits) is
adapted from the author's ``solarsoil`` project so the portfolio reads as one
coherent codebase.
"""
from __future__ import annotations

__version__ = "0.1.0"
