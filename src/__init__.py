"""Mechanistic interpretability pipeline for syntactic island effects in GPT-2."""

import os

# Prevent hf-xet hang on macOS when downloading Hugging Face models or datasets.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
