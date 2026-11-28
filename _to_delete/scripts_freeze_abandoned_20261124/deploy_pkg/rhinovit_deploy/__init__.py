"""RhinoViT frozen release (2026-11-24): inference-only package. Training, fine-tuning and quantisation are not
provided and must not be performed on this release (see README_DEPLOY.md)."""
from .release import ROOT, inference_config, models_config, verify_checksums  # noqa: F401

__all__ = ["ROOT", "inference_config", "models_config", "verify_checksums"]
