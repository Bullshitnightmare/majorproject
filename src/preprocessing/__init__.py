"""Module 2: Medical-preserving chest X-ray preprocessing and visualization."""

from .pipeline import (
    PreprocessingConfig,
    ChestXrayPreprocessor,
    compare_denoisers,
    medical_train_augment,
    save_preprocessing_comparison,
)

__all__ = [
    "PreprocessingConfig",
    "ChestXrayPreprocessor",
    "compare_denoisers",
    "medical_train_augment",
    "save_preprocessing_comparison",
]
