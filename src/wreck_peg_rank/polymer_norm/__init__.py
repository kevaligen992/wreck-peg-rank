"""Versioned PEG polymer and timber feature normalization with extreme-scale guards."""

from .contracts import FEATURE_ORDER, NormalizedTimberVector, PolymerNormProfile, PolymerNormReport
from .service import (
    build_epoch_norm_profile,
    fit_empirical_profile,
    load_epoch_profiles,
    normalize_batch,
    normalize_record,
    robust_scale_value,
)

__all__ = [
    "FEATURE_ORDER", "NormalizedTimberVector", "PolymerNormProfile", "PolymerNormReport",
    "build_epoch_norm_profile", "fit_empirical_profile", "load_epoch_profiles",
    "normalize_batch", "normalize_record", "robust_scale_value",
]
