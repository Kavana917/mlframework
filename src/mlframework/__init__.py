"""OpenSim shoulder synthetic data framework."""

from mlframework.demographics import Demographics, sample_demographics
from mlframework.profile import ProfileParams, derive_profile_params

__all__ = [
    "Demographics",
    "sample_demographics",
    "ProfileParams",
    "derive_profile_params",
]
