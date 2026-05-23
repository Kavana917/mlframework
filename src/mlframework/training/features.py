from __future__ import annotations

import numpy as np
import pandas as pd

from mlframework.demographics import Demographics
from mlframework.profile import derive_profile_params

FEATURE_COLUMNS = [
    "age",
    "sex_encoded",
    "height_cm",
    "weight_kg",
    "bmi",
    "activity_encoded",
]

PROFILE_DERIVED_COLUMNS = [
    "strength_decay",
    "dynamic_velocity_factor",
]

FEATURE_COLUMNS_FULL = FEATURE_COLUMNS + PROFILE_DERIVED_COLUMNS

TARGET_COLUMNS = ["rom_target_deg", "SPEED", "STABILITY"]

ACTIVITY_ORDER = ("sedentary", "moderate", "active")
SEX_ENCODING = {"M": 0, "F": 1}


def feature_column_names(feature_set: str = "base") -> list[str]:
    if feature_set == "full":
        return list(FEATURE_COLUMNS_FULL)
    if feature_set == "base":
        return list(FEATURE_COLUMNS)
    raise ValueError(f"feature_set must be 'base' or 'full', got {feature_set!r}")


def _encode_sex(series: pd.Series) -> np.ndarray:
    return series.map(SEX_ENCODING).astype(float).to_numpy()


def _encode_activity(series: pd.Series) -> np.ndarray:
    mapping = {level: i for i, level in enumerate(ACTIVITY_ORDER)}
    return series.map(mapping).astype(float).to_numpy()


def _profile_columns_from_df(df: pd.DataFrame) -> np.ndarray:
    if "strength_decay" in df.columns and "dynamic_velocity_factor" in df.columns:
        return df[PROFILE_DERIVED_COLUMNS].astype(float).to_numpy()
    rows = []
    for _, row in df.iterrows():
        demo = Demographics(
            age=float(row["age"]),
            sex=str(row["sex"]),
            height_cm=float(row["height_cm"]),
            weight_kg=float(row["weight_kg"]),
            activity_level=str(row["activity_level"]),
        )
        prof = derive_profile_params(demo)
        rows.append([prof.strength_decay, prof.dynamic_velocity_factor])
    return np.array(rows, dtype=float)


def build_feature_matrix(
    df: pd.DataFrame, *, feature_set: str = "base"
) -> np.ndarray:
    """Build feature matrix; 'full' adds simulator-derived profile drivers."""
    encoded = pd.DataFrame(
        {
            "age": df["age"].astype(float),
            "sex_encoded": _encode_sex(df["sex"]),
            "height_cm": df["height_cm"].astype(float),
            "weight_kg": df["weight_kg"].astype(float),
            "bmi": df["bmi"].astype(float),
            "activity_encoded": _encode_activity(df["activity_level"]),
        }
    )
    base = encoded[FEATURE_COLUMNS].to_numpy(dtype=float)
    if feature_set == "base":
        return base
    if feature_set == "full":
        profile = _profile_columns_from_df(df)
        return np.hstack([base, profile])
    raise ValueError(f"Unknown feature_set: {feature_set}")


def build_target_matrix(df: pd.DataFrame) -> np.ndarray:
    return df[TARGET_COLUMNS].astype(float).to_numpy()


def encode_patient_dict(
    age: float,
    sex: str,
    height_cm: float,
    weight_kg: float,
    bmi: float,
    activity_level: str,
    *,
    feature_set: str = "base",
) -> np.ndarray:
    if sex not in SEX_ENCODING:
        raise ValueError(f"sex must be one of {list(SEX_ENCODING)}")
    if activity_level not in ACTIVITY_ORDER:
        raise ValueError(f"activity_level must be one of {ACTIVITY_ORDER}")

    base = np.array(
        [
            float(age),
            float(SEX_ENCODING[sex]),
            float(height_cm),
            float(weight_kg),
            float(bmi),
            float(ACTIVITY_ORDER.index(activity_level)),
        ],
        dtype=float,
    )
    if feature_set == "base":
        return base.reshape(1, -1)

    demo = Demographics(
        age=age,
        sex=sex,
        height_cm=height_cm,
        weight_kg=weight_kg,
        activity_level=activity_level,
    )
    prof = derive_profile_params(demo)
    full = np.append(
        base, [prof.strength_decay, prof.dynamic_velocity_factor]
    )
    return full.reshape(1, -1)
