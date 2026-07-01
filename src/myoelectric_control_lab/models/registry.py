from __future__ import annotations

from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

from ..signal.features import EMGFeatureExtractor


def build_model_pipeline(
    model_name: str,
    sampling_rate_hz: int,
    feature_config: dict,
    random_seed: int,
) -> Pipeline:
    steps = [
        (
            "features",
            EMGFeatureExtractor(
                sampling_rate_hz=sampling_rate_hz,
                zero_crossing_threshold=feature_config.get(
                    "zero_crossing_threshold", 0.01
                ),
                slope_sign_threshold=feature_config.get("slope_sign_threshold", 0.01),
            ),
        ),
        ("imputer", SimpleImputer(strategy="median")),
    ]

    if model_name == "lda":
        steps.extend(
            [
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"),
                ),
            ]
        )
    elif model_name == "logistic_regression":
        steps.extend(
            [
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    LogisticRegression(
                        max_iter=1000,
                        class_weight="balanced",
                        random_state=random_seed,
                    ),
                ),
            ]
        )
    elif model_name == "random_forest":
        steps.append(
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=160,
                    min_samples_leaf=2,
                    class_weight="balanced_subsample",
                    n_jobs=-1,
                    random_state=random_seed,
                ),
            )
        )
    else:
        raise ValueError(f"Unknown model: {model_name}")

    return Pipeline(steps)

