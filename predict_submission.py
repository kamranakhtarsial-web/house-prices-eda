"""Train an ensemble regression model on house_prediction.csv and generate Kaggle submission.csv."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNetCV, LassoCV, RidgeCV
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler, StandardScaler

BASE_DIR = Path(__file__).resolve().parent

NONE_FILL_COLS = [
    "PoolQC",
    "MiscFeature",
    "Alley",
    "Fence",
    "FireplaceQu",
    "GarageType",
    "GarageFinish",
    "GarageQual",
    "GarageCond",
    "BsmtQual",
    "BsmtCond",
    "BsmtExposure",
    "BsmtFinType1",
    "BsmtFinType2",
    "MasVnrType",
]

ZERO_FILL_COLS = [
    "GarageYrBlt",
    "GarageArea",
    "GarageCars",
    "BsmtFinSF1",
    "BsmtFinSF2",
    "BsmtUnfSF",
    "TotalBsmtSF",
    "BsmtFullBath",
    "BsmtHalfBath",
    "MasVnrArea",
]

QUALITY_MAP = {"None": 0, "Po": 1, "Fa": 2, "TA": 3, "Gd": 4, "Ex": 5}
ORDINAL_MAPS: dict[str, dict[str, int]] = {
    "ExterQual": QUALITY_MAP,
    "ExterCond": QUALITY_MAP,
    "BsmtQual": QUALITY_MAP,
    "BsmtCond": QUALITY_MAP,
    "HeatingQC": QUALITY_MAP,
    "KitchenQual": QUALITY_MAP,
    "FireplaceQu": QUALITY_MAP,
    "GarageQual": QUALITY_MAP,
    "GarageCond": QUALITY_MAP,
    "PoolQC": QUALITY_MAP,
    "BsmtExposure": {"None": 0, "No": 1, "Mn": 2, "Av": 3, "Gd": 4},
    "BsmtFinType1": {"None": 0, "Unf": 1, "LwQ": 2, "Rec": 3, "BLQ": 4, "ALQ": 5, "GLQ": 6},
    "BsmtFinType2": {"None": 0, "Unf": 1, "LwQ": 2, "Rec": 3, "BLQ": 4, "ALQ": 5, "GLQ": 6},
    "GarageFinish": {"None": 0, "Unf": 1, "RFn": 2, "Fin": 3},
    "Functional": {"Sal": 1, "Sev": 2, "Maj2": 3, "Maj1": 4, "Mod": 5, "Min2": 6, "Min1": 7, "Typ": 8},
    "LotShape": {"IR3": 1, "IR2": 2, "IR1": 3, "Reg": 4},
    "LandSlope": {"Sev": 1, "Mod": 2, "Gtl": 3},
    "PavedDrive": {"N": 0, "P": 1, "Y": 2},
    "CentralAir": {"N": 0, "Y": 1},
}


class AmesFeatureEngineer(BaseEstimator, TransformerMixin):
    """Domain-specific cleaning and feature engineering for the Ames Housing dataset."""

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> "AmesFeatureEngineer":
        self.lot_frontage_by_neigh_ = (
            X.groupby("Neighborhood")["LotFrontage"].median().to_dict()
            if "Neighborhood" in X.columns and "LotFrontage" in X.columns
            else {}
        )
        self.lot_frontage_global_ = (
            float(X["LotFrontage"].median()) if "LotFrontage" in X.columns else 0.0
        )
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        df = df.drop(columns=["Id", "SalePrice"], errors="ignore")

        for col in NONE_FILL_COLS:
            if col in df.columns:
                df[col] = df[col].fillna("None").astype(str)

        for col in ZERO_FILL_COLS:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

        if "LotFrontage" in df.columns:
            neigh_medians = df["Neighborhood"].map(self.lot_frontage_by_neigh_)
            df["LotFrontage"] = (
                pd.to_numeric(df["LotFrontage"], errors="coerce")
                .fillna(neigh_medians)
                .fillna(self.lot_frontage_global_)
            )

        if "MSSubClass" in df.columns:
            df["MSSubClass"] = df["MSSubClass"].astype(str)

        for col, mapping in ORDINAL_MAPS.items():
            if col in df.columns:
                df[col] = df[col].astype(str).map(mapping).fillna(0).astype(float)

        df["TotalSF"] = df["TotalBsmtSF"] + df["1stFlrSF"] + df["2ndFlrSF"]
        df["TotalBath"] = (
            df["FullBath"]
            + 0.5 * df["HalfBath"]
            + df["BsmtFullBath"]
            + 0.5 * df["BsmtHalfBath"]
        )
        df["TotalPorchSF"] = (
            df["OpenPorchSF"]
            + df["EnclosedPorch"]
            + df["3SsnPorch"]
            + df["ScreenPorch"]
            + df["WoodDeckSF"]
        )
        df["HouseAge"] = (df["YrSold"] - df["YearBuilt"]).clip(lower=0)
        df["RemodAge"] = (df["YrSold"] - df["YearRemodAdd"]).clip(lower=0)
        df["IsRemodeled"] = (df["YearRemodAdd"] != df["YearBuilt"]).astype(int)
        df["HasPool"] = (df["PoolArea"] > 0).astype(int)
        df["Has2ndFlr"] = (df["2ndFlrSF"] > 0).astype(int)
        df["HasGarage"] = (df["GarageArea"] > 0).astype(int)
        df["HasBsmt"] = (df["TotalBsmtSF"] > 0).astype(int)
        df["HasFireplace"] = (df["Fireplaces"] > 0).astype(int)
        df["QualAreaInteraction"] = df["OverallQual"] * df["GrLivArea"]

        # Reduce heavy skew on positive area/volume features while preserving 0s
        skew_cols = [
            "LotFrontage",
            "LotArea",
            "MasVnrArea",
            "BsmtFinSF1",
            "BsmtFinSF2",
            "BsmtUnfSF",
            "TotalBsmtSF",
            "1stFlrSF",
            "2ndFlrSF",
            "GrLivArea",
            "GarageArea",
            "WoodDeckSF",
            "OpenPorchSF",
            "EnclosedPorch",
            "3SsnPorch",
            "ScreenPorch",
            "PoolArea",
            "MiscVal",
            "TotalSF",
            "TotalPorchSF",
        ]
        for col in skew_cols:
            if col in df.columns:
                df[f"log1p_{col}"] = np.log1p(df[col].clip(lower=0))

        return df


def build_preprocessor(sample_df: pd.DataFrame) -> ColumnTransformer:
    """Create a ColumnTransformer for engineered numeric and categorical columns."""
    engineered = AmesFeatureEngineer().fit_transform(sample_df)
    num_cols = engineered.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = engineered.select_dtypes(exclude=[np.number]).columns.tolist()

    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="ignore",
                    min_frequency=3,
                    sparse_output=False,
                ),
            ),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, num_cols),
            ("cat", cat_pipe, cat_cols),
        ],
        remainder="drop",
    )


def build_models(sample_df: pd.DataFrame) -> dict[str, tuple[Pipeline, float]]:
    """Return weighted model pipelines for log1p(SalePrice)."""
    models: dict[str, tuple[Pipeline, float]] = {
        "ridge": (
            Pipeline(
                steps=[
                    ("fe", AmesFeatureEngineer()),
                    ("prep", build_preprocessor(sample_df)),
                    ("reg", RidgeCV(alphas=np.logspace(-1, 2.5, 40))),
                ]
            ),
            0.30,
        ),
        "lasso": (
            Pipeline(
                steps=[
                    ("fe", AmesFeatureEngineer()),
                    ("prep", build_preprocessor(sample_df)),
                    (
                        "reg",
                        LassoCV(
                            alphas=np.logspace(-4.0, -2.0, 25),
                            cv=5,
                            max_iter=30000,
                            tol=1e-3,
                            random_state=42,
                        ),
                    ),
                ]
            ),
            0.25,
        ),
        "elasticnet": (
            Pipeline(
                steps=[
                    ("fe", AmesFeatureEngineer()),
                    ("prep", build_preprocessor(sample_df)),
                    (
                        "reg",
                        ElasticNetCV(
                            l1_ratio=[0.2, 0.5, 0.8, 0.95],
                            alphas=np.logspace(-4.0, -2.0, 20),
                            cv=5,
                            max_iter=30000,
                            tol=1e-3,
                            random_state=42,
                        ),
                    ),
                ]
            ),
            0.15,
        ),
        "gbr": (
            Pipeline(
                steps=[
                    ("fe", AmesFeatureEngineer()),
                    ("prep", build_preprocessor(sample_df)),
                    (
                        "reg",
                        GradientBoostingRegressor(
                            n_estimators=500,
                            learning_rate=0.03,
                            max_depth=3,
                            max_features="sqrt",
                            min_samples_leaf=5,
                            subsample=0.8,
                            loss="huber",
                            random_state=42,
                        ),
                    ),
                ]
            ),
            0.20,
        ),
        "hgbr": (
            Pipeline(
                steps=[
                    ("fe", AmesFeatureEngineer()),
                    ("prep", build_preprocessor(sample_df)),
                    (
                        "reg",
                        HistGradientBoostingRegressor(
                            max_iter=500,
                            learning_rate=0.03,
                            max_leaf_nodes=20,
                            min_samples_leaf=10,
                            l2_regularization=1.0,
                            random_state=42,
                        ),
                    ),
                ]
            ),
            0.10,
        ),
    }
    return models


def clean_training_data(train_df: pd.DataFrame) -> pd.DataFrame:
    """Drop the two well-known Ames partial-sale GrLivArea outliers."""
    outlier_mask = (train_df["GrLivArea"] > 4000) & (train_df["SalePrice"] < 300000)
    return train_df.loc[~outlier_mask].reset_index(drop=True)


def evaluate_cv(train_df: pd.DataFrame, n_splits: int = 5) -> float:
    """Compute out-of-fold RMSLE (RMSE on log1p(SalePrice)) for the ensemble."""
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    y_log = np.log1p(train_df["SalePrice"].to_numpy())
    oof_blend = np.zeros(len(train_df), dtype=float)

    for fold, (tr_idx, va_idx) in enumerate(kf.split(train_df), start=1):
        tr_df = train_df.iloc[tr_idx]
        va_df = train_df.iloc[va_idx]
        y_tr = y_log[tr_idx]

        fold_pred = np.zeros(len(va_df), dtype=float)
        total_weight = 0.0
        for _, (pipe, weight) in build_models(tr_df).items():
            pipe.fit(tr_df, y_tr)
            fold_pred += weight * pipe.predict(va_df)
            total_weight += weight

        fold_pred /= total_weight
        oof_blend[va_idx] = fold_pred
        fold_score = root_mean_squared_error(y_log[va_idx], fold_pred)
        print(f"Fold {fold}/{n_splits} RMSLE: {fold_score:.5f}")

    overall_rmsle = root_mean_squared_error(y_log, oof_blend)
    print(f"Overall {n_splits}-Fold OOF RMSLE: {overall_rmsle:.5f}")
    return float(overall_rmsle)


def train_and_predict(train_df: pd.DataFrame, test_df: pd.DataFrame) -> pd.DataFrame:
    """Fit full-data ensemble on train_df and return Kaggle submission DataFrame."""
    y_log = np.log1p(train_df["SalePrice"].to_numpy())
    log_preds = np.zeros(len(test_df), dtype=float)
    total_weight = 0.0

    for name, (pipe, weight) in build_models(train_df).items():
        pipe.fit(train_df, y_log)
        log_preds += weight * pipe.predict(test_df)
        total_weight += weight
        print(f"Trained {name} (weight={weight:.2f})")

    log_preds /= total_weight
    sale_prices = np.clip(np.expm1(log_preds), a_min=1.0, a_max=None)

    submission = pd.DataFrame(
        {
            "Id": test_df["Id"].astype(int),
            "SalePrice": sale_prices,
        }
    )
    return submission


def validate_submission(sub: pd.DataFrame, expected_ids: pd.Series) -> None:
    """Validate Kaggle submission schema and values."""
    assert list(sub.columns) == ["Id", "SalePrice"], f"Unexpected columns: {sub.columns.tolist()}"
    assert len(sub) == len(expected_ids), f"Row count mismatch: {len(sub)} != {len(expected_ids)}"
    assert (sub["Id"].to_numpy() == expected_ids.to_numpy()).all(), "Id alignment mismatch"
    assert not sub["SalePrice"].isna().any(), "Submission contains NaN values"
    assert np.isfinite(sub["SalePrice"]).all(), "Submission contains non-finite values"
    assert (sub["SalePrice"] > 0).all(), "Submission contains non-positive SalePrice"


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Kaggle House Prices submission.csv")
    parser.add_argument("--train", type=Path, default=BASE_DIR / "house_prediction.csv")
    parser.add_argument("--test", type=Path, default=BASE_DIR / "test.csv")
    parser.add_argument("--output", type=Path, default=BASE_DIR / "submission.csv")
    parser.add_argument("--cv-only", action="store_true", help="Run 5-fold CV without requiring test.csv")
    args = parser.parse_args()

    raw_train = pd.read_csv(args.train)
    train_df = clean_training_data(raw_train)
    print(f"Loaded training data: {raw_train.shape} -> {train_df.shape} after outlier removal")

    evaluate_cv(train_df, n_splits=5)

    if args.cv_only:
        return

    if not args.test.exists():
        raise FileNotFoundError(
            f"Test file not found at '{args.test}'. Download test.csv from the Kaggle "
            "House Prices competition Data tab and re-run."
        )

    test_df = pd.read_csv(args.test)
    print(f"Loaded test data: {test_df.shape}")
    submission = train_and_predict(train_df, test_df)
    validate_submission(submission, test_df["Id"].astype(int))
    submission.to_csv(args.output, index=False)
    print(f"Saved valid Kaggle submission to '{args.output}' ({len(submission)} rows).")


if __name__ == "__main__":
    main()
