"""
AI-Powered Customer Churn Prediction & Retention System

Models:
    1. Logistic Regression
    2. XGBoost
    3. LightGBM

Pipeline:
    Data Loading
        ↓
    Memory Optimization
        ↓
    Stratified Train / Validation / Test Split
        ↓
    Class Imbalance Handling
        ↓
    Logistic Regression
        ↓
    XGBoost
        ↓
    LightGBM
        ↓
    Model Comparison
        ↓
    Best Model Selection using PR-AUC
        ↓
    Threshold Analysis
        ↓
    Feature Importance
        ↓
    Save Production Artifacts

Run:
    python src/models/train.py
"""

# ============================================================
# IMPORTS
# ============================================================

import json
import sys
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    roc_curve,
    precision_recall_curve,
    classification_report,
)
from sklearn.preprocessing import StandardScaler

import xgboost as xgb

# ============================================================
# LIGHTGBM IMPORT
# ============================================================

try:
    import lightgbm as lgb

    LIGHTGBM_INSTALLED = True

except ImportError:

    LIGHTGBM_INSTALLED = False

    print("[warning] LightGBM is not installed.")
    print("[warning] Install using:")
    print("          pip install lightgbm")


# ============================================================
# PROJECT IMPORTS
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(ROOT))

from src.validation.validate_data import (
    load_data,
    detect_target,
    DATA_PATH,
)

from src.features.optimize_memory import optimize_dtypes


# ============================================================
# CONFIGURATION
# ============================================================

MODELS_DIR = ROOT / "models"

MODELS_DIR.mkdir(
    exist_ok=True
)

RANDOM_STATE = 42

TEST_SIZE = 0.20

VALIDATION_SIZE = 0.15

# ------------------------------------------------------------
# IMPORTANT:
# Dataset contains approximately 1 million rows.
#
# LightGBM on Windows was producing:
#
# OSError:
# exception: access violation reading ...
#
# Therefore LightGBM uses a stratified sample.
# ------------------------------------------------------------

LIGHTGBM_MAX_ROWS = 150_000

# Thresholds for business analysis

THRESHOLDS = [
    0.30,
    0.40,
    0.50,
    0.60,
    0.70,
]


# ============================================================
# WARNING CONFIGURATION
# ============================================================

warnings.filterwarnings(
    "ignore",
    category=UserWarning,
)

warnings.filterwarnings(
    "ignore",
    category=FutureWarning,
)


# ============================================================
# METRICS FUNCTION
# ============================================================

def compute_metrics(
    y_true,
    y_pred,
    y_proba,
):

    return {

        "precision": round(
            float(
                precision_score(
                    y_true,
                    y_pred,
                    zero_division=0,
                )
            ),
            4,
        ),

        "recall": round(
            float(
                recall_score(
                    y_true,
                    y_pred,
                    zero_division=0,
                )
            ),
            4,
        ),

        "f1": round(
            float(
                f1_score(
                    y_true,
                    y_pred,
                    zero_division=0,
                )
            ),
            4,
        ),

        "roc_auc": round(
            float(
                roc_auc_score(
                    y_true,
                    y_proba,
                )
            ),
            4,
        ),

        "pr_auc": round(
            float(
                average_precision_score(
                    y_true,
                    y_proba,
                )
            ),
            4,
        ),
    }


# ============================================================
# SAFE NUMPY CONVERSION
# ============================================================

def safe_float32_array(data):

    """
    Convert data to contiguous float32 NumPy array.

    This reduces memory usage and avoids some Windows
    native-library memory problems.
    """

    if isinstance(
        data,
        pd.DataFrame,
    ):

        array = data.to_numpy(
            dtype=np.float32,
            copy=True,
        )

    else:

        array = np.asarray(
            data,
            dtype=np.float32,
        )

    array = np.ascontiguousarray(
        array,
        dtype=np.float32,
    )

    return array


def safe_int32_array(data):

    """
    Convert labels to contiguous int32 NumPy array.
    """

    array = np.asarray(
        data,
        dtype=np.int32,
    )

    array = np.ascontiguousarray(
        array,
        dtype=np.int32,
    )

    return array


# ============================================================
# LIGHTGBM STRATIFIED SAMPLE
# ============================================================

def create_lightgbm_sample(
    X,
    y,
    max_rows=150_000,
    random_state=42,
):

    total_rows = len(X)

    # If dataset is already small,
    # use everything.

    if total_rows <= max_rows:

        print(
            f"[lightgbm] Using all "
            f"{total_rows:,} training rows."
        )

        return X, y

    print(
        f"[lightgbm] Full training rows: "
        f"{total_rows:,}"
    )

    print(
        f"[lightgbm] Creating stratified sample: "
        f"{max_rows:,}"
    )

    X_sample, _, y_sample, _ = train_test_split(

        X,
        y,

        train_size=max_rows,

        random_state=random_state,

        stratify=y,
    )

    return (
        X_sample,
        y_sample,
    )


# ============================================================
# MAIN
# ============================================================

def main():

    total_start = time.time()

    timings = {}

    print("\n")
    print("=" * 70)
    print(
        "AI-POWERED CUSTOMER CHURN PREDICTION"
    )
    print("=" * 70)


    # ========================================================
    # PHASE 1: LOAD DATA
    # ========================================================

    print("\n")
    print("=" * 70)
    print("PHASE 1: DATA LOADING")
    print("=" * 70)

    t0 = time.time()

    df = load_data(
        DATA_PATH
    )

    target = detect_target(
        df
    )

    print(
        f"[data] Dataset shape: "
        f"{df.shape}"
    )

    print(
        f"[data] Target column: "
        f"{target}"
    )

    df = optimize_dtypes(
        df,
        target,
    )

    timings[
        "load_and_optimize_s"
    ] = round(
        time.time() - t0,
        2,
    )


    # ========================================================
    # FEATURES / TARGET
    # ========================================================

    feature_cols = [
        column
        for column in df.columns
        if column != target
    ]

    X = df[
        feature_cols
    ]

    y = df[
        target
    ].astype(
        np.int32
    )

    print(
        f"[data] Number of records: "
        f"{len(df):,}"
    )

    print(
        f"[data] Number of features: "
        f"{len(feature_cols)}"
    )

    print(
        "[data] Target distribution:"
    )

    print(
        y.value_counts().to_dict()
    )


    # ========================================================
    # PHASE 4:
    # TRAIN / VALIDATION / TEST SPLIT
    # ========================================================

    print("\n")
    print("=" * 70)
    print(
        "PHASE 4: TRAIN / VALIDATION / TEST SPLIT"
    )
    print("=" * 70)

    t0 = time.time()

    X_train_full, X_test, y_train_full, y_test = train_test_split(

        X,
        y,

        test_size=TEST_SIZE,

        random_state=RANDOM_STATE,

        stratify=y,
    )

    X_train, X_val, y_train, y_val = train_test_split(

        X_train_full,
        y_train_full,

        test_size=VALIDATION_SIZE,

        random_state=RANDOM_STATE,

        stratify=y_train_full,
    )

    timings[
        "split_s"
    ] = round(
        time.time() - t0,
        2,
    )

    print(
        f"[split] Train      : "
        f"{len(X_train):,}"
    )

    print(
        f"[split] Validation : "
        f"{len(X_val):,}"
    )

    print(
        f"[split] Test       : "
        f"{len(X_test):,}"
    )


    # ========================================================
    # PHASE 5:
    # CLASS IMBALANCE
    # ========================================================

    print("\n")
    print("=" * 70)
    print(
        "PHASE 5: CLASS IMBALANCE"
    )
    print("=" * 70)

    class_counts = (
        y_train
        .value_counts()
        .sort_index()
    )

    negative_count = int(
        class_counts.get(
            0,
            0,
        )
    )

    positive_count = int(
        class_counts.get(
            1,
            0,
        )
    )

    if positive_count == 0:

        raise ValueError(
            "Target contains no positive class."
        )

    scale_pos_weight = (
        negative_count /
        positive_count
    )

    imbalance_ratio = (
        negative_count /
        positive_count
    )

    print(
        f"[imbalance] Class 0: "
        f"{negative_count:,}"
    )

    print(
        f"[imbalance] Class 1: "
        f"{positive_count:,}"
    )

    print(
        f"[imbalance] Ratio: "
        f"{imbalance_ratio:.2f}"
    )

    print(
        f"[imbalance] scale_pos_weight: "
        f"{scale_pos_weight:.2f}"
    )


    # ========================================================
    # MODEL 1:
    # LOGISTIC REGRESSION
    # ========================================================

    print("\n")
    print("=" * 70)
    print(
        "MODEL 1: LOGISTIC REGRESSION"
    )
    print("=" * 70)

    t0 = time.time()

    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(
        X_train
    )

    X_val_scaled = scaler.transform(
        X_val
    )

    X_test_scaled = scaler.transform(
        X_test
    )

    logreg_model = LogisticRegression(

        max_iter=1000,

        class_weight="balanced",

        random_state=RANDOM_STATE,

        n_jobs=-1,
    )

    logreg_model.fit(

        X_train_scaled,

        y_train,
    )

    timings[
        "logreg_train_s"
    ] = round(
        time.time() - t0,
        2,
    )

    logreg_test_proba = (
        logreg_model
        .predict_proba(
            X_test_scaled
        )[:, 1]
    )

    logreg_test_pred = (
        logreg_test_proba >= 0.50
    ).astype(
        np.int32
    )

    logreg_metrics = compute_metrics(

        y_test,

        logreg_test_pred,

        logreg_test_proba,
    )

    print(
        "[logreg] Test metrics:"
    )

    print(
        json.dumps(
            logreg_metrics,
            indent=2,
        )
    )


    # ========================================================
    # MODEL 2:
    # XGBOOST
    # ========================================================

    print("\n")
    print("=" * 70)
    print(
        "MODEL 2: XGBOOST"
    )
    print("=" * 70)

    t0 = time.time()

    xgb_model = xgb.XGBClassifier(

        objective="binary:logistic",

        n_estimators=300,

        max_depth=6,

        learning_rate=0.08,

        subsample=0.8,

        colsample_bytree=0.8,

        scale_pos_weight=scale_pos_weight,

        tree_method="hist",

        eval_metric="aucpr",

        random_state=RANDOM_STATE,

        n_jobs=-1,

        early_stopping_rounds=20,
    )

    xgb_model.fit(

        X_train,

        y_train,

        eval_set=[
            (
                X_val,
                y_val,
            )
        ],

        verbose=False,
    )

    timings[
        "xgboost_train_s"
    ] = round(
        time.time() - t0,
        2,
    )

    print(
        f"[xgboost] Best iteration: "
        f"{xgb_model.best_iteration}"
    )

    xgb_test_proba = (
        xgb_model
        .predict_proba(
            X_test
        )[:, 1]
    )

    xgb_test_pred = (
        xgb_test_proba >= 0.50
    ).astype(
        np.int32
    )

    xgb_metrics = compute_metrics(

        y_test,

        xgb_test_pred,

        xgb_test_proba,
    )

    print(
        "[xgboost] Test metrics:"
    )

    print(
        json.dumps(
            xgb_metrics,
            indent=2,
        )
    )


    # ========================================================
    # MODEL 3:
    # LIGHTGBM
    # ========================================================

    print("\n")
    print("=" * 70)
    print(
        "MODEL 3: LIGHTGBM"
    )
    print("=" * 70)

    lightgbm_success = False

    lgb_model = None

    lgb_metrics = None

    lgb_test_proba = None

    lgb_test_pred = None

    if not LIGHTGBM_INSTALLED:

        print(
            "[lightgbm] LightGBM not installed."
        )

    else:

        try:

            print(
                "[lightgbm] Preparing memory-safe data..."
            )

            # ------------------------------------------------
            # Stratified sample
            # ------------------------------------------------

            X_lgb_train_df, y_lgb_train_series = (
                create_lightgbm_sample(

                    X_train,

                    y_train,

                    max_rows=LIGHTGBM_MAX_ROWS,

                    random_state=RANDOM_STATE,
                )
            )

            # ------------------------------------------------
            # Convert everything to safe contiguous arrays
            # ------------------------------------------------

            X_lgb_train = safe_float32_array(
                X_lgb_train_df
            )

            X_lgb_val = safe_float32_array(
                X_val
            )

            X_lgb_test = safe_float32_array(
                X_test
            )

            y_lgb_train = safe_int32_array(
                y_lgb_train_series
            )

            y_lgb_val = safe_int32_array(
                y_val
            )

            y_lgb_test = safe_int32_array(
                y_test
            )

            print(
                f"[lightgbm] Train shape: "
                f"{X_lgb_train.shape}"
            )

            print(
                f"[lightgbm] Validation shape: "
                f"{X_lgb_val.shape}"
            )

            print(
                f"[lightgbm] Test shape: "
                f"{X_lgb_test.shape}"
            )

            print(
                f"[lightgbm] X dtype: "
                f"{X_lgb_train.dtype}"
            )

            print(
                f"[lightgbm] y dtype: "
                f"{y_lgb_train.dtype}"
            )

            print(
                f"[lightgbm] Classes: "
                f"{np.unique(y_lgb_train)}"
            )

            # ------------------------------------------------
            # Validate arrays
            # ------------------------------------------------

            if not np.isfinite(
                X_lgb_train
            ).all():

                raise ValueError(
                    "LightGBM training data contains "
                    "NaN or infinity."
                )

            if not np.isfinite(
                X_lgb_val
            ).all():

                raise ValueError(
                    "LightGBM validation data contains "
                    "NaN or infinity."
                )

            if not np.isfinite(
                X_lgb_test
            ).all():

                raise ValueError(
                    "LightGBM test data contains "
                    "NaN or infinity."
                )

            print(
                "[lightgbm] Arrays validated successfully."
            )

            # ------------------------------------------------
            # LightGBM model
            #
            # IMPORTANT:
            # No eval_set is used here.
            #
            # This avoids the native Windows access /
            # evaluation issue encountered earlier.
            # ------------------------------------------------

            print(
                "[lightgbm] CPU mode + single thread..."
            )

            t0 = time.time()

            lgb_model = lgb.LGBMClassifier(

                objective="binary",

                n_estimators=150,

                learning_rate=0.05,

                num_leaves=31,

                max_depth=6,

                min_child_samples=50,

                subsample=0.8,

                colsample_bytree=0.8,

                scale_pos_weight=scale_pos_weight,

                max_bin=63,

                random_state=RANDOM_STATE,

                n_jobs=1,

                device_type="cpu",

                verbosity=-1,
            )

            print(
                "[lightgbm] Starting training..."
            )

            # ------------------------------------------------
            # TRAIN
            # ------------------------------------------------

            lgb_model.fit(

                X_lgb_train,

                y_lgb_train,
            )

            timings[
                "lightgbm_train_s"
            ] = round(
                time.time() - t0,
                2,
            )

            print(
                "[lightgbm] Training completed."
            )

            print(
                f"[lightgbm] Training time: "
                f"{timings['lightgbm_train_s']} seconds"
            )

            # ------------------------------------------------
            # TEST PREDICTIONS
            # ------------------------------------------------

            lgb_test_proba = (
                lgb_model
                .predict_proba(
                    X_lgb_test
                )[:, 1]
            )

            lgb_test_pred = (
                lgb_test_proba >= 0.50
            ).astype(
                np.int32
            )

            lgb_metrics = compute_metrics(

                y_lgb_test,

                lgb_test_pred,

                lgb_test_proba,
            )

            print(
                "[lightgbm] Test metrics:"
            )

            print(
                json.dumps(
                    lgb_metrics,
                    indent=2,
                )
            )

            lightgbm_success = True

            print(
                "[lightgbm] SUCCESS."
            )

        except Exception as exc:

            lightgbm_success = False

            print("\n")
            print(
                "=" * 70
            )

            print(
                "[lightgbm] WARNING"
            )

            print(
                "=" * 70
            )

            print(
                f"[lightgbm] "
                f"{type(exc).__name__}: {exc}"
            )

            print(
                "[lightgbm] "
                "Continuing with the other models."
            )

            lgb_model = None

            lgb_metrics = None

            lgb_test_proba = None

            lgb_test_pred = None


    # ========================================================
    # MODEL COMPARISON
    # ========================================================

    print("\n")
    print("=" * 70)
    print(
        "MODEL COMPARISON"
    )
    print("=" * 70)

    comparison_rows = [

        {
            "model": "Logistic Regression",
            **logreg_metrics,
        },

        {
            "model": "XGBoost",
            **xgb_metrics,
        },
    ]

    # Add LightGBM only if training succeeded

    if lightgbm_success:

        comparison_rows.append(

            {
                "model": "LightGBM",
                **lgb_metrics,
            }
        )

    comparison = pd.DataFrame(
        comparison_rows
    )

    # Best model first

    comparison = (
        comparison
        .sort_values(
            "pr_auc",
            ascending=False,
        )
        .reset_index(
            drop=True
        )
    )

    print()

    print(
        comparison.to_string(
            index=False
        )
    )

    # Save comparison

    comparison.to_csv(

        MODELS_DIR /
        "model_comparison.csv",

        index=False,
    )

    print(
        "\n[saved] model_comparison.csv"
    )


    # ========================================================
    # FINAL MODEL SELECTION
    # ========================================================

    print("\n")
    print("=" * 70)
    print(
        "FINAL MODEL SELECTION"
    )
    print("=" * 70)

    candidate_models = {

        "Logistic Regression": {

            "model": logreg_model,

            "metrics": logreg_metrics,

            "proba": logreg_test_proba,
        },

        "XGBoost": {

            "model": xgb_model,

            "metrics": xgb_metrics,

            "proba": xgb_test_proba,
        },
    }

    if lightgbm_success:

        candidate_models[
            "LightGBM"
        ] = {

            "model": lgb_model,

            "metrics": lgb_metrics,

            "proba": lgb_test_proba,
        }

    # --------------------------------------------------------
    # Select model using PR-AUC
    # --------------------------------------------------------

    final_model_name = max(

        candidate_models.keys(),

        key=lambda name:
        candidate_models[
            name
        ][
            "metrics"
        ][
            "pr_auc"
        ],
    )

    final_model = candidate_models[
        final_model_name
    ][
        "model"
    ]

    final_metrics = candidate_models[
        final_model_name
    ][
        "metrics"
    ]

    final_proba_test = candidate_models[
        final_model_name
    ][
        "proba"
    ]

    print(
        f"[selection] FINAL MODEL: "
        f"{final_model_name}"
    )

    print(
        f"[selection] PR-AUC: "
        f"{final_metrics['pr_auc']}"
    )

    print(
        f"[selection] ROC-AUC: "
        f"{final_metrics['roc_auc']}"
    )


    # ========================================================
    # THRESHOLD ANALYSIS
    # ========================================================

    print("\n")
    print("=" * 70)
    print(
        "THRESHOLD ANALYSIS"
    )
    print("=" * 70)

    # --------------------------------------------------------
    # Validation probabilities
    # --------------------------------------------------------

    if final_model_name == "Logistic Regression":

        val_proba = (
            logreg_model
            .predict_proba(
                X_val_scaled
            )[:, 1]
        )

    elif final_model_name == "XGBoost":

        val_proba = (
            xgb_model
            .predict_proba(
                X_val
            )[:, 1]
        )

    else:

        X_val_lgb = safe_float32_array(
            X_val
        )

        val_proba = (
            lgb_model
            .predict_proba(
                X_val_lgb
            )[:, 1]
        )


    threshold_rows = []

    for threshold in THRESHOLDS:

        prediction = (
            val_proba >= threshold
        ).astype(
            np.int32
        )

        threshold_rows.append(

            {
                "threshold": threshold,

                "precision": round(
                    float(
                        precision_score(
                            y_val,
                            prediction,
                            zero_division=0,
                        )
                    ),
                    4,
                ),

                "recall": round(
                    float(
                        recall_score(
                            y_val,
                            prediction,
                            zero_division=0,
                        )
                    ),
                    4,
                ),

                "f1": round(
                    float(
                        f1_score(
                            y_val,
                            prediction,
                            zero_division=0,
                        )
                    ),
                    4,
                ),

                "n_flagged": int(
                    prediction.sum()
                ),
            }
        )


    threshold_df = pd.DataFrame(
        threshold_rows
    )

    print()

    print(
        threshold_df.to_string(
            index=False
        )
    )

    threshold_df.to_csv(

        MODELS_DIR /
        "threshold_analysis.csv",

        index=False,
    )


    # ========================================================
    # BUSINESS THRESHOLD
    # ========================================================

    best_threshold_row = (

        threshold_df
        .sort_values(
            [
                "f1",
                "recall",
            ],
            ascending=False,
        )
        .iloc[0]
    )

    business_threshold = float(

        best_threshold_row[
            "threshold"
        ]
    )

    print(
        f"\n[threshold] "
        f"Selected threshold: "
        f"{business_threshold}"
    )


    # ========================================================
    # FINAL TEST PREDICTIONS
    # ========================================================

    final_test_pred = (

        final_proba_test >=
        business_threshold

    ).astype(
        np.int32
    )


    # ========================================================
    # CONFUSION MATRIX
    # ========================================================

    cm = confusion_matrix(

        y_test,

        final_test_pred,
    )


    # ========================================================
    # ROC CURVE
    # ========================================================

    fpr, tpr, roc_thresholds = roc_curve(

        y_test,

        final_proba_test,
    )


    # ========================================================
    # PRECISION RECALL CURVE
    # ========================================================

    (
        precision_curve_values,
        recall_curve_values,
        pr_thresholds,
    ) = precision_recall_curve(

        y_test,

        final_proba_test,
    )


    # ========================================================
    # CLASSIFICATION REPORT
    # ========================================================

    report_txt = classification_report(

        y_test,

        final_test_pred,

        zero_division=0,
    )


    # ========================================================
    # SAVE CURVE DATA
    # ========================================================

    np.savez(

        MODELS_DIR /
        "curve_data.npz",

        fpr=fpr,

        tpr=tpr,

        precision_curve=
        precision_curve_values,

        recall_curve=
        recall_curve_values,

        confusion_matrix=cm,
    )


    # ========================================================
    # SAVE CLASSIFICATION REPORT
    # ========================================================

    with open(

        MODELS_DIR /
        "classification_report.txt",

        "w",

        encoding="utf-8",

    ) as file:

        file.write(

            f"Final model: "
            f"{final_model_name}\n\n"
        )

        file.write(
            report_txt
        )


    # ========================================================
    # FEATURE IMPORTANCE
    # ========================================================

    print("\n")
    print("=" * 70)
    print(
        "FEATURE IMPORTANCE"
    )
    print("=" * 70)

    if final_model_name == "Logistic Regression":

        importance_values = np.abs(

            logreg_model
            .coef_[0]
        )

    elif final_model_name == "XGBoost":

        importance_values = (

            xgb_model
            .feature_importances_
        )

    else:

        importance_values = (

            lgb_model
            .feature_importances_
        )


    fi_df = pd.DataFrame(

        {
            "feature":
            feature_cols,

            "importance":
            importance_values,
        }
    )

    fi_df = (

        fi_df
        .sort_values(
            "importance",
            ascending=False,
        )
        .reset_index(
            drop=True
        )
    )


    fi_df.to_csv(

        MODELS_DIR /
        "feature_importance.csv",

        index=False,
    )

    print(
        "\nTop 10 features:"
    )

    print(

        fi_df
        .head(10)
        .to_string(
            index=False
        )
    )


    # ========================================================
    # SAVE ALL INDIVIDUAL MODELS
    # ========================================================

    print("\n")
    print("=" * 70)
    print(
        "SAVING MODELS"
    )
    print("=" * 70)

    # --------------------------------------------------------
    # Logistic Regression
    # --------------------------------------------------------

    joblib.dump(

        logreg_model,

        MODELS_DIR /
        "logreg_baseline.pkl",
    )

    print(
        "[saved] logreg_baseline.pkl"
    )


    # --------------------------------------------------------
    # Scaler
    # --------------------------------------------------------

    joblib.dump(

        scaler,

        MODELS_DIR /
        "scaler.pkl",
    )

    print(
        "[saved] scaler.pkl"
    )


    # --------------------------------------------------------
    # XGBoost
    # --------------------------------------------------------

    joblib.dump(

        xgb_model,

        MODELS_DIR /
        "xgb_model.pkl",
    )

    print(
        "[saved] xgb_model.pkl"
    )


    # --------------------------------------------------------
    # LightGBM
    # --------------------------------------------------------

    if lightgbm_success:

        joblib.dump(

            lgb_model,

            MODELS_DIR /
            "lightgbm_model.pkl",
        )

        print(
            "[saved] lightgbm_model.pkl"
        )

    else:

        print(
            "[warning] LightGBM model "
            "was not saved because training failed."
        )


    # ========================================================
    # SAVE FINAL SELECTED MODEL
    # ========================================================

    joblib.dump(

        final_model,

        MODELS_DIR /
        "final_model.pkl",
    )

    print(
        f"[saved] final_model.pkl "
        f"= {final_model_name}"
    )


    # ========================================================
    # FEATURE LIST
    # ========================================================

    with open(

        MODELS_DIR /
        "feature_list.json",

        "w",

        encoding="utf-8",

    ) as file:

        json.dump(

            feature_cols,

            file,

            indent=2,
        )


    # ========================================================
    # MODEL METRICS
    # ========================================================

    model_metrics = {

        "logistic_regression":
        logreg_metrics,

        "xgboost":
        xgb_metrics,

        "final_model":
        final_model_name,
    }

    if lightgbm_success:

        model_metrics[
            "lightgbm"
        ] = lgb_metrics


    with open(

        MODELS_DIR /
        "model_metrics.json",

        "w",

        encoding="utf-8",

    ) as file:

        json.dump(

            model_metrics,

            file,

            indent=2,
        )


    # ========================================================
    # MODEL METADATA
    # ========================================================

    total_training_time = round(

        time.time() -
        total_start,

        2,
    )


    models_trained = [

        "Logistic Regression",

        "XGBoost",
    ]

    if lightgbm_success:

        models_trained.append(
            "LightGBM"
        )


    metadata = {

        "model_name":
        final_model_name,

        "models_trained":
        models_trained,

        "number_of_models":
        len(models_trained),

        "lightgbm_trained":
        lightgbm_success,

        "training_date":
        pd.Timestamp.utcnow().isoformat(),

        "feature_list":
        feature_cols,

        "random_seed":
        RANDOM_STATE,

        "threshold":
        business_threshold,

        "roc_auc":
        final_metrics["roc_auc"],

        "pr_auc":
        final_metrics["pr_auc"],

        "precision":
        final_metrics["precision"],

        "recall":
        final_metrics["recall"],

        "f1":
        final_metrics["f1"],

        "dataset_size":
        int(len(df)),

        "train_size":
        int(len(X_train)),

        "validation_size":
        int(len(X_val)),

        "test_size":
        int(len(X_test)),

        "class_imbalance_ratio":
        round(
            float(
                imbalance_ratio
            ),
            3,
        ),

        "scale_pos_weight_used":
        round(
            float(
                scale_pos_weight
            ),
            3,
        ),

        "lightgbm_training_rows":
        (
            min(
                LIGHTGBM_MAX_ROWS,
                len(X_train),
            )
            if lightgbm_success
            else 0
        ),

        "timings_seconds":
        timings,

        "total_training_time_s":
        total_training_time,
    }


    with open(

        MODELS_DIR /
        "model_metadata.json",

        "w",

        encoding="utf-8",

    ) as file:

        json.dump(

            metadata,

            file,

            indent=2,
        )


    # ========================================================
    # FINAL SUMMARY
    # ========================================================

    print("\n")
    print("=" * 70)
    print(
        "TRAINING COMPLETED SUCCESSFULLY"
    )
    print("=" * 70)

    print()

    print(
        f"Dataset size       : "
        f"{len(df):,}"
    )

    print(
        f"Features            : "
        f"{len(feature_cols)}"
    )

    print(
        f"Models trained      : "
        f"{len(models_trained)}"
    )

    print(
        f"Models              : "
        f"{', '.join(models_trained)}"
    )

    print(
        f"Final model         : "
        f"{final_model_name}"
    )

    print(
        f"PR-AUC              : "
        f"{final_metrics['pr_auc']}"
    )

    print(
        f"ROC-AUC             : "
        f"{final_metrics['roc_auc']}"
    )

    print(
        f"Precision           : "
        f"{final_metrics['precision']}"
    )

    print(
        f"Recall              : "
        f"{final_metrics['recall']}"
    )

    print(
        f"F1                  : "
        f"{final_metrics['f1']}"
    )

    print(
        f"Business threshold  : "
        f"{business_threshold}"
    )

    print(
        f"Total training time : "
        f"{total_training_time} seconds"
    )

    print()

    print(
        "[done] Artifacts saved to:"
    )

    print(
        MODELS_DIR
    )

    print()

    print(
        "Important files:"
    )

    print(
        "  ✓ final_model.pkl"
    )

    print(
        "  ✓ logreg_baseline.pkl"
    )

    print(
        "  ✓ scaler.pkl"
    )

    print(
        "  ✓ xgb_model.pkl"
    )

    if lightgbm_success:

        print(
            "  ✓ lightgbm_model.pkl"
        )

    print(
        "  ✓ model_comparison.csv"
    )

    print(
        "  ✓ model_metrics.json"
    )

    print(
        "  ✓ model_metadata.json"
    )

    print(
        "  ✓ feature_importance.csv"
    )

    print(
        "  ✓ threshold_analysis.csv"
    )

    print(
        "  ✓ curve_data.npz"
    )

    print(
        "  ✓ classification_report.txt"
    )

    print(
        "  ✓ feature_list.json"
    )

    print()
    print("=" * 70)


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()