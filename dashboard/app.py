"""
AI-Powered Customer Churn Prediction & Retention System
Streamlit Dashboard

Run from project root:
    streamlit run dashboard/app.py

This version fixes the Altair SchemaValidationError caused by
categorical Interval objects being passed to st.line_chart().
"""

import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

warnings.filterwarnings("ignore")

# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
DATA_DIR = ROOT / "data"

DATA_PATH = DATA_DIR / "processed_churn.csv"

FINAL_MODEL_PATH = MODELS_DIR / "final_model.pkl"
LOGREG_PATH = MODELS_DIR / "logreg_baseline.pkl"
XGB_PATH = MODELS_DIR / "xgb_model.pkl"
LGB_PATH = MODELS_DIR / "lightgbm_model.pkl"

SCALER_PATH = MODELS_DIR / "scaler.pkl"
FEATURE_LIST_PATH = MODELS_DIR / "feature_list.json"
METADATA_PATH = MODELS_DIR / "model_metadata.json"
METRICS_PATH = MODELS_DIR / "model_metrics.json"
COMPARISON_PATH = MODELS_DIR / "model_comparison.csv"
FEATURE_IMPORTANCE_PATH = MODELS_DIR / "feature_importance.csv"
THRESHOLD_PATH = MODELS_DIR / "threshold_analysis.csv"
REPORT_PATH = MODELS_DIR / "classification_report.txt"

# Optional SHAP
try:
    import shap
    SHAP_AVAILABLE = True
except Exception:
    SHAP_AVAILABLE = False


# ============================================================
# PAGE
# ============================================================

st.set_page_config(
    page_title="AI Customer Churn Prediction",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    .main {
        background-color: #0e1117;
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }

    .risk-high {
        background-color: #4a1515;
        padding: 15px;
        border-radius: 10px;
        border-left: 5px solid #ff4b4b;
    }

    .risk-medium {
        background-color: #4a3515;
        padding: 15px;
        border-radius: 10px;
        border-left: 5px solid #ffa500;
    }

    .risk-low {
        background-color: #153d29;
        padding: 15px;
        border-radius: 10px;
        border-left: 5px solid #00c853;
    }

    .info-box {
        background-color: #162b44;
        padding: 15px;
        border-radius: 8px;
        border-left: 5px solid #2196f3;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# SAFE LOADERS
# ============================================================

def safe_joblib(path):
    if not path.exists():
        return None

    try:
        return joblib.load(path)
    except Exception as exc:
        st.warning(f"Could not load {path.name}: {exc}")
        return None


def safe_json(path):
    if not path.exists():
        return {}

    try:
        with open(path, "r", encoding="utf-8") as file:
            return json.load(file)
    except Exception:
        return {}


@st.cache_resource
def load_models():
    return {
        "Logistic Regression": safe_joblib(LOGREG_PATH),
        "XGBoost": safe_joblib(XGB_PATH),
        "LightGBM": safe_joblib(LGB_PATH),
    }, safe_joblib(FINAL_MODEL_PATH)


@st.cache_resource
def load_scaler():
    return safe_joblib(SCALER_PATH)


@st.cache_data
def load_features():
    data = safe_json(FEATURE_LIST_PATH)

    if isinstance(data, list):
        return data

    if isinstance(data, dict):
        return data.get("feature_list", [])

    return []


@st.cache_data
def load_metadata():
    return safe_json(METADATA_PATH)


@st.cache_data
def load_metrics():
    return safe_json(METRICS_PATH)


@st.cache_data
def load_comparison():
    if not COMPARISON_PATH.exists():
        return pd.DataFrame()

    try:
        return pd.read_csv(COMPARISON_PATH)
    except Exception:
        return pd.DataFrame()


@st.cache_data
def load_feature_importance():
    if not FEATURE_IMPORTANCE_PATH.exists():
        return pd.DataFrame()

    try:
        return pd.read_csv(FEATURE_IMPORTANCE_PATH)
    except Exception:
        return pd.DataFrame()


@st.cache_data
def load_thresholds():
    if not THRESHOLD_PATH.exists():
        return pd.DataFrame()

    try:
        return pd.read_csv(THRESHOLD_PATH)
    except Exception:
        return pd.DataFrame()


@st.cache_data
def load_dataset():
    if not DATA_PATH.exists():
        return pd.DataFrame()

    try:
        return pd.read_csv(DATA_PATH)
    except Exception as exc:
        st.error(f"Could not load dataset: {exc}")
        return pd.DataFrame()


# ============================================================
# LOAD
# ============================================================

models, final_model = load_models()
scaler = load_scaler()
feature_cols = load_features()
metadata = load_metadata()
metrics_json = load_metrics()
comparison_df = load_comparison()
feature_importance_df = load_feature_importance()
threshold_df = load_thresholds()
df = load_dataset()

if df.empty:
    st.error(
        "Dataset not found.\n\n"
        f"Expected file:\n{DATA_PATH}"
    )
    st.stop()


# ============================================================
# TARGET / CUSTOMER ID
# ============================================================

target_col = None

for candidate in [
    "churn",
    "Churn",
    "target",
    "Target",
    "churned",
    "Churned",
]:
    if candidate in df.columns:
        target_col = candidate
        break


customer_id_col = None

for candidate in [
    "customer_id",
    "CustomerID",
    "customerid",
    "customerId",
    "id",
    "ID",
]:
    if candidate in df.columns:
        customer_id_col = candidate
        break


# ============================================================
# FEATURE LIST FALLBACK
# ============================================================

if not feature_cols:
    excluded = []

    if target_col:
        excluded.append(target_col)

    if customer_id_col:
        excluded.append(customer_id_col)

    feature_cols = [
        column
        for column in df.columns
        if column not in excluded
        and pd.api.types.is_numeric_dtype(df[column])
    ]


feature_cols = [
    column for column in feature_cols
    if column in df.columns
]


if not feature_cols:
    st.error("No usable model features were found.")
    st.stop()


# ============================================================
# PREPARE DATA
# ============================================================

X_all = df[feature_cols].copy()

for column in feature_cols:
    X_all[column] = pd.to_numeric(
        X_all[column],
        errors="coerce",
    )

X_all = X_all.replace(
    [np.inf, -np.inf],
    np.nan,
)

X_all = X_all.fillna(0)


# ============================================================
# FINAL MODEL
# ============================================================

final_model_name = metadata.get(
    "model_name",
    "XGBoost",
)

if final_model_name not in models or models.get(final_model_name) is None:

    if final_model is not None:
        model_type = type(final_model).__name__.lower()

        if "lgbm" in model_type:
            final_model_name = "LightGBM"

        elif "xgb" in model_type:
            final_model_name = "XGBoost"

        elif "logistic" in model_type:
            final_model_name = "Logistic Regression"


def get_model(name):
    model = models.get(name)

    if model is not None:
        return model

    if name == final_model_name and final_model is not None:
        return final_model

    return None


# ============================================================
# PREDICTION
# ============================================================

def predict_probability(model_name, X):
    model = get_model(model_name)

    if model is None:
        st.error(f"{model_name} model is not available.")
        return None

    X_input = X.copy()

    if model_name == "Logistic Regression":

        if scaler is None:
            st.error("scaler.pkl is missing.")
            return None

        try:
            X_input = scaler.transform(X_input)
        except Exception as exc:
            st.error(f"Scaler error: {exc}")
            return None

    try:
        return model.predict_proba(X_input)[:, 1]

    except Exception as exc:
        st.error(
            f"Prediction failed for {model_name}: {exc}"
        )
        return None


# ============================================================
# BUSINESS HELPERS
# ============================================================

threshold = float(
    metadata.get("threshold", 0.5)
)


def risk_level(probability):
    if probability >= threshold:
        return "High"

    if probability >= threshold * 0.5:
        return "Medium"

    return "Low"


def retention_action(probability):

    if probability >= 0.70:
        return (
            "Immediate intervention recommended — "
            "personalized retention incentive, "
            "priority support and contract review."
        )

    if probability >= 0.50:
        return (
            "Proactive retention recommended — "
            "contact customer, address service issues "
            "and provide targeted offer."
        )

    if probability >= 0.30:
        return (
            "Monitor customer closely and consider "
            "personalized engagement."
        )

    return (
        "No immediate intervention — "
        "continue regular engagement."
    )


# ============================================================
# SHAP EXPLANATION
# ============================================================

def explain_prediction(model_name, model, X_row):

    if not SHAP_AVAILABLE or model is None:
        return None

    try:

        if model_name == "Logistic Regression":

            if scaler is None:
                return None

            X_scaled = scaler.transform(X_row)

            explainer = shap.LinearExplainer(
                model,
                X_scaled,
            )

            values = explainer.shap_values(
                X_scaled
            )

        else:

            explainer = shap.TreeExplainer(model)

            values = explainer.shap_values(
                X_row
            )

        if isinstance(values, list):
            values = values[1]

        values = np.asarray(values)

        if values.ndim == 2:
            values = values[0]

        # Newer SHAP versions can return:
        # samples x features x classes
        if values.ndim == 3:
            values = values[0, :, 1]

        if len(values) != len(feature_cols):
            return None

        result = pd.DataFrame(
            {
                "feature": feature_cols,
                "shap": values,
                "value": X_row.iloc[0].values,
            }
        )

        result["abs_shap"] = result["shap"].abs()

        return result.sort_values(
            "abs_shap",
            ascending=False,
        )

    except Exception:
        return None


# ============================================================
# HEADER
# ============================================================

st.title(
    "AI-Powered Customer Churn Prediction & Retention System"
)

st.caption(
    "Predict churn risk, explain the major risk factors, "
    "estimate business impact, and simulate retention scenarios."
)


# ============================================================
# NAVIGATION
# ============================================================

tabs = st.tabs(
    [
        "Executive Overview",
        "Customer Risk",
        "Customer Segmentation",
        "Analytics",
        "What-If Simulator",
        "Business Impact",
        "Model Insights",
    ]
)


# ============================================================
# SCORE ALL CUSTOMERS
# ============================================================

final_probabilities = None

if get_model(final_model_name) is not None:
    final_probabilities = predict_probability(
        final_model_name,
        X_all,
    )


# ============================================================
# CHARGE COLUMN
# ============================================================

charge_column = None

for candidate in [
    "monthly_charges",
    "monthly_charge",
    "avg_monthly_charge",
    "monthlycharges",
]:
    if candidate in df.columns:
        charge_column = candidate
        break


# ============================================================
# TAB 1 — EXECUTIVE OVERVIEW
# ============================================================

with tabs[0]:

    st.header("Executive Overview")

    total_customers = len(df)

    if final_probabilities is not None:

        high_risk = int(
            (final_probabilities >= threshold).sum()
        )

        medium_risk = int(
            (
                (final_probabilities >= threshold * 0.5)
                &
                (final_probabilities < threshold)
            ).sum()
        )

        low_risk = (
            total_customers
            - high_risk
            - medium_risk
        )

    else:
        high_risk = 0
        medium_risk = 0
        low_risk = total_customers


    actual_churn_rate = None

    if target_col:
        actual_churn_rate = pd.to_numeric(
            df[target_col],
            errors="coerce",
        ).mean()


    revenue_at_risk = 0.0

    if (
        final_probabilities is not None
        and charge_column
    ):

        charges = pd.to_numeric(
            df[charge_column],
            errors="coerce",
        ).fillna(0)

        revenue_at_risk = float(
            (
                charges
                * final_probabilities
            ).sum()
        )


    final_metrics = {}

    if not comparison_df.empty and "model" in comparison_df.columns:

        selected = comparison_df[
            comparison_df["model"] == final_model_name
        ]

        if not selected.empty:
            final_metrics = selected.iloc[0].to_dict()


    roc_auc = final_metrics.get(
        "roc_auc",
        metadata.get("roc_auc", 0),
    )

    pr_auc = final_metrics.get(
        "pr_auc",
        metadata.get("pr_auc", 0),
    )


    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Total Customers",
        f"{total_customers:,}",
    )

    c2.metric(
        "High Risk",
        f"{high_risk:,}",
    )

    c3.metric(
        "Medium Risk",
        f"{medium_risk:,}",
    )

    c4.metric(
        "Low Risk",
        f"{low_risk:,}",
    )


    c5, c6, c7, c8 = st.columns(4)

    c5.metric(
        "Actual Churn Rate",
        (
            f"{actual_churn_rate:.2%}"
            if actual_churn_rate is not None
            else "N/A"
        ),
    )

    c6.metric(
        "Expected Revenue at Risk",
        f"${revenue_at_risk:,.0f}",
    )

    c7.metric(
        "Model ROC-AUC",
        f"{float(roc_auc):.4f}",
    )

    c8.metric(
        "Model PR-AUC",
        f"{float(pr_auc):.4f}",
    )


    st.info(
        f"Final model: **{final_model_name}** | "
        f"Decision threshold: **{threshold:.2f}**"
    )


    st.subheader("Customer Risk Distribution")

    risk_df = pd.DataFrame(
        {
            "Risk Level": [
                "High Risk",
                "Medium Risk",
                "Low Risk",
            ],
            "Customers": [
                high_risk,
                medium_risk,
                low_risk,
            ],
        }
    )

    st.bar_chart(
        risk_df.set_index("Risk Level")
    )


# ============================================================
# TAB 2 — CUSTOMER RISK
# ============================================================

with tabs[1]:

    st.header("Customer Risk Lookup")

    if customer_id_col:

        customer_ids = (
            df[customer_id_col]
            .astype(str)
            .tolist()
        )

        selected_customer = st.selectbox(
            "Select Customer",
            customer_ids,
            key="risk_customer",
        )

        matches = df[
            df[customer_id_col].astype(str)
            == selected_customer
        ]

    else:

        selected_index = st.number_input(
            "Customer index",
            min_value=0,
            max_value=max(len(df) - 1, 0),
            value=0,
            step=1,
            key="risk_index",
        )

        matches = df.iloc[[int(selected_index)]]


    if matches.empty:

        st.warning("Customer not found.")

    else:

        customer_row = matches.iloc[[0]]

        X_customer = customer_row[
            feature_cols
        ].copy()

        for column in feature_cols:
            X_customer[column] = pd.to_numeric(
                X_customer[column],
                errors="coerce",
            )

        X_customer = X_customer.fillna(0)

        probability_result = predict_probability(
            final_model_name,
            X_customer,
        )

        if probability_result is not None:

            probability = float(
                probability_result[0]
            )

            risk = risk_level(probability)


            r1, r2, r3 = st.columns(3)

            r1.metric(
                "Churn Probability",
                f"{probability:.2%}",
            )

            r2.metric(
                "Risk Level",
                risk,
            )

            r3.metric(
                "Recommended Action",
                (
                    "Immediate"
                    if probability >= 0.70
                    else "Proactive"
                    if probability >= 0.50
                    else "Monitor"
                ),
            )


            if risk == "High":

                st.markdown(
                    """
                    <div class="risk-high">
                    <b>HIGH RISK CUSTOMER</b><br>
                    Immediate retention intervention is recommended.
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            elif risk == "Medium":

                st.markdown(
                    """
                    <div class="risk-medium">
                    <b>MEDIUM RISK CUSTOMER</b><br>
                    Proactive customer engagement is recommended.
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            else:

                st.markdown(
                    """
                    <div class="risk-low">
                    <b>LOW RISK CUSTOMER</b><br>
                    Continue normal customer engagement.
                    </div>
                    """,
                    unsafe_allow_html=True,
                )


            st.subheader(
                f"Why is this customer at risk? — {final_model_name}"
            )

            shap_df = explain_prediction(
                final_model_name,
                get_model(final_model_name),
                X_customer,
            )

            if shap_df is not None:

                increase = (
                    shap_df[
                        shap_df["shap"] > 0
                    ]
                    .head(5)
                )

                decrease = (
                    shap_df[
                        shap_df["shap"] < 0
                    ]
                    .sort_values("shap")
                    .head(5)
                )

                col1, col2 = st.columns(2)

                with col1:

                    st.markdown(
                        "### Factors increasing risk"
                    )

                    if increase.empty:
                        st.write(
                            "No strong positive factors found."
                        )
                    else:
                        for _, row in increase.iterrows():
                            st.write(
                                f"➕ **{row['feature']}** "
                                f"(SHAP {row['shap']:+.3f})"
                            )

                with col2:

                    st.markdown(
                        "### Factors decreasing risk"
                    )

                    if decrease.empty:
                        st.write(
                            "No strong protective factors found."
                        )
                    else:
                        for _, row in decrease.iterrows():
                            st.write(
                                f"➖ **{row['feature']}** "
                                f"(SHAP {row['shap']:+.3f})"
                            )

            else:

                st.info(
                    "SHAP explanation is unavailable. "
                    "The model prediction is still valid."
                )


            st.success(
                "Recommended retention action: "
                f"**{retention_action(probability)}**"
            )


# ============================================================
# TAB 3 — SEGMENTATION
# ============================================================

with tabs[2]:

    st.header("Customer Segmentation")

    if final_probabilities is None:

        st.warning(
            "Customer risk probabilities are unavailable."
        )

    else:

        segment_df = df.copy()

        segment_df[
            "churn_probability"
        ] = final_probabilities

        segment_df[
            "risk_level"
        ] = pd.cut(
            segment_df["churn_probability"],
            bins=[
                -np.inf,
                threshold * 0.5,
                threshold,
                np.inf,
            ],
            labels=[
                "Low",
                "Medium",
                "High",
            ],
        )


        segment_summary = (
            segment_df
            .groupby(
                "risk_level",
                observed=False,
            )
            .size()
            .reset_index(
                name="customers"
            )
        )


        st.subheader("Risk Segment Summary")

        st.dataframe(
            segment_summary,
            width="stretch",
            hide_index=True,
        )


        st.subheader("Top High-Risk Customers")

        display_cols = []

        if customer_id_col:
            display_cols.append(
                customer_id_col
            )

        display_cols += [
            "churn_probability",
            "risk_level",
        ]

        high_risk_df = (
            segment_df[
                segment_df["risk_level"] == "High"
            ]
            .sort_values(
                "churn_probability",
                ascending=False,
            )
            .head(100)
        )

        st.dataframe(
            high_risk_df[
                [
                    c for c in display_cols
                    if c in high_risk_df.columns
                ]
            ],
            width="stretch",
            hide_index=True,
        )


# ============================================================
# TAB 4 — ANALYTICS
# ============================================================

with tabs[3]:

    st.header("Churn Analytics")


    # --------------------------------------------------------
    # Churn distribution
    # --------------------------------------------------------

    if target_col:

        churn_counts = (
            df[target_col]
            .value_counts()
            .sort_index()
        )

        analytics_df = pd.DataFrame(
            {
                "Churn": churn_counts.index.astype(str),
                "Customers": churn_counts.values,
            }
        )

        st.subheader("Churn Distribution")

        st.bar_chart(
            analytics_df.set_index("Churn")
        )


    # --------------------------------------------------------
    # Churn by tenure
    # --------------------------------------------------------

    if "tenure" in df.columns and target_col:

        st.subheader("Churn by Tenure")

        temp = df[
            ["tenure", target_col]
        ].copy()

        temp["tenure"] = pd.to_numeric(
            temp["tenure"],
            errors="coerce",
        )

        temp["tenure_bin"] = pd.cut(
            temp["tenure"],
            bins=[
                0,
                6,
                12,
                24,
                36,
                60,
                np.inf,
            ],
            labels=[
                "0-6",
                "7-12",
                "13-24",
                "25-36",
                "37-60",
                "60+",
            ],
        )

        tenure_churn = (
            temp
            .groupby(
                "tenure_bin",
                observed=False,
            )[target_col]
            .mean()
            .fillna(0)
        )

        # IMPORTANT:
        # Convert categorical index to plain strings.
        # This prevents Altair SchemaValidationError.
        tenure_chart = pd.DataFrame(
            {
                "Tenure": tenure_churn.index.astype(str),
                "Churn Rate": tenure_churn.values,
            }
        ).set_index("Tenure")

        st.bar_chart(tenure_chart)


    # --------------------------------------------------------
    # Churn by monthly charges
    # --------------------------------------------------------

    if charge_column and target_col:

        st.subheader("Churn by Monthly Charges")

        temp = df[
            [
                charge_column,
                target_col,
            ]
        ].copy()

        temp[charge_column] = pd.to_numeric(
            temp[charge_column],
            errors="coerce",
        )

        temp[target_col] = pd.to_numeric(
            temp[target_col],
            errors="coerce",
        )

        temp = temp.dropna(
            subset=[
                charge_column,
                target_col,
            ]
        )

        if len(temp) >= 10:

            try:

                temp["charge_bin"] = pd.qcut(
                    temp[charge_column],
                    q=10,
                    duplicates="drop",
                )

                charge_churn = (
                    temp
                    .groupby(
                        "charge_bin",
                        observed=False,
                    )[target_col]
                    .mean()
                    .fillna(0)
                )

                # ====================================================
                # CRITICAL FIX
                #
                # NEVER pass Interval objects directly to
                # st.line_chart / Altair.
                #
                # Convert intervals such as:
                # (19.999, 56.57]
                #
                # into normal strings.
                # ====================================================

                charge_labels = [
                    str(interval)
                    for interval in charge_churn.index
                ]

                charge_chart = pd.DataFrame(
                    {
                        "Charge Range": charge_labels,
                        "Churn Rate": charge_churn.values,
                    }
                )

                charge_chart = charge_chart.set_index(
                    "Charge Range"
                )

                st.bar_chart(
                    charge_chart
                )

                st.caption(
                    "Churn rate across monthly-charge groups."
                )

            except Exception as exc:

                st.warning(
                    f"Monthly charge chart could not be created: {exc}"
                )

        else:

            st.info(
                "Not enough valid monthly-charge records "
                "to create the chart."
            )


# ============================================================
# TAB 5 — WHAT-IF SIMULATOR
# ============================================================

with tabs[4]:

    st.header("What-If Churn Simulator")

    st.write(
        "Modify customer features and observe how "
        "the predicted churn probability changes."
    )


    simulator_model = get_model(
        final_model_name
    )

    if simulator_model is None:

        st.error(
            f"Final model '{final_model_name}' "
            "could not be loaded."
        )

    elif not feature_cols:

        st.warning(
            "No model features are available."
        )

    else:

        # ----------------------------------------------------
        # CUSTOMER SELECTION
        # ----------------------------------------------------

        if customer_id_col:

            customer_options = (
                df[customer_id_col]
                .astype(str)
                .tolist()
            )

            selected_customer = st.selectbox(
                "Select customer for simulation",
                customer_options,
                key="what_if_customer",
            )

            matches = df[
                df[customer_id_col].astype(str)
                == selected_customer
            ]

            selected_index = matches.index[0]

        else:

            selected_index = st.selectbox(
                "Select customer index",
                list(range(len(df))),
                key="what_if_index",
            )


        # ----------------------------------------------------
        # BASE ROW
        # ----------------------------------------------------

        base_row = X_all.loc[
            [selected_index]
        ].copy()


        original_result = predict_probability(
            final_model_name,
            base_row,
        )


        if original_result is None:

            st.error(
                "Could not calculate original prediction."
            )

        else:

            original_probability = float(
                original_result[0]
            )


            st.subheader("Original Customer Risk")

            c1, c2, c3 = st.columns(3)

            c1.metric(
                "Original Churn Probability",
                f"{original_probability:.2%}",
            )

            c2.metric(
                "Original Risk",
                risk_level(original_probability),
            )

            c3.metric(
                "Final Model",
                final_model_name,
            )


            st.divider()

            st.subheader("Modify Customer Features")

            st.caption(
                "Change the values below and click "
                "**Predict What-If Scenario**."
            )


            # ------------------------------------------------
            # FORM
            # ------------------------------------------------

            with st.form("what_if_form"):

                simulated_values = {}

                form_columns = st.columns(3)

                # Show all available numeric model features.
                # This is not restricted to exactly 15.
                simulator_features = feature_cols

                for i, feature in enumerate(
                    simulator_features
                ):

                    original_value = float(
                        pd.to_numeric(
                            base_row[feature].iloc[0],
                            errors="coerce",
                        )
                    )

                    if not np.isfinite(original_value):
                        original_value = 0.0

                    with form_columns[
                        i % 3
                    ]:

                        simulated_values[feature] = (
                            st.number_input(
                                feature,
                                value=original_value,
                                format="%.3f",
                                key=f"whatif_{feature}",
                            )
                        )


                submitted = st.form_submit_button(
                    "Predict What-If Scenario",
                    type="primary",
                )


            # ------------------------------------------------
            # SCENARIO
            # ------------------------------------------------

            if submitted:

                scenario_row = base_row.copy()

                for feature, value in (
                    simulated_values.items()
                ):

                    scenario_row.loc[
                        scenario_row.index[0],
                        feature,
                    ] = value


                scenario_result = predict_probability(
                    final_model_name,
                    scenario_row,
                )


                if scenario_result is not None:

                    scenario_probability = float(
                        scenario_result[0]
                    )

                    probability_change = (
                        scenario_probability
                        - original_probability
                    )

                    percentage_points = (
                        probability_change * 100
                    )


                    st.divider()

                    st.subheader(
                        "What-If Prediction Result"
                    )


                    r1, r2, r3 = st.columns(3)

                    r1.metric(
                        "Original Probability",
                        f"{original_probability:.2%}",
                    )

                    r2.metric(
                        "Scenario Probability",
                        f"{scenario_probability:.2%}",
                    )

                    r3.metric(
                        "Change",
                        f"{percentage_points:+.2f} pp",
                    )


                    old_risk = risk_level(
                        original_probability
                    )

                    new_risk = risk_level(
                        scenario_probability
                    )


                    r4, r5 = st.columns(2)

                    r4.metric(
                        "Original Risk",
                        old_risk,
                    )

                    r5.metric(
                        "Scenario Risk",
                        new_risk,
                    )


                    if probability_change < 0:

                        st.success(
                            "✅ Simulated changes reduce "
                            "predicted churn risk by "
                            f"{abs(percentage_points):.2f} "
                            "percentage points."
                        )

                    elif probability_change > 0:

                        st.error(
                            "⚠️ Simulated changes increase "
                            "predicted churn risk by "
                            f"{abs(percentage_points):.2f} "
                            "percentage points."
                        )

                    else:

                        st.info(
                            "The simulated changes did not "
                            "change the prediction."
                        )


                    st.info(
                        retention_action(
                            scenario_probability
                        )
                    )


                    result_df = pd.DataFrame(
                        {
                            "Metric": [
                                "Churn Probability",
                                "Risk Level",
                            ],
                            "Original": [
                                f"{original_probability:.2%}",
                                old_risk,
                            ],
                            "What-If": [
                                f"{scenario_probability:.2%}",
                                new_risk,
                            ],
                        }
                    )

                    st.dataframe(
                        result_df,
                        width="stretch",
                        hide_index=True,
                    )


                    st.caption(
                        "This is a hypothetical model scenario, "
                        "not a causal claim that changing a "
                        "customer attribute will produce exactly "
                        "this outcome."
                    )


# ============================================================
# TAB 6 — BUSINESS IMPACT
# ============================================================

with tabs[5]:

    st.header("Business Impact")

    if final_probabilities is None:

        st.warning(
            "Business impact cannot be calculated because "
            "model predictions are unavailable."
        )

    else:

        total_revenue_risk = 0.0

        if charge_column:

            charges = pd.to_numeric(
                df[charge_column],
                errors="coerce",
            ).fillna(0)

            total_revenue_risk = float(
                (
                    charges
                    * final_probabilities
                ).sum()
            )


        b1, b2, b3 = st.columns(3)

        b1.metric(
            "Customers at High Risk",
            f"{high_risk:,}",
        )

        b2.metric(
            "Expected Revenue at Risk",
            f"${total_revenue_risk:,.0f}",
        )


        retention_rate = st.slider(
            "Expected retention success rate",
            min_value=0.0,
            max_value=1.0,
            value=0.30,
            step=0.05,
        )


        recoverable = (
            total_revenue_risk
            * retention_rate
        )

        b3.metric(
            "Potential Revenue Recovered",
            f"${recoverable:,.0f}",
        )


        st.markdown(
            """
            <div class="info-box">
            <b>Business Strategy</b><br><br>
            The system converts ML predictions into actionable
            retention decisions. High-risk customers can be
            prioritized for proactive interventions while
            low-risk customers remain in regular engagement
            workflows.
            </div>
            """,
            unsafe_allow_html=True,
        )


        if charge_column:

            st.subheader(
                "Revenue Risk by Risk Level"
            )

            revenue_df = pd.DataFrame(
                {
                    "Risk Level": [
                        "Low",
                        "Medium",
                        "High",
                    ],
                    "Revenue at Risk": [
                        float(
                            (
                                charges[
                                    final_probabilities
                                    < threshold * 0.5
                                ]
                            ).sum()
                        ),
                        float(
                            (
                                charges[
                                    (
                                        final_probabilities
                                        >= threshold * 0.5
                                    )
                                    &
                                    (
                                        final_probabilities
                                        < threshold
                                    )
                                ]
                            ).sum()
                        ),
                        float(
                            (
                                charges[
                                    final_probabilities
                                    >= threshold
                                ]
                            ).sum()
                        ),
                    ],
                }
            )

            st.bar_chart(
                revenue_df.set_index(
                    "Risk Level"
                )
            )


        if not threshold_df.empty:

            st.subheader(
                "Decision Threshold Analysis"
            )

            st.dataframe(
                threshold_df,
                width="stretch",
                hide_index=True,
            )


# ============================================================
# TAB 7 — MODEL INSIGHTS
# ============================================================

with tabs[6]:

    st.header("Model Insights")

    st.subheader(
        f"Selected Final Model: {final_model_name}"
    )

    st.write(
        "The final model was selected from the actual "
        "test-set results. PR-AUC is especially useful "
        "for this imbalanced churn classification problem."
    )


    # --------------------------------------------------------
    # MODEL COMPARISON
    # --------------------------------------------------------

    st.subheader(
        "Model Comparison — Actual Test-Set Results"
    )

    if not comparison_df.empty:

        display_df = comparison_df.copy()

        preferred_order = [
            "Logistic Regression",
            "XGBoost",
            "LightGBM",
        ]

        if "model" in display_df.columns:

            order_map = {
                name: index
                for index, name
                in enumerate(preferred_order)
            }

            display_df["_order"] = (
                display_df["model"]
                .map(order_map)
                .fillna(999)
            )

            display_df = (
                display_df
                .sort_values("_order")
                .drop(columns="_order")
            )


        st.dataframe(
            display_df,
            width="stretch",
            hide_index=True,
        )


        if "pr_auc" in display_df.columns:

            best_index = display_df[
                "pr_auc"
            ].astype(float).idxmax()

            best_row = display_df.loc[
                best_index
            ]

            st.success(
                f"🏆 Best PR-AUC: "
                f"**{best_row['model']}** "
                f"({float(best_row['pr_auc']):.4f})"
            )


        chart_columns = [
            column
            for column in [
                "precision",
                "recall",
                "f1",
                "roc_auc",
                "pr_auc",
            ]
            if column in display_df.columns
        ]


        if chart_columns:

            performance_chart = (
                display_df[
                    ["model"] + chart_columns
                ]
                .set_index("model")
            )

            st.subheader(
                "Model Performance Comparison"
            )

            st.bar_chart(
                performance_chart
            )

    else:

        st.warning(
            "model_comparison.csv was not found."
        )


    # --------------------------------------------------------
    # MODEL SELECTOR
    # --------------------------------------------------------

    st.subheader("Inspect Individual Model")

    available_models = [
        name
        for name in [
            "Logistic Regression",
            "XGBoost",
            "LightGBM",
        ]
        if get_model(name) is not None
    ]


    if available_models:

        default_index = (
            available_models.index(final_model_name)
            if final_model_name in available_models
            else 0
        )

        selected_model = st.selectbox(
            "Select model",
            available_models,
            index=default_index,
        )

        selected_model_obj = get_model(
            selected_model
        )


        # ----------------------------------------------------
        # METRICS
        # ----------------------------------------------------

        if (
            not comparison_df.empty
            and "model" in comparison_df.columns
        ):

            selected_metrics = comparison_df[
                comparison_df["model"] == selected_model
            ]

            if not selected_metrics.empty:

                row = selected_metrics.iloc[0]

                m1, m2, m3, m4, m5 = st.columns(5)

                m1.metric(
                    "Precision",
                    f"{float(row.get('precision', 0)):.4f}",
                )

                m2.metric(
                    "Recall",
                    f"{float(row.get('recall', 0)):.4f}",
                )

                m3.metric(
                    "F1",
                    f"{float(row.get('f1', 0)):.4f}",
                )

                m4.metric(
                    "ROC-AUC",
                    f"{float(row.get('roc_auc', 0)):.4f}",
                )

                m5.metric(
                    "PR-AUC",
                    f"{float(row.get('pr_auc', 0)):.4f}",
                )


        # ----------------------------------------------------
        # FEATURE IMPORTANCE
        # ----------------------------------------------------

        st.subheader(
            f"Top Predictive Features — {selected_model}"
        )

        importance_df = pd.DataFrame()

        try:

            if (
                selected_model
                in ["XGBoost", "LightGBM"]
                and hasattr(
                    selected_model_obj,
                    "feature_importances_",
                )
            ):

                importances = (
                    selected_model_obj
                    .feature_importances_
                )

                if len(importances) == len(feature_cols):

                    importance_df = pd.DataFrame(
                        {
                            "feature": feature_cols,
                            "importance": importances,
                        }
                    )


            elif (
                selected_model
                == "Logistic Regression"
                and hasattr(
                    selected_model_obj,
                    "coef_",
                )
            ):

                importances = np.abs(
                    selected_model_obj.coef_[0]
                )

                if len(importances) == len(feature_cols):

                    importance_df = pd.DataFrame(
                        {
                            "feature": feature_cols,
                            "importance": importances,
                        }
                    )

        except Exception:
            importance_df = pd.DataFrame()


        if importance_df.empty:

            importance_df = (
                feature_importance_df.copy()
            )


        if not importance_df.empty:

            importance_df = (
                importance_df
                .sort_values(
                    "importance",
                    ascending=False,
                )
                .head(15)
            )


            st.dataframe(
                importance_df,
                width="stretch",
                hide_index=True,
            )


            importance_chart = (
                importance_df
                .sort_values("importance")
                .set_index("feature")[
                    ["importance"]
                ]
            )

            st.bar_chart(
                importance_chart
            )


        if selected_model == final_model_name:

            st.success(
                f"✓ {selected_model} is the selected "
                "final production model."
            )

        else:

            st.info(
                f"{selected_model} is available for "
                "comparison but is not the current "
                "final production model."
            )


    # --------------------------------------------------------
    # THRESHOLD
    # --------------------------------------------------------

    if not threshold_df.empty:

        st.subheader(
            "Decision Threshold Analysis"
        )

        st.dataframe(
            threshold_df,
            width="stretch",
            hide_index=True,
        )


    # --------------------------------------------------------
    # CLASSIFICATION REPORT
    # --------------------------------------------------------

    if REPORT_PATH.exists():

        st.subheader(
            "Full Classification Report"
        )

        try:

            report_text = REPORT_PATH.read_text(
                encoding="utf-8"
            )

            st.code(
                report_text,
                language="text",
            )

        except Exception:
            pass


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "AI-Powered Customer Churn Prediction & Retention System | "
    f"Final Model: {final_model_name} | "
    "Models: Logistic Regression + XGBoost + LightGBM"
)