
import os
import joblib
import shap
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="AeroGuard AI",
    page_icon="✈️",
    layout="wide"
)


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

BASE_PATH = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_PATH, "models")
DATA_PATH = os.path.join(BASE_PATH, "data", "processed")


# --------------------------------------------------
# LOAD MODELS
# --------------------------------------------------

@st.cache_resource
def load_models():

    model = joblib.load(
        os.path.join(MODEL_PATH, "final_rul_model.pkl")
    )

    anomaly_model = joblib.load(
        os.path.join(MODEL_PATH, "anomaly_model.pkl")
    )

    features = joblib.load(
        os.path.join(MODEL_PATH, "feature_columns.pkl")
    )

    scaler_path = os.path.join(MODEL_PATH, "scaler.pkl")

    scaler = (
        joblib.load(scaler_path)
        if os.path.exists(scaler_path)
        else None
    )

    shap_explainer = joblib.load(
        os.path.join(MODEL_PATH, "shap_explainer.pkl")
    )

    uncertainty_config = joblib.load(
        os.path.join(MODEL_PATH, "uncertainty_config.pkl")
    )

    return (
        model,
        anomaly_model,
        features,
        scaler,
        shap_explainer,
        uncertainty_config
    )


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

@st.cache_data
def load_data():

    return pd.read_csv(
        os.path.join(DATA_PATH, "test_FD001_clean.csv")
    )


# --------------------------------------------------
# INITIALIZE
# --------------------------------------------------

(
    model,
    anomaly_model,
    feature_columns,
    scaler,
    shap_explainer,
    uncertainty_config
) = load_models()

test_df = load_data()


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.title("✈️ AeroGuard AI")

st.sidebar.caption(
    "Aircraft Engine Predictive Maintenance"
)

st.sidebar.divider()

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard Overview",
        "RUL Prediction",
        "Sensor Monitoring",
        "Anomaly Detection",
        "Model Information",
        "Explainable AI"
    ]
)

engine_ids = sorted(
    test_df["unit_id"].unique()
)

selected_engine = st.sidebar.selectbox(
    "Select Engine",
    engine_ids
)


# --------------------------------------------------
# ENGINE DATA
# --------------------------------------------------

engine_history = (
    test_df[
        test_df["unit_id"] == selected_engine
    ]
    .sort_values("cycle")
)

latest_data = engine_history.tail(1)

input_data = latest_data[feature_columns]


# --------------------------------------------------
# RUL PREDICTION
# --------------------------------------------------

if scaler is not None:

    model_input = scaler.transform(input_data)

else:

    model_input = input_data


predicted_rul = max(
    0,
    float(model.predict(model_input)[0])
)


# --------------------------------------------------
# UNCERTAINTY ESTIMATION
# --------------------------------------------------

confidence = uncertainty_config["confidence"]

uncertainty_margin = uncertainty_config[
    "uncertainty_margin"
]

lower_rul = max(
    0,
    predicted_rul - uncertainty_margin
)

upper_rul = min(
    125,
    predicted_rul + uncertainty_margin
)


# --------------------------------------------------
# ANOMALY DETECTION
# --------------------------------------------------

anomaly_features = [
    col for col in latest_data.columns
    if col.startswith("sensor_")
    or col.startswith("op_setting_")
]

anomaly_input = latest_data[
    anomaly_features
]

anomaly_result = anomaly_model.predict(
    anomaly_input
)[0]

anomaly_score = anomaly_model.decision_function(
    anomaly_input
)[0]


if anomaly_result == -1:

    anomaly_status = "Anomaly Detected"

else:

    anomaly_status = "Normal"


# --------------------------------------------------
# MAINTENANCE INDICATOR
# --------------------------------------------------

if predicted_rul <= 20:

    maintenance_status = "High"

elif predicted_rul <= 50:

    maintenance_status = "Moderate"

else:

    maintenance_status = "Low"


# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.title("✈️ AeroGuard AI")

st.caption(
    "Explainable and Uncertainty-Aware Aircraft "
    "Engine Predictive Maintenance System"
)

st.divider()


# ==================================================
# 1. DASHBOARD OVERVIEW
# ==================================================

if page == "Dashboard Overview":

    st.subheader("Dashboard Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Selected Engine",
        selected_engine
    )

    col2.metric(
        "Current Cycle",
        int(latest_data["cycle"].iloc[0])
    )

    col3.metric(
        "Predicted RUL",
        f"{predicted_rul:.2f} cycles"
    )

    col4.metric(
        "Maintenance Indicator",
        maintenance_status
    )

    st.divider()

    st.subheader("RUL Prediction with Uncertainty")

    col1, col2 = st.columns(2)

    with col1:

        st.metric(
            "Predicted Remaining Useful Life",
            f"{predicted_rul:.2f} cycles"
        )

        st.metric(
            "Uncertainty Margin",
            f"±{uncertainty_margin:.2f} cycles"
        )

    with col2:

        st.metric(
            f"{confidence * 100:.0f}% Prediction Interval",
            f"{lower_rul:.2f} – {upper_rul:.2f}"
        )

        st.caption(
            "Estimated interval in operating cycles"
        )

    st.info(
        "The prediction interval represents model uncertainty "
        "estimated using Conformal Prediction. Its nominal "
        "confidence level is not an independently validated "
        "coverage guarantee."
    )

    st.divider()

    st.subheader("Sensor Trend Analysis")

    available_sensors = [
        col for col in engine_history.columns
        if col.startswith("sensor_")
    ]

    selected_sensor = st.selectbox(
        "Select Sensor",
        available_sensors
    )

    fig = px.line(
        engine_history,
        x="cycle",
        y=selected_sensor,
        title=f"{selected_sensor} Trend"
    )

    st.plotly_chart(
        fig,
        width="stretch"
    )

    st.divider()

    st.subheader("Anomaly Status")

    col1, col2 = st.columns(2)

    col1.metric(
        "Anomaly Detection",
        anomaly_status
    )

    col2.metric(
        "Isolation Forest Score",
        f"{anomaly_score:.4f}"
    )

    st.caption(
        "Maintenance categories are rule-based indicators, "
        "not calibrated failure probabilities."
    )


# ==================================================
# 2. RUL PREDICTION
# ==================================================

elif page == "RUL Prediction":

    st.subheader("Remaining Useful Life Prediction")

    st.write(
        "Estimate the remaining operating cycles "
        "of the selected aircraft engine."
    )

    col1, col2 = st.columns(2)

    col1.metric(
        "Predicted RUL",
        f"{predicted_rul:.2f} cycles"
    )

    col2.metric(
        "Maintenance Indicator",
        maintenance_status
    )

    st.divider()

    st.subheader("RUL Prediction Gauge")

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=predicted_rul,
            title={
                "text": "Remaining Useful Life (Cycles)"
            },
            gauge={
                "axis": {
                    "range": [0, 125]
                },
                "steps": [
                    {
                        "range": [0, 20],
                        "color": "#ffcccc"
                    },
                    {
                        "range": [20, 50],
                        "color": "#fff0cc"
                    },
                    {
                        "range": [50, 125],
                        "color": "#ccffdd"
                    }
                ],
                "threshold": {
                    "line": {
                        "color": "red",
                        "width": 4
                    },
                    "thickness": 0.75,
                    "value": predicted_rul
                }
            }
        )
    )

    st.plotly_chart(
        fig,
        width="stretch"
    )

    st.divider()

    st.subheader("Uncertainty Estimation")

    st.metric(
        "Prediction Uncertainty",
        f"±{uncertainty_margin:.2f} cycles"
    )

    st.metric(
        f"{confidence * 100:.0f}% Prediction Interval",
        f"{lower_rul:.2f} – {upper_rul:.2f} cycles"
    )

    st.write(
        "The interval estimates a plausible range for the "
        "engine's Remaining Useful Life."
    )

    st.info(
        "Conformal Prediction uses historical prediction "
        "errors to calculate the uncertainty margin."
    )

    st.caption(
        "The displayed interval is based on the saved "
        "calibration residuals and is not an independently "
        "validated coverage guarantee."
    )

    st.divider()

    st.write(
        f"Selected Engine: {selected_engine}"
    )

    st.write(
        f"Latest Available Cycle: "
        f"{int(latest_data['cycle'].iloc[0])}"
    )


# ==================================================
# 3. SENSOR MONITORING
# ==================================================

elif page == "Sensor Monitoring":

    st.subheader("Engine Sensor Monitoring")

    st.write(
        "Monitor individual sensor readings "
        "across engine operating cycles."
    )

    available_sensors = [
        col for col in engine_history.columns
        if col.startswith("sensor_")
    ]

    selected_sensor = st.selectbox(
        "Choose Sensor",
        available_sensors
    )

    fig = px.line(
        engine_history,
        x="cycle",
        y=selected_sensor,
        title=f"{selected_sensor} Monitoring"
    )

    fig.update_layout(
        xaxis_title="Operating Cycle",
        yaxis_title="Sensor Reading"
    )

    st.plotly_chart(
        fig,
        width="stretch"
    )

    st.divider()

    st.subheader("Latest Sensor Readings")

    sensor_data = latest_data[
        available_sensors
    ].T.reset_index()

    sensor_data.columns = [
        "Sensor",
        "Latest Reading"
    ]

    st.dataframe(
        sensor_data,
        width="stretch",
        hide_index=True
    )


# ==================================================
# 4. ANOMALY DETECTION
# ==================================================

elif page == "Anomaly Detection":

    st.subheader("Anomaly Detection")

    st.write(
        "Identify unusual operating patterns "
        "using the Isolation Forest model."
    )

    col1, col2 = st.columns(2)

    col1.metric(
        "Engine Status",
        anomaly_status
    )

    col2.metric(
        "Anomaly Score",
        f"{anomaly_score:.4f}"
    )

    st.divider()

    if anomaly_result == -1:

        st.error(
            "Unusual sensor behavior detected "
            "in the selected engine."
        )

    else:

        st.success(
            "No anomaly detected in the latest "
            "engine observation."
        )

    st.subheader("Latest Sensor Measurements")

    st.dataframe(
        latest_data[anomaly_features].T,
        width="stretch"
    )

    st.caption(
        "An anomaly indicates unusual sensor patterns "
        "and does not necessarily mean engine failure."
    )


# ==================================================
# 5. MODEL INFORMATION
# ==================================================

elif page == "Model Information":

    st.subheader("Model Information")

    st.write(
        "**Project:** AeroGuard AI"
    )

    st.write(
        "**Dataset:** NASA C-MAPSS FD001"
    )

    st.write(
        "**Prediction Task:** Remaining Useful Life Prediction"
    )

    st.write(
        "**RUL Model:** Support Vector Regression (SVR)"
    )

    st.write(
        "**Anomaly Detection:** Isolation Forest"
    )

    st.write(
        "**Explainability:** SHAP KernelExplainer"
    )

    st.write(
        "**Uncertainty Estimation:** Conformal Prediction"
    )

    st.divider()

    st.subheader("Model Input Features")

    st.write(
        f"Total Features: {len(feature_columns)}"
    )

    st.dataframe(
        pd.DataFrame({
            "Feature": feature_columns
        }),
        width="stretch"
    )

    st.divider()

    st.subheader("Current Engine Input")

    st.dataframe(
        input_data,
        width="stretch"
    )

    st.divider()

    st.subheader("Prediction Output")

    st.write(
        f"Predicted RUL: {predicted_rul:.2f} cycles"
    )

    st.write(
        f"Uncertainty Margin: ±{uncertainty_margin:.2f} cycles"
    )

    st.write(
        f"Prediction Interval: "
        f"{lower_rul:.2f} – {upper_rul:.2f} cycles"
    )

    st.write(
        f"Anomaly Status: {anomaly_status}"
    )

    st.write(
        f"Maintenance Indicator: {maintenance_status}"
    )

    st.divider()

    st.subheader("Uncertainty Configuration")

    st.write(
        f"Confidence Level: {confidence * 100:.0f}%"
    )

    st.write(
        f"Calibration Samples: "
        f"{uncertainty_config['calibration_samples']}"
    )


# ==================================================
# 6. EXPLAINABLE AI
# ==================================================

elif page == "Explainable AI":

    st.subheader("SHAP-Based Model Explainability")

    st.write(
        "Understand how individual sensor readings "
        "influence the aircraft engine's predicted "
        "Remaining Useful Life."
    )

    st.write(
        f"Selected Engine: {selected_engine} | "
        f"Predicted RUL: {predicted_rul:.2f} cycles"
    )

    st.divider()

    st.subheader("Individual Engine Explanation")

    st.write(
        "Generate SHAP values to identify the features "
        "contributing most to this engine's prediction."
    )

    if st.button(
        "Generate SHAP Explanation",
        width="stretch"
    ):

        with st.spinner(
            "Calculating SHAP values..."
        ):

            shap_values = shap_explainer.shap_values(
                model_input,
                nsamples=100
            )

            shap_values = np.array(
                shap_values
            ).reshape(-1)

        if len(shap_values) != len(feature_columns):

            st.error(
                "SHAP output does not match the "
                "number of model features."
            )

        else:

            st.success(
                "SHAP explanation generated successfully!"
            )

            shap_df = pd.DataFrame({
                "Feature": feature_columns,
                "SHAP Value": shap_values,
                "Absolute Impact": np.abs(shap_values)
            })

            shap_df = shap_df.sort_values(
                "Absolute Impact",
                ascending=False
            )

            st.divider()

            st.subheader(
                "Top 15 Feature Contributions"
            )

            top_features = (
                shap_df.head(15)
                .sort_values("SHAP Value")
            )

            fig = px.bar(
                top_features,
                x="SHAP Value",
                y="Feature",
                orientation="h",
                color="SHAP Value",
                color_continuous_scale="RdBu_r",
                title="SHAP Feature Contributions"
            )

            st.plotly_chart(
                fig,
                width="stretch"
            )

            st.divider()

            st.subheader(
                "Feature Importance Ranking"
            )

            fig = px.bar(
                shap_df.head(15).sort_values(
                    "Absolute Impact",
                    ascending=True
                ),
                x="Absolute Impact",
                y="Feature",
                orientation="h",
                title="Absolute SHAP Importance"
            )

            st.plotly_chart(
                fig,
                width="stretch"
            )

            st.divider()

            st.subheader(
                "Detailed Sensor Contributions"
            )

            st.dataframe(
                shap_df,
                width="stretch",
                hide_index=True
            )

            positive_count = int(
                np.sum(shap_values > 0)
            )

            negative_count = int(
                np.sum(shap_values < 0)
            )

            st.divider()

            st.subheader(
                "Prediction Interpretation"
            )

            col1, col2 = st.columns(2)

            col1.metric(
                "Positive Contributions",
                positive_count
            )

            col2.metric(
                "Negative Contributions",
                negative_count
            )

            st.caption(
                "Positive SHAP values push the prediction higher "
                "than the explainer's baseline. Negative SHAP "
                "values push it lower. These are model contributions, "
                "not causal effects."
            )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "AeroGuard AI | Academic Predictive Maintenance Project | "
    "NASA C-MAPSS FD001"
)
