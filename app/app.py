
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Predictive Maintenance Dashboard",
    page_icon="🏭",
    layout="wide"
)

# ==========================================
# 2. LOAD TRAINED MODEL
# ==========================================

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

MODEL_PATH = os.path.join(
    BASE_DIR, "models", "random_forest_model.pkl"
)

FEATURE_PATH = os.path.join(
    BASE_DIR, "models", "model_features.pkl"
)

THRESHOLD_PATH = os.path.join(
    BASE_DIR, "models", "best_threshold.pkl"
)

try:
    model = joblib.load(MODEL_PATH)
    model_features = joblib.load(FEATURE_PATH)
    best_threshold = joblib.load(THRESHOLD_PATH)

except Exception as e:
    st.error(f"Model loading error: {e}")
    st.stop()


# ==========================================
# 3. DASHBOARD HEADER
# ==========================================

st.title("🏭 Predictive Maintenance Dashboard")

st.write(
    "AI-powered Industrial Equipment Failure Prediction System"
)

st.markdown("---")


# ==========================================
# 4. DASHBOARD METRICS
# ==========================================

col1, col2, col3 = st.columns(3)

col1.metric("ML Model", "Random Forest")

col2.metric(
    "Failure Threshold",
    f"{best_threshold * 100:.0f}%"
)

col3.metric("Prediction Window", "24 Hours")

st.markdown("---")


# ==========================================
# 5. UPLOAD DATASET
# ==========================================

st.subheader("📂 Upload Machine Telemetry Data")

st.info(
    "Upload the compressed feature-engineered CSV "
    "dataset generated from your Jupyter Notebook."
)

uploaded_file = st.file_uploader(
    "Upload Compressed CSV File",
    type=["gz"]
)


# ==========================================
# 6. PROCESS DATASET
# ==========================================

if uploaded_file is not None:

    try:

        data = pd.read_csv(
            uploaded_file,
            compression="gzip"
        )

        st.success("Dataset uploaded successfully!")

        # ==========================================
        # 7. DATASET INFORMATION
        # ==========================================

        st.subheader("📊 Dataset Information")

        col1, col2 = st.columns(2)

        col1.metric("Total Records", f"{len(data):,}")

        col2.metric("Total Columns", len(data.columns))

        st.write("Dataset Preview")

        st.dataframe(
            data.head(),
            use_container_width=True
        )

        # ==========================================
        # 8. CHECK REQUIRED FEATURES
        # ==========================================

        missing_features = [
            col for col in model_features
            if col not in data.columns
        ]

        if missing_features:

            st.error("Required model features are missing!")

            st.write(missing_features)

            st.stop()

        # ==========================================
        # 9. PREPARE MODEL INPUT
        # ==========================================

        X = data[model_features].copy()

        X = X.apply(
            pd.to_numeric,
            errors="coerce"
        )

        if X.isnull().sum().sum() > 0:

            st.error(
                "Missing or invalid values found in model features."
            )

            st.stop()

        # ==========================================
        # 10. GENERATE PREDICTIONS
        # ==========================================

        probabilities = model.predict_proba(X)[:, 1]

        data["Failure Risk (%)"] = probabilities * 100

        data["Prediction"] = np.where(
            probabilities >= best_threshold,
            "High Risk",
            "Low Risk"
        )

        st.success(
            "Failure predictions generated successfully!"
        )

        # ==========================================
        # 11. RISK OVERVIEW
        # ==========================================

        high_risk = (
            data["Prediction"] == "High Risk"
        ).sum()

        low_risk = (
            data["Prediction"] == "Low Risk"
        ).sum()

        average_risk = data["Failure Risk (%)"].mean()

        st.markdown("---")

        st.subheader("🚨 Machine Risk Overview")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "High Risk Records",
            f"{high_risk:,}"
        )

        col2.metric(
            "Low Risk Records",
            f"{low_risk:,}"
        )

        col3.metric(
            "Average Failure Risk",
            f"{average_risk:.2f}%"
        )

        # ==========================================
        # 12. HIGH RISK ALERTS
        # ==========================================

        st.markdown("---")

        st.subheader("⚠️ High Risk Alerts")

        high_risk_data = data[
            data["Prediction"] == "High Risk"
        ].sort_values(
            by="Failure Risk (%)",
            ascending=False
        )

        if not high_risk_data.empty:

            st.warning(
                f"{high_risk:,} records flagged as High Risk!"
            )

            display_columns = []

            if "machineID" in data.columns:
                display_columns.append("machineID")

            if "datetime" in data.columns:
                display_columns.append("datetime")

            display_columns.extend([
                "Failure Risk (%)",
                "Prediction"
            ])

            st.dataframe(
                high_risk_data[display_columns].head(50),
                use_container_width=True
            )

        else:

            st.success("No high-risk records detected!")

        # ==========================================
        # 13. MACHINE-WISE RISK SUMMARY
        # ==========================================

        st.markdown("---")

        st.subheader("🏭 Machine-wise Risk Summary")

        if "machineID" in data.columns:

            machine_summary = (
                data.groupby("machineID")
                .agg(
                    max_failure_risk=(
                        "Failure Risk (%)", "max"
                    ),
                    high_risk_records=(
                        "Prediction",
                        lambda x: (x == "High Risk").sum()
                    ),
                    total_records=(
                        "Prediction", "count"
                    )
                )
                .reset_index()
            )

            machine_summary["Risk Status"] = np.where(
                machine_summary["max_failure_risk"]
                >= best_threshold * 100,
                "High Risk",
                "Low Risk"
            )

            machine_summary = machine_summary.rename(
                columns={
                    "max_failure_risk": "Maximum Failure Risk (%)"
                }
            )

            machine_summary = machine_summary.sort_values(
                by="Maximum Failure Risk (%)",
                ascending=False
            )

            st.dataframe(
                machine_summary,
                use_container_width=True
            )

        else:

            st.warning("Machine ID column not found.")

        # ==========================================
        # 14. RISK DISTRIBUTION
        # ==========================================

        st.markdown("---")

        st.subheader("📈 Failure Risk Distribution")

        st.bar_chart(
            data["Failure Risk (%)"].value_counts(
                bins=10,
                sort=False
            ).sort_index()
        )

        # ==========================================
        # 15. DOWNLOAD PREDICTION RESULTS
        # ==========================================

        st.markdown("---")

        st.subheader("⬇️ Download Prediction Results")

        csv_data = data.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            label="Download Predictions CSV",
            data=csv_data,
            file_name="machine_failure_predictions.csv",
            mime="text/csv"
        )

    except Exception as e:

        st.error(
            f"An error occurred while processing the dataset: {e}"
        )


# ==========================================
# 16. FOOTER
# ==========================================

st.markdown("---")

st.caption(
    "Predictive Maintenance System | "
    "Machine Learning Project | Random Forest Classifier"
)
