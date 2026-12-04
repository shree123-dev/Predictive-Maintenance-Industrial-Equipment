# Predictive Maintenance for Industrial Equipment

A Machine Learning-based Predictive Maintenance System that predicts potential industrial machine failures within the next 24 hours using historical sensor readings, machine error records, and maintenance history.

## Project Overview

Unexpected industrial machine failures can cause production downtime, financial losses, and increased maintenance costs.

This project uses Machine Learning to analyze machine telemetry and historical maintenance data to estimate failure risk and identify high-risk records before potential failures occur.

## Objectives

- Analyze industrial machine sensor data.
- Perform Exploratory Data Analysis (EDA).
- Create lag and rolling statistical features.
- Incorporate machine error and maintenance history.
- Predict failures within the next 24 hours.
- Train and evaluate classification models.
- Display machine risk predictions through a Streamlit dashboard.

## Dataset

The project uses the Microsoft Azure Predictive Maintenance dataset.

**Dataset Source:** [Kaggle – Microsoft Azure Predictive Maintenance](https://www.kaggle.com/datasets/arnabbiswas1/microsoft-azure-predictive-maintenance)

Dataset files:
- PdM_telemetry.csv
- PdM_failures.csv
- PdM_machines.csv
- PdM_maint.csv
- PdM_errors.csv

Note: Original dataset files are not included in this repository because of their size.

## Technologies Used

- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- Jupyter Notebook
- Streamlit
- Joblib
- Git and GitHub

## Machine Learning Models

Two classification algorithms were implemented:

1. Logistic Regression
2. Random Forest Classifier

Random Forest achieved better overall performance.

## Model Performance

Random Forest performance at the selected threshold of 0.2:

| Metric | Result |
|---|---:|
| Precision | 83.83% |
| Recall | 97.20% |
| F1-Score | 90.02% |
| PR-AUC | 0.9727 |

The threshold was selected to prioritize identifying potential failures and reducing missed failure predictions.

## Streamlit Dashboard

The interactive dashboard provides:

- Dataset upload and preview.
- Failure risk predictions.
- High-risk and low-risk record summaries.
- Average failure risk.
- High-risk alerts.
- Machine-wise risk summary.
- Failure risk distribution.
- Downloadable prediction results.

## Project Structure

```text
Predictive_Maintenance/
│
├── dataset/
├── notebooks/
│   └── 01_data_understanding.ipynb
│
├── models/
│   ├── random_forest_model.pkl
│   ├── model_features.pkl
│   └── best_threshold.pkl
│
├── app/
│   └── app.py
│
├── reports/
│   ├── Predictive_Maintenance_Report.md
│   └── Predictive_Maintenance_Report.pdf
│
├── .streamlit/
│   └── config.toml
│
├── .gitignore
└── README.md
```

## How to Run the Project

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Open the project folder

```bash
cd Predictive_Maintenance
```

### 3. Install dependencies

```bash
pip install pandas numpy matplotlib seaborn scikit-learn streamlit joblib
```

### 4. Download the dataset

Download the dataset from Kaggle and place the required CSV files inside the `dataset/` folder.

### 5. Run the Streamlit dashboard

```bash
streamlit run app/app.py
```

Upload a compatible processed CSV or compressed CSV file to generate predictions.

## Future Scope

- Real-time IoT sensor integration.
- Automated high-risk machine notifications.
- Cloud deployment.
- Machine-specific maintenance recommendations.
- Continuous model monitoring.
- Further model validation and optimization.

## Author

Developed as a Machine Learning project focused on industrial equipment failure prediction and predictive maintenance.