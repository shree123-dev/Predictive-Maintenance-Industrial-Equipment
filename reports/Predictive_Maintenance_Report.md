# Predictive Maintenance for Industrial Equipment
### Machine Learning-Based Failure Prediction System

**Project Domain:** Artificial Intelligence & Machine Learning  
**Technology Stack:** Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, Streamlit  
**Machine Learning Algorithm:** Random Forest Classifier  
**Prediction Window:** Next 24 Hours

---

# 1. Introduction

Predictive Maintenance is a machine learning-based approach used to predict possible equipment failures before they occur.

In industries, unexpected machine failures can cause production delays, financial losses, and increased maintenance costs. Traditional maintenance methods often depend on fixed schedules or repairs after a machine breaks down.

This project uses historical machine sensor readings, maintenance records, and error information to predict whether industrial equipment is likely to fail within the next 24 hours.

A Random Forest Classification model is trained to estimate machine failure risk. A Streamlit dashboard is developed to display risk levels, high-risk alerts, machine-wise summaries, and prediction results.

The main aim is to help industries identify potential machine failures early and plan maintenance activities more effectively.

# 2. Problem Statement

Industrial machines may experience unexpected failures due to continuous operation, component wear, abnormal sensor readings, and maintenance issues.

Unexpected failures can lead to:
- Production downtime.
- Increased repair and maintenance costs.
- Reduced operational efficiency.
- Delays in industrial operations.
- Equipment damage.

Traditional maintenance methods may not identify potential failures early enough.

Therefore, there is a need for a machine learning-based predictive maintenance system that analyzes historical sensor data and maintenance records to identify machines at risk of failure within the next 24 hours.

# 3. Project Objectives

The main objectives of this project are:

1. To analyze historical industrial machine sensor data.
2. To identify patterns associated with machine failures.
3. To perform data preprocessing and exploratory data analysis.
4. To create lag-based and rolling statistical features.
5. To incorporate machine error and maintenance history.
6. To predict machine failures within the next 24 hours.
7. To train and compare classification algorithms.
8. To handle imbalanced failure data.
9. To evaluate the model using precision, recall, F1-score, and PR-AUC.
10. To develop an interactive Streamlit dashboard for machine risk monitoring.

# 4. Dataset Description

The project uses the Microsoft Azure Predictive Maintenance dataset.

**Dataset Source:**  
https://www.kaggle.com/datasets/arnabbiswas1/microsoft-azure-predictive-maintenance

The dataset contains information about industrial machines, sensor readings, maintenance activities, and machine errors.

## 4.1 Dataset Files

| Dataset File | Description |
|---|---|
| PdM_telemetry.csv | Historical sensor readings |
| PdM_failures.csv | Machine failure records |
| PdM_machines.csv | Machine model and age information |
| PdM_maint.csv | Maintenance history |
| PdM_errors.csv | Machine error records |

## 4.2 Dataset Information

| Dataset | Records |
|---|---:|
| Telemetry | 876,100 |
| Failures | 761 |
| Machines | 100 |
| Maintenance | 3,286 |
| Errors | 3,919 |

The telemetry dataset contains the following sensor variables:

- **Volt:** Voltage readings.
- **Rotate:** Rotational speed.
- **Pressure:** Machine pressure.
- **Vibration:** Machine vibration.

Additional machine information includes machine ID, model, and age.

The original telemetry dataset contains 876,100 records. After feature engineering and removal of initial lag-related missing rows, the final dataset contains 876,000 records.

# 5. Exploratory Data Analysis (EDA)

Exploratory Data Analysis was performed to understand the structure, distribution, and relationships within the dataset.

The following activities were completed:

- Dataset loading and inspection.
- Checking rows and columns.
- Identifying data types.
- Checking missing values.
- Checking duplicate records.
- Statistical summary using describe().
- Analyzing machine-wise sensor readings.
- Visualizing sensor distributions using boxplots.
- Creating correlation heatmaps.
- Analyzing machine failure types.
- Studying machine models and age distribution.
- Analyzing error and maintenance records.

## 5.1 Failure Distribution

The failure dataset contains 761 failure records.

| Failure Type | Records |
|---|---:|
| comp1 | 192 |
| comp2 | 259 |
| comp3 | 131 |
| comp4 | 179 |

The dataset shows that machine failures are relatively rare compared to normal operating records.

# 6. Data Preprocessing

Data preprocessing was performed to prepare the dataset for machine learning.

The following steps were completed:

1. Loaded all five CSV files using Pandas.
2. Converted datetime columns into datetime format.
3. Sorted records chronologically.
4. Merged machine information with telemetry data using machineID.
5. Checked and handled missing values.
6. Removed duplicate records where applicable.
7. Prepared the dataset for feature engineering.

The machine information was merged to include machine model and age as additional predictive features.

# 7. Feature Engineering

Feature engineering was performed to extract useful information from historical sensor readings and maintenance records.

## 7.1 Lag Features

Lag features capture previous sensor readings.

The following features were created:

- volt_lag1
- rotate_lag1
- pressure_lag1
- vibration_lag1

These features help the model understand recent changes in machine behavior.

## 7.2 Rolling Statistics

Rolling mean and rolling standard deviation were calculated using a window of three observations.

**Rolling Mean Features:**
- volt_rolling_mean3
- rotate_rolling_mean3
- pressure_rolling_mean3
- vibration_rolling_mean3

**Rolling Standard Deviation Features:**
- volt_rolling_std3
- rotate_rolling_std3
- pressure_rolling_std3
- vibration_rolling_std3

These features help identify trends and variations in sensor readings.

## 7.3 Failure History Features

The following features were created using historical failure-related information:

- hours_to_failure
- failure_24h

The target variable `failure_24h` indicates whether a machine failure occurs within the next 24 hours.

The current timestamp is excluded when identifying future failures.

## 7.4 Error History Features

Historical machine error information was incorporated.

The following features were created:

- hours_since_last_error
- no_previous_error
- errors_last_24h
- errors_last_7d

These features help identify whether recent machine errors may indicate an increased failure risk.

## 7.5 Maintenance History Features

Maintenance records were used to generate:

- hours_since_last_maintenance
- maintenance_last_7d

These features provide information about previous maintenance activities.

# 8. Target Variable Creation

The main objective is to predict whether a machine will experience a failure within the next 24 hours.

The target variable is:

`failure_24h`

| Target Value | Meaning |
|---|---|
| 0 | No failure within the next 24 hours |
| 1 | Failure within the next 24 hours |

The target distribution is:

| Class | Records |
|---|---:|
| No Failure (0) | 858,835 |
| Failure (1) | 17,165 |
| Total | 876,000 |

The failure rate is approximately 1.96%.

This indicates a highly imbalanced classification problem because failure records are much fewer than normal records.

# 9. Model Dataset Preparation

Before model training, the dataset was prepared by separating independent features and the target variable.

The following columns were excluded from model input:

- datetime
- machineID
- next_failure_datetime
- hours_to_failure
- failure_24h
- last_error_datetime
- last_maintenance_datetime

The helper columns containing future failure information were excluded to prevent target leakage.

Categorical machine model information was converted into numerical format using One-Hot Encoding.

The final feature matrix contains:

- **Total Records:** 876,000
- **Total Features:** 27
- **Target Variable:** failure_24h

# 10. Train-Test Split

A chronological train-test split was used instead of random splitting.

This ensures that the model is trained on earlier observations and tested on later observations.

| Dataset | Records |
|---|---:|
| Training Data (80%) | 700,800 |
| Testing Data (20%) | 175,200 |

Training data:
- Failure records: 14,024
- Normal records: 686,776

Testing data:
- Failure records: 3,141
- Normal records: 172,059

The chronological split helps simulate a more realistic future prediction scenario.

# 11. Machine Learning Models

Two classification algorithms were trained and evaluated.

## 11.1 Logistic Regression

Logistic Regression was implemented as the baseline classification model.

The model was trained using:

- StandardScaler for feature scaling.
- Class weighting to address class imbalance.
- Maximum iterations of 1000.

**Evaluation Results:**

| Metric | Result |
|---|---:|
| Accuracy | 95.38% |
| Precision | 27.51% |
| Recall | 96.37% |
| F1-Score | 42.80% |
| PR-AUC | 0.7500 |

Logistic Regression achieved high recall but generated a large number of false alarms.

## 11.2 Random Forest Classifier

Random Forest was implemented as the second classification model.

The model uses multiple decision trees and combines their predictions to improve classification performance.

Configuration:

- Number of estimators: 100
- Class weighting: balanced_subsample
- Random state: 42

Random Forest performed better than Logistic Regression in terms of precision, F1-score, and PR-AUC.

# 12. Model Evaluation

The models were evaluated using different performance metrics.

The following evaluation measures were considered:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix
- Precision-Recall AUC
- False Alarm Rate

## 12.1 Model Comparison

| Metric | Logistic Regression | Random Forest (Threshold 0.5) |
|---|---:|---:|
| Accuracy | 95.38% | 99.73% |
| Precision | 27.51% | 93.99% |
| Recall | 96.37% | 90.58% |
| F1-Score | 42.80% | 92.25% |
| PR-AUC | 0.7500 | 0.9727 |

Random Forest achieved significantly better overall classification performance.

## 12.2 Random Forest Confusion Matrix

At the default threshold of 0.5, the confusion matrix was:

| | Predicted Normal | Predicted Failure |
|---|---:|---:|
| Actual Normal | 171,877 | 182 |
| Actual Failure | 296 | 2,845 |

This indicates that Random Forest correctly identified most failure records while maintaining a low number of false alarms.

# 13. Threshold Tuning

In predictive maintenance, missing an actual machine failure can be more costly than generating an additional inspection alert.

Therefore, different classification thresholds were tested.

| Threshold | Precision | Recall | F1-Score |
|---|---:|---:|---:|
| 0.2 | 83.83% | 97.20% | 90.02% |
| 0.3 | 88.40% | 95.83% | 91.96% |
| 0.4 | 91.76% | 93.19% | 92.47% |
| 0.5 | 93.85% | 90.80% | 92.30% |
| 0.6 | 95.50% | 88.54% | 91.89% |

A threshold of **0.2 (20%)** was selected to prioritize recall and reduce missed failure predictions.

## 13.1 Final Selected Threshold Results

At the selected threshold of 0.2, the confusion matrix was:

| | Predicted Normal | Predicted Failure |
|---|---:|---:|
| Actual Normal | 171,470 | 589 |
| Actual Failure | 88 | 3,053 |

Final selected-threshold performance:

- Precision: approximately 83.83%
- Recall: approximately 97.20%
- F1-Score: approximately 90.02%

The model successfully identified 3,053 out of 3,141 actual failure-window records in the test set.

This threshold prioritizes identifying potential failures while accepting some additional false alarms.

# 14. Model Saving

The trained Random Forest model and supporting configuration files were saved using Joblib.

The following files were generated:

| File | Purpose |
|---|---|
| random_forest_model.pkl | Trained Random Forest model |
| model_features.pkl | Saved feature column names |
| best_threshold.pkl | Selected prediction threshold |

These saved files are used by the Streamlit application to generate predictions without retraining the model.

# 15. Streamlit Dashboard Development

An interactive web dashboard was developed using Streamlit.

The dashboard allows users to upload a compressed CSV dataset and generate machine failure risk predictions.

## 15.1 Dashboard Features

The dashboard includes the following sections:

1. **Dataset Upload:** Upload compressed CSV files.
2. **Dataset Information:** Display total records and columns.
3. **Dataset Preview:** Display uploaded data.
4. **Failure Predictions:** Generate predictions using the trained model.
5. **Machine Risk Overview:** Display high-risk records, low-risk records, and average failure risk.
6. **High Risk Alerts:** Display records classified as high risk.
7. **Machine-wise Risk Summary:** Show machine-level risk information.
8. **Failure Risk Distribution:** Visualize the distribution of predicted failure risks.
9. **Download Prediction Results:** Download the generated predictions.

## 15.2 Dashboard Test Results

The dashboard was tested using a sample dataset containing 10,000 records.

| Metric | Result |
|---|---:|
| Total Records | 10,000 |
| Total Columns | 29 |
| High Risk Records | 201 |
| Low Risk Records | 9,799 |
| Average Failure Risk | 1.85% |
| High Risk Alerts | 201 |

The dashboard successfully generated predictions and displayed machine-wise risk summaries and risk distribution.

**Note:** The dashboard test dataset is a sample of the processed telemetry data. These dashboard counts are not the same as the held-out model evaluation results.

# 16. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Scikit-learn | Machine learning and evaluation |
| Joblib | Saving trained model files |
| Streamlit | Interactive dashboard |
| Jupyter Notebook | Data analysis and model development |
| VS Code | Development environment |
| Git and GitHub | Version control and project hosting |

# 17. Project Folder Structure

The project is organized into the following structure:

```text
Predictive_Maintenance/
│
├── dataset/
│   ├── PdM_errors.csv
│   ├── PdM_failures.csv
│   ├── PdM_machines.csv
│   ├── PdM_maint.csv
│   ├── PdM_telemetry.csv
│   ├── processed_telemetry.csv
│   └── test_telemetry.csv.gz
│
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
│   └── Predictive_Maintenance_Report.md
│
└── .streamlit/
    └── config.toml
```

# 18. Conclusion

The Predictive Maintenance for Industrial Equipment project demonstrates how machine learning can be used to identify potential machine failures before they occur.

Historical telemetry readings, machine information, error records, and maintenance history were combined to create meaningful predictive features.

Two classification algorithms, Logistic Regression and Random Forest, were trained and evaluated. Random Forest achieved better overall performance, with a PR-AUC of approximately 0.9727.

Threshold tuning was performed to prioritize failure detection. A threshold of 0.2 achieved approximately 97.20% recall on the test dataset.

An interactive Streamlit dashboard was also developed to display failure risk predictions, high-risk alerts, machine-wise summaries, and downloadable results.

Overall, the project demonstrates the practical application of machine learning in industrial equipment monitoring and predictive maintenance.

# 19. Future Scope

The project can be improved further through the following enhancements:

1. Deploy the application on a cloud platform.
2. Integrate real-time IoT sensor data.
3. Add automated notifications for high-risk machines.
4. Develop machine-specific maintenance recommendations.
5. Add interactive historical trend analysis.
6. Implement continuous model monitoring.
7. Evaluate the system on additional real-world industrial datasets.
8. Improve prediction reliability through further validation and model optimization.

# 20. References

1. Microsoft Azure Predictive Maintenance Dataset – Kaggle.
2. Scikit-learn Documentation – https://scikit-learn.org/
3. Pandas Documentation – https://pandas.pydata.org/
4. Streamlit Documentation – https://docs.streamlit.io/
5. NumPy Documentation – https://numpy.org/doc/

---

**Project:** Predictive Maintenance for Industrial Equipment  
**Domain:** Machine Learning  
**Final Model:** Random Forest Classifier  
**Prediction Window:** 24 Hours  
**Dashboard:** Streamlit

**End of Report**