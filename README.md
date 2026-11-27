# AeroGuard-AI
Explainable and uncertainty-aware aircraft engine predictive maintenance system using NASA C-MAPSS FD001, SVR, Isolation Forest, SHAP, and Conformal Prediction.

AeroGuard AI is a machine learning-based predictive maintenance system designed to estimate the Remaining Useful Life (RUL) of aircraft turbofan engines. It combines machine learning, anomaly detection, explainable AI, and uncertainty estimation to support proactive maintenance decisions.

The system uses NASA's C-MAPSS FD001 turbofan engine degradation dataset and provides an interactive Streamlit dashboard for engine health monitoring and predictive analysis.

---

## 📌 Problem Statement

Aircraft engines operate under continuous stress, and their performance gradually degrades over time. Unexpected engine failures can lead to safety risks, operational delays, and increased maintenance costs.

Traditional maintenance approaches may not always identify degradation early enough.

AeroGuard AI addresses this problem by analyzing engine sensor measurements, predicting Remaining Useful Life, identifying abnormal engine behaviour, and explaining model predictions.

## 💡 Proposed Solution

AeroGuard AI uses machine learning techniques to analyze engine operating conditions and sensor measurements.

The system:
- Predicts the Remaining Useful Life of an engine.
- Detects abnormal sensor patterns using anomaly detection.
- Explains individual predictions using SHAP.
- Estimates prediction uncertainty using a conformal-style calibration approach.
- Displays engine health information through an interactive dashboard.

## ✨ Key Features

- **Remaining Useful Life Prediction:** Estimates the number of remaining operating cycles before engine failure.
- **Anomaly Detection:** Identifies unusual engine behaviour using Isolation Forest.
- **Explainable AI:** Uses SHAP to understand how individual sensor features influence predictions.
- **Uncertainty Estimation:** Displays prediction intervals to communicate uncertainty in RUL estimates.
- **Sensor Monitoring:** Provides access to engine sensor measurements and monitoring visualizations.
- **Interactive Dashboard:** Presents predictions, anomaly status, and model information through Streamlit.

## 📊 Dataset

**Dataset:** NASA C-MAPSS Turbofan Engine Degradation Dataset – FD001

**Source:** NASA Prognostics Center of Excellence (PCoE)

**Dataset Link:** https://ti.arc.nasa.gov/tech/dash/groups/pcoe/prognostic-data-repository/

### Dataset Characteristics

| Attribute | Details |
|---|---|
| Dataset | NASA C-MAPSS FD001 |
| Training Engines | 100 |
| Test Engines | 100 |
| Operating Conditions | 1 |
| Fault Modes | 1 |
| Original Sensor Measurements | 21 |
| Operating Settings | 3 |
| Original Columns | 26 |

### Dataset Files

- `train_FD001.txt` – Training engine operating and sensor measurements.
- `test_FD001.txt` – Test engine measurements.
- `RUL_FD001.txt` – Actual Remaining Useful Life values for test engines.

### Processed Dataset

The processed training dashboard dataset contains:

- **Rows:** 20,631
- **Columns:** 23
- **Selected Sensor Measurements:** 16
- **Operating Settings:** 3
- **Model Input Features:** 19

The selected model features consist of 3 operating settings and 16 sensor measurements.

### Selected Sensor Features

`sensor_2`, `sensor_3`, `sensor_4`, `sensor_6`, `sensor_7`, `sensor_8`, `sensor_9`, `sensor_11`, `sensor_12`, `sensor_13`, `sensor_14`, `sensor_15`, `sensor_17`, `sensor_20`, `sensor_21`

## ⚙️ Data Preprocessing

The following preprocessing operations were performed:

1. Loaded the NASA C-MAPSS FD001 training and test datasets.
2. Assigned appropriate column names to the original files.
3. Calculated Remaining Useful Life (RUL) for training engine observations.
4. Applied RUL capping at 125 cycles to limit high RUL values.
5. Selected relevant sensor measurements and operating settings.
6. Standardized the selected model input features using StandardScaler.
7. Prepared processed datasets for model training and dashboard use.
8. Saved the processed datasets in CSV format.

**RUL Calculation:**

`RUL = Maximum Engine Cycle - Current Engine Cycle`

**RUL Capping:**

`RUL_capped = min(RUL, 125)`

## 🧠 Machine Learning Methodology

### 1. Remaining Useful Life Prediction – Support Vector Regression (SVR)

SVR is used to predict the Remaining Useful Life of an aircraft engine based on its sensor measurements and operating settings.

The model learns relationships between engine features and RUL values to estimate the remaining operating cycles.

### 2. Anomaly Detection – Isolation Forest

Isolation Forest is used to identify unusual engine operating patterns.

It analyzes sensor and operating-setting measurements and classifies observations as normal or anomalous.

### 3. Explainable AI – SHAP

SHAP (SHapley Additive exPlanations) explains the contribution of individual input features to the model's RUL prediction.

It helps identify which sensor measurements influence a particular prediction and whether they increase or decrease the predicted RUL relative to the explanation baseline.

### 4. Uncertainty Estimation – Conformal Prediction

A conformal-style residual calibration approach is used to estimate an uncertainty margin around RUL predictions.

The dashboard displays a nominal 90% prediction interval based on the calibration residuals.

The current calibration uses 4,070 validation observations. Since these observations were also involved in model evaluation and selection, the displayed interval should be treated as an experimental uncertainty estimate rather than an independently validated 90% coverage guarantee.

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Pandas | Dataset loading and preprocessing |
| NumPy | Numerical computations |
| Scikit-learn | Machine learning models and feature scaling |
| SVR | Remaining Useful Life prediction |
| Isolation Forest | Anomaly detection |
| SHAP | Explainable AI |
| Conformal Prediction | Prediction uncertainty estimation |
| Streamlit | Interactive web dashboard |
| Plotly | Interactive visualizations |
| Joblib | Saving and loading trained models |

## 🏗️ System Architecture

```text
NASA C-MAPSS FD001 Dataset
          |
          v
   Data Preprocessing
          |
          v
    Feature Selection
          |
          v
     Feature Scaling
          |
          v
   Machine Learning Models
          |
    +-----+------+
    |            |
    v            v
   SVR      Isolation Forest
    |            |
    v            v
 RUL Prediction Anomaly Detection
    |
    v
 SHAP Explainability
    |
    v
 Uncertainty Estimation
    |
    v
 Streamlit Dashboard
```

## 🖥️ Dashboard Modules

The AeroGuard AI dashboard contains six main modules:

1. **Dashboard Overview:** Displays the selected engine's predicted RUL, maintenance indicator, anomaly status, and uncertainty interval.
2. **RUL Prediction:** Presents the estimated Remaining Useful Life of the selected engine.
3. **Sensor Monitoring:** Displays engine sensor measurements and their trends.
4. **Anomaly Detection:** Identifies abnormal engine behaviour using Isolation Forest.
5. **Model Information:** Displays information about the trained models, selected features, and uncertainty configuration.
6. **Explainable AI:** Uses SHAP visualizations to explain individual RUL predictions and feature contributions.

## 📂 Project Structure

```text
AeroGuard-AI/
│
├── app.py
├── README.md
├── requirements.txt
├── .gitignore
│
├── models/
│   ├── final_rul_model.pkl
│   ├── anomaly_model.pkl
│   ├── feature_columns.pkl
│   ├── scaler.pkl
│   ├── shap_explainer.pkl
│   └── uncertainty_config.pkl
│
├── data/
│   └── processed/
│       ├── dashboard_train_data.csv
│       ├── RUL_FD001.csv
│       ├── train_FD001_clean.csv
│       └── test_FD001_clean.csv
│
├── notebooks/
│
├── outputs/
│
└── screenshots/
    └── dashboard.png
```

## 🚀 Installation and Execution

### Step 1: Clone the Repository

```bash
git clone https://github.com/ChandanaNedium/AeroGuard-AI.git
```

### Step 2: Navigate to the Project Directory

```bash
cd AeroGuard-AI
```

### Step 3: Create a Virtual Environment

```bash
python -m venv venv
```

### Step 4: Activate the Environment

**Windows:**

```powershell
.\venv\Scripts\Activate
```

### Step 5: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 6: Download the Dataset

Download the NASA C-MAPSS dataset from:

https://ti.arc.nasa.gov/tech/dash/groups/pcoe/prognostic-data-repository/

Extract the FD001 dataset files and follow the project data preparation instructions.

### Step 7: Run the Application

```bash
python -m streamlit run app.py
```

Open the application in your browser:

`http://localhost:8501`

**Note:** The application expects the trained model files and processed datasets to be available in their respective project directories. Download or generate these files before launching the dashboard if they are not included in the repository.

## 📈 Example Output

The dashboard displays:

- Predicted Remaining Useful Life in operating cycles.
- Maintenance indicator: Low, Moderate, or High.
- Engine anomaly status: Normal or Anomaly.
- Prediction uncertainty interval.
- Sensor monitoring visualizations.
- SHAP feature contribution explanations.

## 🌟 Project Uniqueness

AeroGuard AI combines multiple machine learning and explainability techniques in one predictive maintenance system.

Its key contributions include:

- Combining RUL prediction and anomaly detection in a single dashboard.
- Providing feature-level explanations using SHAP.
- Communicating prediction uncertainty instead of displaying only a single predicted value.
- Integrating sensor monitoring and predictive maintenance information into an interactive interface.

## ⚠️ Limitations

- The system is developed using simulated NASA C-MAPSS FD001 data.
- Predictions are based on the selected FD001 operating condition and fault mode.
- The uncertainty interval requires further independent calibration and evaluation.
- Maintenance indicators are rule-based categories, not calibrated failure probabilities.
- This is an academic prototype and has not been validated for real aircraft deployment.

## 🔮 Future Enhancements

- Evaluate the system on additional NASA C-MAPSS subsets.
- Improve model performance through advanced time-series models.
- Establish independent calibration and test datasets for uncertainty validation.
- Add real-time sensor data integration.
- Develop more advanced predictive maintenance recommendations.
- Explore deployment and monitoring capabilities.

## 👩‍💻 Author

**Nedium Chandana**

B.E. Computer Science and Engineering  
BMS Institute of Technology and Management

GitHub: https://github.com/ChandanaNedium

---

## 📜 Disclaimer

This project is developed for academic and educational purposes using simulated turbofan engine degradation data from NASA C-MAPSS. It is not intended for real-world aircraft operation, flight safety decisions, or certified maintenance applications.

---

⭐ If you find this project interesting, consider starring the repository!
