# 🚗 Smart Parking Availability Prediction System

A Machine Learning-based system that predicts parking availability percentage using historical parking occupancy data. The model is trained using a Random Forest Regressor and can generate availability predictions based on user-provided parking parameters.

---

## 📌 Project Overview

Finding available parking spaces in busy areas can be challenging. This project aims to predict the parking availability percentage using machine learning techniques. The system uses historical parking data to learn occupancy patterns and provide predictions for future parking availability.

The model is trained once and can be used repeatedly for real-time predictions without retraining.

---

## 🎯 Objectives

- Predict parking availability percentage.
- Train a machine learning model using historical parking data.
- Allow users to provide parking-related inputs and receive predictions instantly.
- Demonstrate an end-to-end ML workflow including preprocessing, training, evaluation, and prediction.

---

## 🛠️ Technologies Used

- Python 3.x
- Pandas
- Scikit-learn
- Joblib
- Random Forest Regressor
- Git & GitHub

---

## 📂 Dataset

**Dataset:** Smart Parking Usage and Occupancy Analytics Dataset (Kaggle)

The dataset contains parking occupancy information including:

- Parking Zone
- Date and Time
- Total Slots
- Occupied Slots
- Average Parking Duration
- Vehicle Type
- Entry Count
- Exit Count
- Parking Fee Collected
- Occupancy Rate Percentage

---

## 🧠 Machine Learning Workflow

### 1. Data Preprocessing

- Loaded the dataset using Pandas.
- Checked for missing values.
- Removed invalid occupancy records.
- Converted date and time into useful features:
  - Hour
  - Day of Week
  - Month

### 2. Target Variable

Availability Percentage was calculated as:

```python
availability_percent = 100 - occupancy_rate_percent
```

Values were clipped between 0 and 100.

### 3. Feature Selection

The following features were used for training:

- Zone
- Vehicle Type
- Hour
- Day of Week
- Month
- Total Slots
- Entry Count
- Exit Count
- Average Parking Duration (minutes)
- Parking Fee Collected

### 4. Model Training

Algorithm used:

- **Random Forest Regressor**

The dataset was split into:

- 80% Training Data
- 20% Testing Data

### 5. Model Persistence

The trained model was saved using Joblib:

- `parking_model.pkl`
- `model_columns.pkl`

---

## 📁 Project Structure

```
Smart-Parking-Availability-Prediction/
│
├── smart_parking_usage_occupancy_analytics.csv
├── train_model.py
├── predict.py
├── parking_model.pkl
├── model_columns.pkl
├── requirements.txt
└── README.md
```

---

## ⚙️ Installation

Clone the repository:

```bash
git clone https://github.com/K-Sanjay-Kumar/Parking-prediction-using-ML
```

Navigate to the project directory:

```bash
cd YOUR_REPOSITORY
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## 🚀 Training the Model

Run:

```bash
python train_model.py
```

This will:

- Load and preprocess the dataset.
- Train the Random Forest model.
- Evaluate the model.
- Save the trained model files.

Generated files:

```text
parking_model.pkl
model_columns.pkl
```

---

## 🔍 Making Predictions

Run:

```bash
python predict.py
```

Example Inputs:

```text
Zone                     : Mall
Vehicle Type             : Car
Hour                     : 10
Day of Week              : 2
Month                    : 6
Total Slots              : 150
Entry Count              : 45
Exit Count               : 30
Average Duration         : 60
Parking Fee Collected    : 3500
```

Example Output:

```text
===== PARKING AVAILABILITY RESULT =====

Availability Percentage : 49.07%

Status : Moderate Availability

Message :
Parking availability is moderate.
```

---

## 📊 Model Performance

After preprocessing and training:

```text
MAE : 22.82
R²  : -0.03
```

### Note

The Kaggle dataset contains several synthetic and noisy occupancy records, which affected the regression performance. However, the project successfully demonstrates the complete machine learning pipeline and prediction workflow.

---

## 🔮 Future Enhancements

- Flask REST API integration.
- React-based frontend.
- Real-time prediction dashboard.
- Integration with IoT parking sensors.
- Database support for live parking data.
- Periodic retraining using updated datasets.

---

## 💡 Real-Time Prediction Capability

The model is trained once using historical data and can generate predictions using live input values without requiring retraining for every prediction.

Workflow:

```
Historical Dataset
        ↓
Train Random Forest
        ↓
Save Model
        ↓
Live Inputs
        ↓
Prediction
        ↓
Availability Percentage
```

---

## 👨‍💻 Author

**Sanjay**

Machine Learning Mini Project

---

## 📜 License

This project is intended for educational and academic purposes.
