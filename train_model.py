import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# ==========================================
# STEP 1: Load Dataset
# ==========================================
df = pd.read_csv("smart_parking_usage_occupancy_analytics.csv")

print("Dataset Preview:")
print(df.head())

print("\nDataset Information:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum())

# ==========================================
# STEP 2: Remove Invalid Records
# ==========================================
df = df[
    (df['occupancy_rate_percent'] >= 0) &
    (df['occupancy_rate_percent'] <= 100)
]

print("\nRemaining rows after cleaning:", len(df))

# ==========================================
# STEP 3: Convert Date and Time
# ==========================================
df['date_time'] = pd.to_datetime(
    df['date_time'],
    format='%d-%m-%Y %H:%M'
)

df['hour'] = df['date_time'].dt.hour
df['day_of_week'] = df['date_time'].dt.dayofweek
df['month'] = df['date_time'].dt.month

# ==========================================
# STEP 4: Create Target Variable
# ==========================================
df['availability_percent'] = (
    100 - df['occupancy_rate_percent']
)

df['availability_percent'] = df[
    'availability_percent'
].clip(0, 100)

# ==========================================
# STEP 5: Select Features
# ==========================================
features = [
    'zone',
    'vehicle_type',
    'hour',
    'day_of_week',
    'month',
    'total_slots',
    'entry_count',
    'exit_count',
    'avg_parking_duration_minutes',
    'parking_fee_collected'
]

X = df[features]

y = df['availability_percent']

# ==========================================
# STEP 6: Encode Categorical Features
# ==========================================
X = pd.get_dummies(
    X,
    columns=['zone', 'vehicle_type'],
    drop_first=True
)

# ==========================================
# STEP 7: Train-Test Split
# ==========================================
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ==========================================
# STEP 8: Train Random Forest Model
# ==========================================
model = RandomForestRegressor(
    n_estimators=200,
    max_depth=10,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42
)

model.fit(X_train, y_train)

# ==========================================
# STEP 9: Evaluate Model
# ==========================================
predictions = model.predict(X_test)

print("\nModel Performance")
print("--------------------")
print("MAE :", mean_absolute_error(y_test, predictions))
print("R²  :", r2_score(y_test, predictions))

# ==========================================
# STEP 10: Save Model
# ==========================================
joblib.dump(model, "parking_model.pkl")
joblib.dump(X.columns, "model_columns.pkl")

print("\nModel saved successfully!")
print("Files Created:")
print("- parking_model.pkl")
print("- model_columns.pkl")