import pandas as pd
import joblib

# Load saved model
model = joblib.load("parking_model.pkl")
columns = joblib.load("model_columns.pkl")

# ==========================
# USER INPUTS
# ==========================

# zone = "Mall"
# vehicle_type = "Car"
# hour = 10
# day_of_week = 2      # Wednesday
# month = 6

# total_slots = 150
# entry_count = 45
# exit_count = 30
# avg_parking_duration_minutes = 60
# parking_fee_collected = 3500

zone = input("Enter Zone (Mall/Hospital/Office): ")
vehicle_type = input("Enter Vehicle Type: ")

hour = int(input("Enter Hour (0-23): "))
day_of_week = int(input("Enter Day of Week (0=Mon ... 6=Sun): "))
month = int(input("Enter Month (1-12): "))

total_slots = int(input("Enter Total Slots: "))
entry_count = int(input("Enter Entry Count: "))
exit_count = int(input("Enter Exit Count: "))

avg_parking_duration_minutes = int(
    input("Enter Avg Parking Duration (minutes): ")
)

parking_fee_collected = float(
    input("Enter Parking Fee Collected: ")
)

# ==========================
# CREATE INPUT DATAFRAME
# ==========================

sample = {
    'zone': zone,
    'vehicle_type': vehicle_type,
    'hour': hour,
    'day_of_week': day_of_week,
    'month': month,
    'total_slots': total_slots,
    'entry_count': entry_count,
    'exit_count': exit_count,
    'avg_parking_duration_minutes': avg_parking_duration_minutes,
    'parking_fee_collected': parking_fee_collected
}

input_df = pd.DataFrame([sample])

# Encode categorical values
input_df = pd.get_dummies(
    input_df,
    columns=['zone', 'vehicle_type']
)

# Match training columns
input_df = input_df.reindex(
    columns=columns,
    fill_value=0
)

# Predict
prediction = model.predict(input_df)[0]

# Keep within 0–100
prediction = max(0, min(100, prediction))

# Display
print("\n===== PARKING AVAILABILITY RESULT =====")

print(f"Zone                     : {zone}")
print(f"Vehicle Type             : {vehicle_type}")
print(f"Hour                     : {hour}")
print(f"Day of Week              : {day_of_week}")
print(f"Month                    : {month}")

print("\nPrediction")

print(f"Availability Percentage  : {prediction:.2f}%")

if prediction >= 70:
    print("Status                   : High Availability")
    print("Message                  : Parking is likely available.")

elif prediction >= 30:
    print("Status                   : Moderate Availability")
    print("Message                  : Parking availability is moderate.")

else:
    print("Status                   : Low Availability")
    print("Message                  : Parking may be difficult to find.")