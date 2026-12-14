from data_loader import load_testing_data
from preprocessing import load_preprocessor, transform_data
from stable_baselines3 import DQN

print("===== AI FIREWALL: SELECT DATASET ROWS =====")

# Load dataset
data = load_testing_data()

# Display available rows
print("\nTotal records:", len(data))
print("Enter row numbers separated by commas.")
print("Example: 1, 5, 10")

user_input = input("\nSelect rows: ")
row_numbers = [int(x.strip()) for x in user_input.split(",")]

# Validate row numbers
if any(n < 1 or n > len(data) for n in row_numbers):
    print("Invalid row number. Please run again.")
    raise SystemExit

# Load trained model and preprocessor
preprocessor = load_preprocessor("models/preprocessor.pkl")
model = DQN.load("models/dqn_firewall")

# Select records and prepare features
selected_data = data.iloc[[n - 1 for n in row_numbers]]
features = transform_data(selected_data, preprocessor)

# Predict each selected record
print("\n===== FIREWALL PREDICTIONS =====")

for i, (_, record) in enumerate(selected_data.iterrows()):
    action, _ = model.predict(features[i], deterministic=True)

    prediction = "BLOCK" if int(action) == 1 else "ALLOW"
    actual = "ATTACK" if record["label"] == 1 else "NORMAL"
    result = "CORRECT" if int(action) == int(record["label"]) else "INCORRECT"

    print(f"\nDataset row: {row_numbers[i]}")
    print("Firewall prediction:", prediction)
    print("Actual traffic type:", actual)
    print("Result:", result)

print("\n===== CHECK COMPLETED =====")