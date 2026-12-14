from data_loader import load_testing_data
from preprocessing import load_preprocessor, transform_data

from stable_baselines3 import DQN

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)


print("===================================")
print(" AI FIREWALL - MODEL EVALUATION")
print("===================================")


# 1. Load testing data
print("\n[1/5] Loading testing dataset...")

data = load_testing_data()

print("Testing records:", len(data))


# 2. Load preprocessing pipeline
print("\n[2/5] Loading preprocessor...")

preprocessor = load_preprocessor(
    "models/preprocessor.pkl"
)


# 3. Transform testing features
print("\n[3/5] Transforming testing data...")

features = transform_data(
    data,
    preprocessor
)

true_labels = data["label"].values

print("Processed feature shape:", features.shape)


# 4. Load trained DQN
print("\n[4/5] Loading trained DQN...")

model = DQN.load(
    "models/dqn_firewall"
)

print("Model loaded successfully!")


# 5. Generate predictions
print("\n[5/5] Generating predictions...")

predictions = []

for observation in features:

    action, _ = model.predict(
        observation,
        deterministic=True
    )

    predictions.append(int(action))


# Convert predictions to list
predictions = list(predictions)


# Calculate metrics
accuracy = accuracy_score(
    true_labels,
    predictions
)

precision = precision_score(
    true_labels,
    predictions,
    zero_division=0
)

recall = recall_score(
    true_labels,
    predictions,
    zero_division=0
)

f1 = f1_score(
    true_labels,
    predictions,
    zero_division=0
)


# Confusion matrix
tn, fp, fn, tp = confusion_matrix(
    true_labels,
    predictions
).ravel()


# Error rates
false_positive_rate = fp / (fp + tn)

false_negative_rate = fn / (fn + tp)


print("\n===================================")
print(" EVALUATION RESULTS")
print("===================================")

print(f"\nAccuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1 Score:  {f1:.4f}")

print("\nConfusion Matrix:")
print(confusion_matrix(true_labels, predictions))

print("\nClassification counts:")

print("True Negatives :", tn)
print("False Positives:", fp)
print("False Negatives:", fn)
print("True Positives :", tp)

print("\nError rates:")

print(f"False Positive Rate: {false_positive_rate:.4f}")
print(f"False Negative Rate: {false_negative_rate:.4f}")


print("\nPrediction distribution:")

print("ALLOW:", predictions.count(0))
print("BLOCK:", predictions.count(1))

print("\n===================================")
print(" EVALUATION COMPLETED")
print("===================================")