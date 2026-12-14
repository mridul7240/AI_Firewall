from data_loader import load_training_data
from preprocessing import fit_preprocessor, transform_data, save_preprocessor
from environment import AIFirewallEnv

from stable_baselines3 import DQN


print("===================================")
print(" AI FIREWALL - DQN TRAINING")
print("===================================")


# 1. Load training dataset
print("\n[1/5] Loading training dataset...")

data = load_training_data()

print("Training records:", len(data))


# 2. Create preprocessing pipeline
print("\n[2/5] Creating preprocessing pipeline...")

preprocessor = fit_preprocessor(data)


# 3. Transform training data
print("\n[3/5] Transforming training data...")

features = transform_data(data, preprocessor)

labels = data["label"].values

print("Processed feature shape:", features.shape)


# 4. Create firewall environment
print("\n[4/5] Creating firewall environment...")

env = AIFirewallEnv(features, labels)

print("Action space:", env.action_space)
print("Observation space:", env.observation_space)


# 5. Create and train DQN
print("\n[5/5] Creating DQN agent...")

model = DQN(
    policy="MlpPolicy",
    env=env,
    learning_rate=0.0001,
    buffer_size=50000,
    learning_starts=1000,
    batch_size=32,
    gamma=0.99,
    train_freq=4,
    target_update_interval=1000,
    verbose=1
)


print("\nStarting DQN training...")

model.learn(
    total_timesteps=100000
)


# Save model
model.save("models/dqn_firewall")

# Save preprocessing pipeline
save_preprocessor(
    preprocessor,
    "models/preprocessor.pkl"
)


print("\n===================================")
print(" TRAINING COMPLETED")
print("===================================")

print("\nDQN model saved to:")
print("models/dqn_firewall.zip")

print("\nPreprocessor saved to:")
print("models/preprocessor.pkl")