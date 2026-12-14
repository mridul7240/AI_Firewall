from data_loader import load_training_data
from preprocessing import fit_preprocessor, transform_data
from environment import AIFirewallEnv


print("Loading training data...")

data = load_training_data()

print("Preparing features...")

preprocessor = fit_preprocessor(data)

features = transform_data(data.head(10), preprocessor)
labels = data["label"].head(10).values

print("Creating firewall environment...")

env = AIFirewallEnv(features, labels)

observation, info = env.reset()

print("\nEnvironment created successfully.")

print("Observation shape:")
print(observation.shape)

print("\nAction space:")
print(env.action_space)

print("\nObservation space:")
print(env.observation_space)

print("\nTesting ALLOW action...")

observation, reward, terminated, truncated, info = env.step(0)

print("Action: ALLOW")
print("True label:", info["true_label"])
print("Reward:", reward)
print("Terminated:", terminated)

print("\nEnvironment test completed successfully!")