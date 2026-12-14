from data_loader import load_training_data
from preprocessing import fit_preprocessor, transform_data


print("Loading training data...")

data = load_training_data()

print("Creating preprocessing pipeline...")

preprocessor = fit_preprocessor(data)

print("Transforming first 5 records...")

processed = transform_data(
    data.head(5),
    preprocessor
)

print("\nOriginal data shape:")
print(data.head(5).shape)

print("\nProcessed data shape:")
print(processed.shape)

print("\nFirst processed record:")
print(processed[0])

print("\nPreprocessing successful!")