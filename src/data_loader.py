import pandas as pd

TRAIN_PATH = "data/UNSW_NB15_training-set.csv"
TEST_PATH = "data/UNSW_NB15_testing-set.csv"


def load_training_data():
    return pd.read_csv(TRAIN_PATH)


def load_testing_data():
    return pd.read_csv(TEST_PATH)


if __name__ == "__main__":

    print("Loading training dataset...")
    train = load_training_data()

    print("Loading testing dataset...")
    test = load_testing_data()

    print("\n==============================")
    print("AI FIREWALL DATASET INSPECTION")
    print("==============================")

    print("\nTraining dataset shape:")
    print(train.shape)

    print("\nTesting dataset shape:")
    print(test.shape)

    print("\nTraining columns:")
    print(train.columns.tolist())

    print("\nTraining label distribution:")
    print(train["label"].value_counts())

    print("\nTesting label distribution:")
    print(test["label"].value_counts())