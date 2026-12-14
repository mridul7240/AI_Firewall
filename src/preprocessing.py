import joblib

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from features import NUMERICAL_FEATURES, CATEGORICAL_FEATURES


def create_preprocessor():

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numerical",
                StandardScaler(),
                NUMERICAL_FEATURES
            ),
            (
                "categorical",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False
                ),
                CATEGORICAL_FEATURES
            )
        ]
    )

    return preprocessor


def fit_preprocessor(training_data):

    X_train = training_data[
        NUMERICAL_FEATURES + CATEGORICAL_FEATURES
    ]

    preprocessor = create_preprocessor()

    preprocessor.fit(X_train)

    return preprocessor


def transform_data(data, preprocessor):

    X = data[
        NUMERICAL_FEATURES + CATEGORICAL_FEATURES
    ]

    return preprocessor.transform(X)


def save_preprocessor(preprocessor, path):

    joblib.dump(preprocessor, path)


def load_preprocessor(path):

    return joblib.load(path)