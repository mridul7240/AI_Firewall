NUMERICAL_FEATURES = [
    "dur",
    "spkts",
    "dpkts",
    "sbytes",
    "dbytes",
    "rate",
    "sttl",
    "dttl",
    "sload",
    "dload",
    "sloss",
    "dloss",
    "sinpkt",
    "dinpkt"
]

CATEGORICAL_FEATURES = [
    "proto",
    "state"
]

TARGET_COLUMN = "label"

IGNORED_COLUMNS = [
    "id",
    "attack_cat"
]


def get_feature_columns():
    return NUMERICAL_FEATURES + CATEGORICAL_FEATURES