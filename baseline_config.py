N_SPLITS = 5
SEED = 42

TFIDF_PARAMS = {
    "ngram_range": (1, 2),
    "min_df": 2,
    "max_features": 10_000,
    "sublinear_tf": True,
    "norm": "l2",
}

LOGISTIC_PARAMS = {
    "C": 1.0,
    "solver": "liblinear",
    "max_iter": 2000,
}
