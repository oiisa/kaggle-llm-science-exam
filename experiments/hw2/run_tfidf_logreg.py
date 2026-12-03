import click
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from experiments.hw2.common import INPUT_METHODS, experiment_command, save_results
from science_exam.config import LOGISTIC_PARAMS, OPTIONS, TFIDF_PARAMS
from science_exam.preprocessing import pair_texts, prepare_scillm_data


@experiment_command("scillm_combined_test", help="Train the TF-IDF + logistic regression baseline on SciLLM.")
def main(scillm_train, scillm_test, kaggle_test, folds, seed, output):
    data = prepare_scillm_data(scillm_train, scillm_test, kaggle_test, folds)
    targets = (data.train["answer"].to_numpy()[:, None] == OPTIONS).ravel()
    weights = np.full(targets.size, 1 / len(OPTIONS))
    scores = {}
    for method, include_question in INPUT_METHODS:
        click.echo(f"Training TF-IDF + logistic regression ({method})")
        vectorizer = TfidfVectorizer(**TFIDF_PARAMS)
        train_features = vectorizer.fit_transform(pair_texts(data.train, include_question))
        model = LogisticRegression(random_state=seed, **LOGISTIC_PARAMS)
        model.fit(train_features, targets, sample_weight=weights)

        test_features = vectorizer.transform(pair_texts(data.test, include_question))
        scores[method] = model.predict_proba(test_features)[:, 1].reshape(len(data.test), len(OPTIONS))

    save_results(output, data, scores, seed, {
        "encoder": "tfidf", "tfidf": TFIDF_PARAMS,
        "classifier": "logreg", "logistic_regression": LOGISTIC_PARAMS,
    })


if __name__ == "__main__":
    main()
