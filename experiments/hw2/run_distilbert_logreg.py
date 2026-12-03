import click
import numpy as np
from sklearn.linear_model import LogisticRegression

from experiments.hw2.common import INPUT_METHODS, experiment_command, load_frozen_encoder, save_results
from science_exam.config import LOGISTIC_PARAMS, OPTIONS
from science_exam.preprocessing import prepare_scillm_data


def run_distilbert_logreg(scillm_train, scillm_test, kaggle_test, folds, seed, output, batch_size, device,
                         model_path=None):
    encoder = load_frozen_encoder(batch_size, device, model_path, seed)
    data = prepare_scillm_data(scillm_train, scillm_test, kaggle_test, folds)
    train, test = data.train, data.test
    targets = (train["answer"].to_numpy()[:, None] == OPTIONS).ravel()
    weights = np.full(targets.size, 1 / len(OPTIONS))

    scores = {}
    for method, include_question in INPUT_METHODS:
        click.echo(f"Training DistilBERT + logistic regression ({method})")
        model = LogisticRegression(random_state=seed, **LOGISTIC_PARAMS)
        train_features = encoder.encode(train["prompt"], train[OPTIONS], include_question)
        model.fit(train_features, targets, sample_weight=weights)
        del train_features

        test_features = encoder.encode(test["prompt"], test[OPTIONS], include_question)
        scores[method] = model.predict_proba(test_features)[:, 1].reshape(len(test), len(OPTIONS))

    save_results(output, data, scores, seed, {
        "encoder": "distilbert", "distilbert": encoder.config,
        "classifier": "logreg", "logistic_regression": LOGISTIC_PARAMS,
    })


main = experiment_command("distilbert_logreg", bert=True)(run_distilbert_logreg)


if __name__ == "__main__":
    main()
