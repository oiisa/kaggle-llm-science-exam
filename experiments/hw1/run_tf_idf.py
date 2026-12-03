import json
from pathlib import Path

import click
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from science_exam.config import KAGGLE_TRAIN, LOGISTIC_PARAMS, N_SPLITS, OPTIONS, ROOT, SEED, SPLIT_SEED, TFIDF_PARAMS
from science_exam.evaluation import rank_predictions
from science_exam.plots import save_method_plot
from science_exam.preprocessing import pair_texts


@click.command(context_settings={"help_option_names": ["-h", "--help"], "show_default": True})
@click.option("--folds", type=click.IntRange(min=2), default=N_SPLITS, help="Number of CV folds.")
@click.option("--seed", type=int, default=SEED, help="Seed for the model and tied predictions.")
@click.option(
    "--data", type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=KAGGLE_TRAIN, help="Labeled questions CSV.",
)
@click.option(
    "--output", type=click.Path(file_okay=False, path_type=Path),
    default=ROOT / "results/cv", help="Directory for predictions and fold metrics.",
)
def main(folds: int, seed: int, data: Path, output: Path):
    questions = pd.read_csv(data)

    splitter = StratifiedKFold(folds, shuffle=True, random_state=SPLIT_SEED)
    tie_break = np.random.default_rng(seed).random((len(questions), len(OPTIONS)))
    predictions = []
    for fold, (train_idx, valid_idx) in enumerate(splitter.split(questions, questions["answer"]), 1):
        train, valid = questions.iloc[train_idx], questions.iloc[valid_idx]
        targets = (train["answer"].to_numpy()[:, None] == OPTIONS).ravel()
        pair_weights = np.full(targets.size, 1 / len(OPTIONS))
        for method, include_question in [("question_answer", True), ("answer_only", False)]:
            tfidf = TfidfVectorizer(**TFIDF_PARAMS)
            train_features = tfidf.fit_transform(pair_texts(train, include_question))
            valid_features = tfidf.transform(pair_texts(valid, include_question))

            model = LogisticRegression(random_state=seed, **LOGISTIC_PARAMS)
            model.fit(train_features, targets, sample_weight=pair_weights)
            scores = model.predict_proba(valid_features)[:, 1].reshape(len(valid), len(OPTIONS))
            result = rank_predictions(valid, scores, tie_break[valid_idx], binary_probabilities=True)
            predictions.append(result.assign(fold=fold, method=method))

    oof = pd.concat(predictions, ignore_index=True)
    metrics = oof.groupby(["fold", "method"]).agg(
        questions=("id", "size"), map_at_3=("ap_at_3", "mean"), accuracy=("correct_at_1", "mean"),
        binary_log_loss=("binary_log_loss", "mean"),
    )
    output.mkdir(parents=True, exist_ok=True)
    oof.to_csv(output / "predictions.csv", index=False)
    metrics.to_csv(output / "fold_metrics.csv")
    settings = {"seed": seed, "split_seed": SPLIT_SEED, "folds": folds}
    (output / "run.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    save_method_plot(metrics.reset_index().rename(columns={"accuracy": "accuracy_at_1"}),
                     step="fold", title="TF-IDF и логрег · кросс-валидация на Kaggle",
                     path=output / "fold_metrics.png")
    print(metrics.round(4).to_string())
    print("\nMean and sample SD across folds")
    print(metrics.groupby("method")[["map_at_3", "accuracy"]].agg(["mean", "std"]).round(4))
    paired = oof.pivot(index="id", columns="method", values="ap_at_3")
    delta = paired["question_answer"] - paired["answer_only"]
    print(f"\nMean paired AP@3 change with question: {delta.mean():+.4f}")
    print(f"Improved: {(delta > 0).sum()}, decreased: {(delta < 0).sum()}, tied: {(delta == 0).sum()}")
    print(f"\nResults: {output}")


if __name__ == "__main__":
    main()
