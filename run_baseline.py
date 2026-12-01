from pathlib import Path

import click
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline

from baseline_config import LOGISTIC_PARAMS, N_SPLITS, SEED, TFIDF_PARAMS


ROOT = Path(__file__).resolve().parent
OPTIONS = list("ABCDE")


def pair_texts(questions, include_question):
    candidates = questions[OPTIONS]
    if include_question:
        candidates = candidates.radd(questions["prompt"] + " [SEP] ", axis="index")
    return candidates.to_numpy().ravel()


def evaluate_fold(train, valid, include_question, seed, tie_break):
    model = make_pipeline(
        TfidfVectorizer(**TFIDF_PARAMS),
        LogisticRegression(random_state=seed, **LOGISTIC_PARAMS),
    )
    targets = (train["answer"].to_numpy()[:, None] == OPTIONS).ravel()
    model.fit(
        pair_texts(train, include_question),
        targets,
        logisticregression__sample_weight=np.full(len(targets), 1 / len(OPTIONS)),
    )
    scores = model.predict_proba(pair_texts(valid, include_question))[:, 1]
    scores = scores.reshape(len(valid), len(OPTIONS))
    order = np.lexsort((tie_break, -scores), axis=1)
    ranked = np.array(OPTIONS)[order]
    rank = (ranked == valid["answer"].to_numpy()[:, None]).argmax(axis=1) + 1
    return pd.DataFrame({
        "id": valid["id"],
        "answer": valid["answer"],
        "prediction": [" ".join(row[:3]) for row in ranked],
        "ap_at_3": np.where(rank <= 3, 1 / rank, 0.0),
        "correct_at_1": rank == 1,
    })


@click.command(context_settings={"help_option_names": ["-h", "--help"], "show_default": True})
@click.option("--folds", type=click.IntRange(min=2), default=N_SPLITS, help="Number of CV folds.")
@click.option("--seed", type=int, default=SEED, help="Random seed.")
@click.option(
    "--data", type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=ROOT / "data/train.csv", help="Labeled questions CSV.",
)
@click.option(
    "--output", type=click.Path(file_okay=False, path_type=Path),
    default=ROOT / "results/cv", help="Directory for predictions and fold metrics.",
)
def main(folds: int, seed: int, data: Path, output: Path):
    questions = pd.read_csv(data)
    if not questions["id"].is_unique or not questions["answer"].isin(OPTIONS).all():
        raise ValueError("Each question needs a unique id and an answer in A–E.")

    splitter = StratifiedKFold(folds, shuffle=True, random_state=seed)
    tie_break = np.random.default_rng(seed).random((len(questions), len(OPTIONS)))
    predictions = []
    for fold, (train_idx, valid_idx) in enumerate(splitter.split(questions, questions["answer"]), 1):
        train, valid = questions.iloc[train_idx], questions.iloc[valid_idx]
        for method, include_question in [("question_answer", True), ("answer_only", False)]:
            result = evaluate_fold(train, valid, include_question, seed, tie_break[valid_idx])
            predictions.append(result.assign(fold=fold, method=method))

    oof = pd.concat(predictions, ignore_index=True)
    metrics = oof.groupby(["fold", "method"]).agg(
        questions=("id", "size"), map_at_3=("ap_at_3", "mean"), accuracy=("correct_at_1", "mean")
    )
    output.mkdir(parents=True, exist_ok=True)
    oof.to_csv(output / "predictions.csv", index=False)
    metrics.to_csv(output / "fold_metrics.csv")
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
