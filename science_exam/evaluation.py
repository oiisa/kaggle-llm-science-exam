import click
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from science_exam.config import OPTIONS, SPLIT_SEED


def rank_predictions(valid, scores, tie_break, *, binary_probabilities=False):
    order = np.lexsort((tie_break, -scores), axis=1)
    ranked = np.array(OPTIONS)[order]
    rank = (ranked == valid["answer"].to_numpy()[:, None]).argmax(axis=1) + 1
    result = pd.DataFrame({
        "id": valid["id"],
        "answer": valid["answer"],
        "prediction": [" ".join(row[:3]) for row in ranked],
        "ap_at_3": np.where(rank <= 3, 1 / rank, 0.0),
        "correct_at_1": rank == 1,
    })
    if binary_probabilities:
        targets = valid["answer"].to_numpy()[:, None] == OPTIONS
        observed_probability = np.where(targets, scores, 1 - scores)
        result["binary_log_loss"] = -np.log(observed_probability.clip(np.finfo(scores.dtype).eps, 1)).mean(axis=1)
    return result


def assign_test_folds(questions, folds):
    n_splits = min(folds, len(questions))
    assignment = np.ones(len(questions), dtype=int)
    if n_splits > 1:
        labels = questions["answer"]
        if labels.value_counts().max() < n_splits:
            labels = np.zeros(len(questions), dtype=int)
        splitter = StratifiedKFold(n_splits, shuffle=True, random_state=SPLIT_SEED)
        for fold, (_, indices) in enumerate(splitter.split(questions, labels), 1):
            assignment[indices] = fold
    return questions.assign(fold=assignment)


def write_test_metrics(predictions, output):
    pooled = predictions.assign(source="combined")
    metric_fields = dict(
        questions=("id", "size"), map_at_3=("ap_at_3", "mean"), accuracy_at_1=("correct_at_1", "mean")
    )
    if "binary_log_loss" in pooled:
        metric_fields["binary_log_loss"] = ("binary_log_loss", "mean")
    fold_metrics = pooled.groupby(["source", "method", "fold"]).agg(**metric_fields)
    fold_summary = fold_metrics.groupby(level=["source", "method"]).agg(
        folds=("questions", "size"),
        map_at_3_fold_mean=("map_at_3", "mean"), map_at_3_fold_sd=("map_at_3", "std"),
        accuracy_at_1_fold_mean=("accuracy_at_1", "mean"), accuracy_at_1_fold_sd=("accuracy_at_1", "std"),
    )
    metrics = pooled.groupby(["source", "method"], sort=False).agg(**metric_fields).join(fold_summary)
    metrics.to_csv(output / "metrics.csv")
    fold_metrics.to_csv(output / "fold_metrics.csv")
    (output / "kaggle_metrics.csv").unlink(missing_ok=True)
    return metrics, fold_metrics


def evaluate_test(test, scores_by_method, seed, output, *, binary_probabilities=False):
    tie_break = np.random.default_rng(seed).random((len(test), len(OPTIONS)))
    predictions = pd.concat([
        rank_predictions(test, scores, tie_break, binary_probabilities=binary_probabilities)
        .assign(source=test["source"], fold=test["fold"], method=method)
        for method, scores in scores_by_method.items()
    ], ignore_index=True)
    predictions.to_csv(output / "predictions.csv", index=False)
    metrics, fold_metrics = write_test_metrics(predictions, output)
    click.echo("\nSciLLM test + Kaggle by fold")
    click.echo(fold_metrics.round(4).to_string())
    click.echo("\nSciLLM test + Kaggle overall (sample SD across folds)")
    click.echo(metrics.round(4).to_string())
    return fold_metrics
