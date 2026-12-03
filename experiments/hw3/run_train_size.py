import json
from pathlib import Path

import click
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from sklearn.model_selection import train_test_split

from experiments.hw2.common import load_frozen_encoder
from experiments.hw2.run_distilbert_mlp import fit_mlp
from science_exam.config import KAGGLE_TRAIN, OPTIONS, ROOT
from science_exam.datasets import DATA_DIR, split_filename
from science_exam.evaluation import evaluate_test
from science_exam.models.choice_mlp import MLP_PARAMS, predict_scores
from science_exam.preprocessing import prepare_scillm_data


REFERENCE = ROOT / "results" / "distilbert_mlp"
METHOD = "answer_only"
PERCENTAGES = (25, 50, 75)


def nested_subsets(train, seed):
    positions = np.arange(len(train))
    subsets = {}
    for percent in reversed(PERCENTAGES):
        positions, _ = train_test_split(
            positions, train_size=len(train) * percent // 100,
            stratify=train["answer"].iloc[positions], random_state=seed,
        )
        subsets[percent] = np.sort(positions)
    return subsets


def pooled_metrics(directory, percent, train_questions):
    frame = pd.read_csv(directory / "metrics.csv").set_index(["source", "method"])
    row = frame.loc[("combined", METHOD)]
    return {"train_percent": percent, "train_questions": train_questions, "test_questions": int(row["questions"]),
            "map_at_3": row["map_at_3"], "accuracy_at_1": row["accuracy_at_1"]}


def plot_train_size(metrics, path):
    figure = Figure(figsize=(7, 4), layout="constrained")
    axis = figure.subplots()
    for column, label in [("map_at_3", "MAP@3"), ("accuracy_at_1", "Accuracy@1")]:
        axis.plot(metrics["train_percent"], metrics[column], marker="o", label=label)
    axis.set(title="DistilBERT + MLP · только ответ", xlabel="Доля обучающей выборки SciLLM, %",
             ylabel="Значение метрики", xticks=metrics["train_percent"])
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    figure.savefig(path, dpi=180)


@click.command(help="Train on nested SciLLM subsets and compare with the full-data HW2 experiment.")
@click.option("--device", type=click.Choice(["mps", "cpu", "cuda"]), default="mps", show_default=True)
@click.option("--output", type=click.Path(path_type=Path, file_okay=False),
              default=ROOT / "results" / "hw3_train_size", show_default=True)
def main(device, output):
    reference = json.loads((REFERENCE / "run.json").read_text())
    seed = reference["seed"]
    data = prepare_scillm_data(DATA_DIR / split_filename("train"), DATA_DIR / split_filename("test"),
                               KAGGLE_TRAIN, reference["test_folds_requested"])
    for key in ("sha256", "train_questions", "test_questions", "split_seed", "near_duplicate_cosine"):
        if data.metadata[key] != reference[key]:
            raise click.ClickException(f"Data differ from the 100% reference: {key}.")
    keys = ["source", "id", "answer", "fold"]
    original = pd.read_csv(REFERENCE / "predictions.csv", usecols=[*keys, "method"])
    reference_test = original.loc[original["method"] == METHOD, keys].reset_index(drop=True)
    if not data.test[keys].reset_index(drop=True).equals(reference_test):
        raise click.ClickException("Test questions, their order, labels or folds differ from HW2.")
    if MLP_PARAMS != reference["mlp"]:
        raise click.ClickException("The MLP configuration differs from HW2.")
    full_metrics = pooled_metrics(REFERENCE, 100, len(data.train))
    encoder = load_frozen_encoder(reference["distilbert"]["batch_size"], device, None, seed)
    for key in ("checkpoint", "revision", "max_length", "pooling", "normalization", "frozen"):
        if encoder.config[key] != reference["distilbert"][key]:
            raise click.ClickException(f"Encoder differs from HW2: {key}.")

    subsets = nested_subsets(data.train, seed)
    largest = subsets[max(PERCENTAGES)]
    train = data.train.iloc[largest]
    vectors = encoder.encode(train["prompt"], train[OPTIONS], False)
    vectors = vectors.reshape(len(train), len(OPTIONS), -1)
    labels = (train["answer"].to_numpy()[:, None] == OPTIONS).argmax(axis=1)
    test_vectors = encoder.encode(data.test["prompt"], data.test[OPTIONS], False)

    rows = []
    for percent in PERCENTAGES:
        positions = subsets[percent]
        selected = np.searchsorted(largest, positions) if percent != max(PERCENTAGES) else slice(None)
        directory = output / f"train_{percent}"
        directory.mkdir(parents=True, exist_ok=True)
        click.echo(f"Training on {percent}%: {len(positions)} questions, seed {seed}")
        history = []
        subset_vectors = vectors[selected].reshape(-1, vectors.shape[-1])
        head = fit_mlp(subset_vectors, labels[selected], encoder.device, seed, METHOD, history)
        del subset_vectors
        scores = predict_scores(head, test_vectors, encoder.device)
        evaluate_test(data.test, {METHOD: scores}, seed, directory)
        data.train.iloc[positions][["source", "id"]].to_csv(directory / "train_ids.csv", index=False)
        pd.DataFrame(history).to_csv(directory / "history.csv", index=False)
        rows.append(pooled_metrics(directory, percent, len(positions)))

    metrics = pd.DataFrame([*rows, full_metrics])
    metrics.to_csv(output / "metrics_by_size.csv", index=False)
    plot_train_size(metrics, output / "metrics_by_size.png")
    config = {"method": METHOD, "seed": seed, "sampling": "nested, stratified by correct option",
              "distilbert": encoder.config, "mlp": MLP_PARAMS, "data": data.metadata,
              "full_data_reference": str(REFERENCE.relative_to(ROOT))}
    (output / "train_size_config.json").write_text(json.dumps(config, indent=2) + "\n")
    click.echo(metrics.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    click.echo(f"График: {output / 'metrics_by_size.png'}")


if __name__ == "__main__":
    main()
