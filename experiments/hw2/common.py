import json
from pathlib import Path

import click
import pandas as pd

from science_exam.config import KAGGLE_TRAIN, N_SPLITS, ROOT, SEED
from science_exam.datasets import DATA_DIR, split_filename
from science_exam.evaluation import evaluate_test
from science_exam.plots import save_method_plot


INPUT_METHODS = (("question_answer", True), ("answer_only", False))


def load_frozen_encoder(batch_size, device, model_path, seed):
    from science_exam.models.bert_embeddings import FrozenDistilBert

    return FrozenDistilBert(batch_size, device, model_path, seed=seed)


def save_results(output, data, scores_by_method, seed, model_metadata, history=None):
    output.mkdir(parents=True, exist_ok=True)
    is_logreg = model_metadata["classifier"] == "logreg"
    folds = evaluate_test(data.test, scores_by_method, seed, output, binary_probabilities=is_logreg)
    data.test_audit.to_csv(output / "screening.csv", index=False)
    data.train_audit.to_csv(output / "train_screening.csv", index=False)
    metadata = {"seed": seed, **data.metadata, **model_metadata}
    (output / "run.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    fold_title = "Логистическая регрессия" if is_logreg else "MLP"
    save_method_plot(folds.reset_index(), step="fold", title=fold_title, path=output / "fold_metrics.png")
    if history:
        frame = pd.DataFrame(history)
        frame.to_csv(output / "history.csv", index=False)
        save_method_plot(frame.rename(columns=lambda column: column.removeprefix("train_")), step="epoch",
                         title="Обучение MLP на SciLLM", loss_label="Кросс-энтропия",
                         path=output / "training_curves.png")


CLI_SETTINGS = {"help_option_names": ["-h", "--help"], "show_default": True}


def data_options(output):
    file_type = click.Path(exists=True, dir_okay=False, path_type=Path)
    return [
        click.Option(["--scillm-train"], type=file_type, default=DATA_DIR / split_filename("train"),
                     help="SciLLM training Parquet."),
        click.Option(["--scillm-test", "--test-file"], type=file_type, default=DATA_DIR / split_filename("test"),
                     help="SciLLM test Parquet."),
        click.Option(["--kaggle-test", "--train-file"], type=file_type, default=KAGGLE_TRAIN,
                     help="Labeled Kaggle CSV used only for evaluation."),
        click.Option(["--folds"], type=click.IntRange(min=2), default=N_SPLITS,
                     help="Number of folds in the combined SciLLM test + Kaggle set."),
        click.Option(["--seed"], type=int, default=SEED, help="Seed for the model and tied predictions."),
        click.Option(["--output"], type=click.Path(file_okay=False, path_type=Path), default=output,
                     help="Results directory for this experiment."),
    ]


def bert_options():
    return [
        click.Option(["--batch-size"], type=click.IntRange(min=1), default=32, help="Pairs per encoder batch."),
        click.Option(["--device"], type=click.Choice(["auto", "cpu", "mps", "cuda"]), default="auto",
                     help="Device for DistilBERT and the MLP when used."),
    ]


def checkpoint_option(default=None):
    return click.Option(["--model-path"], type=click.Path(exists=True, file_okay=False, path_type=Path),
                        default=default, help="Directory containing the local DistilBERT checkpoint.")


def experiment_command(result_dir, *, bert=False, checkpoint=None, help=None):
    params = data_options(ROOT / "results" / result_dir)
    if bert:
        params.extend(bert_options())
    if checkpoint is not None:
        params.append(checkpoint_option(checkpoint))
    return click.command(result_dir, params=params, context_settings=CLI_SETTINGS, help=help)
