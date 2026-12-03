import json
from pathlib import Path
from tempfile import TemporaryDirectory

import click
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from experiments.hw2.common import INPUT_METHODS, experiment_command, load_frozen_encoder, save_results
from science_exam.config import LOGISTIC_PARAMS, OPTIONS, SCIQ_CHECKPOINT, SPLIT_SEED
from science_exam.datasets import SCIQ_DIR, SCIQ_REVISION, SCIQ_SHA256, sha256, split_filename
from science_exam.preprocessing import NEAR_DUPLICATE_COSINE, prepare_scillm_data, screen_against
from science_exam.plots import save_metric_plot


CHOICES = list("ABCD")


def read_sciq(path, source):
    columns = ["correct_answer", "distractor1", "distractor2", "distractor3"]
    raw = pd.read_parquet(path, columns=["question", *columns]).reset_index(drop=True)
    answers = raw[columns].to_numpy()
    rng = np.random.default_rng(SPLIT_SEED)
    order = rng.permuted(np.broadcast_to(np.arange(len(CHOICES)), answers.shape), axis=1)
    rows = pd.DataFrame(np.take_along_axis(answers, order, axis=1), columns=CHOICES)
    return rows.assign(id=raw.index, source=source, prompt=raw.question,
                       answer=np.array(CHOICES)[(order == 0).argmax(axis=1)])


def prepare_splits(train_file, validation_file, scillm_test, kaggle_test):
    scillm = pd.read_parquet(scillm_test, columns=["question"]).reset_index(drop=True)
    kaggle = pd.read_csv(kaggle_test, usecols=["id", "prompt"])
    protected = pd.concat([scillm.rename(columns={"question": "prompt"}).assign(id=scillm.index, source="scillm_test"),
                           kaggle.assign(source="kaggle")], ignore_index=True).dropna(subset=["prompt"])
    valid, valid_audit = screen_against(protected, read_sciq(validation_file, "sciq_validation"), CHOICES)
    protected = pd.concat([protected, valid[["prompt", "source", "id"]]], ignore_index=True)
    train, train_audit = screen_against(protected, read_sciq(train_file, "sciq_train"), CHOICES)
    if train.empty or valid.empty:
        raise click.ClickException("No eligible SciQ questions remain in one of the splits.")
    return train, valid, pd.concat([train_audit, valid_audit], ignore_index=True)


def run_epoch(rows, indices, model, tokenizer, head, *, device, max_length, batch_size, accum_steps=1, optimizer=None):
    import torch
    from torch import nn
    from science_exam.models.bert_embeddings import pooled_embeddings

    training = optimizer is not None
    model.train(training)
    head.train(training)
    total_loss = torch.zeros((), device=device)
    all_scores = []
    labels = pd.Categorical(rows["answer"], categories=CHOICES).codes.astype(np.int64)
    group_size = batch_size * accum_steps

    with torch.set_grad_enabled(training), click.progressbar(
        range(0, len(rows), group_size), label="Training" if training else "Validating"
    ) as groups:
        for start in groups:
            group = indices[start:start + group_size]
            if training:
                optimizer.zero_grad(set_to_none=True)
            for offset in range(0, len(group), batch_size):
                batch_ids = group[offset:offset + batch_size]
                batch = rows.iloc[batch_ids]
                questions = np.repeat(batch.prompt.to_numpy(), len(CHOICES)).tolist()
                answers = batch[CHOICES].to_numpy().ravel().tolist()
                embeddings = pooled_embeddings(model, tokenizer, questions, answers, device, max_length)
                logits = head(embeddings).reshape(len(batch), len(CHOICES))
                targets = torch.as_tensor(labels[batch_ids], device=device)
                loss = nn.functional.cross_entropy(logits, targets, reduction="sum")
                if training:
                    (loss / len(group)).backward()
                total_loss += loss.detach()
                all_scores.append(logits.detach())
            if training:
                nn.utils.clip_grad_norm_([*model.parameters(), *head.parameters()], 1.0, foreach=False)
                optimizer.step()

    scores = torch.cat(all_scores).cpu().numpy()
    ranked = np.argsort(-scores, axis=1, kind="stable")
    rank = (ranked == labels[indices, None]).argmax(axis=1) + 1
    return {"loss": total_loss.item() / len(rows), "map_at_3": np.where(rank <= 3, 1 / rank, 0).mean().item(),
            "accuracy_at_1": (rank == 1).mean().item()}


def sciq_training_options(command):
    for option in (
        click.option("--epochs", type=click.IntRange(min=1), default=2),
        click.option("--grad-accum", type=click.IntRange(min=1), default=4, help="Batches per optimizer update."),
        click.option("--max-length", type=click.IntRange(min=4), default=128, help="Maximum tokens per question/answer pair."),
        click.option("--learning-rate", type=click.FloatRange(min=0, min_open=True), default=2e-5, help="Encoder learning rate."),
    ):
        command = option(command)
    return command


def finetune_sciq(*, data_dir, scillm_test, kaggle_test, model_path, output, device, epochs, batch_size,
                  grad_accum, max_length, learning_rate, seed, regularization=True):
    import torch
    import transformers
    from torch import nn
    from science_exam.models.bert_embeddings import MODEL_ID, MODEL_REVISION, load_distilbert, resolve_device

    device = resolve_device(device)
    if device == "mps" and not torch.backends.mps.is_available():
        raise click.ClickException("PyTorch cannot access Apple MPS. Use an MPS-enabled environment or --device cpu.")
    if device == "cuda" and not torch.cuda.is_available():
        raise click.ClickException("CUDA is unavailable.")
    train_file, valid_file = (data_dir / split_filename(s) for s in ("train", "validation"))
    if not train_file.is_file() or not valid_file.is_file():
        raise click.ClickException("Download the train and validation files with: uv run --locked --with-requirements requirements/download.txt python scripts/downloads/download_sciq.py")
    train, valid, audit = prepare_splits(train_file, valid_file, scillm_test, kaggle_test)
    rng = np.random.default_rng(seed)
    tokenizer, model = load_distilbert(model_path, seed=seed, disable_dropout=not regularization)
    max_length = min(max_length, model.config.max_position_embeddings)
    model.to(device)
    head = nn.Linear(model.config.hidden_size, 1, bias=False).to(device)
    head_lr = 1e-3
    weight_decay = 0.01 if regularization else 0.0
    optimizer = torch.optim.AdamW([{"params": model.parameters(), "lr": learning_rate},
                                   {"params": head.parameters(), "lr": head_lr}], weight_decay=weight_decay, foreach=False)
    settings = dict(device=device, max_length=max_length, batch_size=batch_size)
    output.mkdir(parents=True, exist_ok=True)
    audit.to_csv(output / "screening.csv", index=False)
    hashes = {"train": sha256(train_file), "validation": sha256(valid_file)}
    config = {
        "dataset": "allenai/sciq", "dataset_revision": SCIQ_REVISION if hashes == SCIQ_SHA256 else None,
        "data_sha256": hashes, "protected_test_sha256": {"scillm": sha256(scillm_test), "kaggle": sha256(kaggle_test)},
        "near_duplicate_cosine": NEAR_DUPLICATE_COSINE, "train_questions": len(train), "validation_questions": len(valid),
        "initial_checkpoint": str(model_path or MODEL_ID), "initial_revision": None if model_path else MODEL_REVISION,
        "hypothesis": ("Supervised science question answering improves the frozen embeddings used by SciLLM logistic regression."
                       if regularization else
                       "Removing dropout and weight decay during SciQ fine-tuning reduces downstream MLP MAP@3."),
        "regularization": {"dropout": model.config.dropout, "attention_dropout": model.config.attention_dropout,
                           "weight_decay": weight_decay},
        "selection_metric": "SciQ validation MAP@3", "seed": seed, "choice_order_seed": SPLIT_SEED,
        "epochs": epochs, "grad_accum": grad_accum, "encoder_lr": learning_rate, "head_lr": head_lr,
        "torch": torch.__version__, "transformers": transformers.__version__, **settings,
    }
    click.echo(f"SciQ after screening: {len(train)} train, {len(valid)} validation. Device: {device}.")
    history = []
    best = -1.0
    for epoch in range(1, epochs + 1):
        click.echo(f"Epoch {epoch}/{epochs}")
        training = run_epoch(train, rng.permutation(len(train)), model, tokenizer, head,
                             optimizer=optimizer, accum_steps=grad_accum, **settings)
        validation = run_epoch(valid, np.arange(len(valid)), model, tokenizer, head, **settings)
        history.append({"epoch": epoch, **{f"train_{k}": v for k, v in training.items()},
                        **{f"validation_{k}": v for k, v in validation.items()}})
        click.echo(f"Train loss {training['loss']:.4f}, validation MAP@3 {validation['map_at_3']:.4f}.")
        if validation["map_at_3"] > best:
            best = validation["map_at_3"]
            with TemporaryDirectory(dir=output) as staging:
                model.save_pretrained(staging)
                tokenizer.save_pretrained(staging)
                for file in Path(staging).iterdir():
                    file.replace(output / file.name)
            config.update(best_epoch=epoch, best_validation_map_at_3=best)
        pd.DataFrame(history).to_csv(output / "history.csv", index=False)
        (output / "run.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    frame = pd.DataFrame(history).set_index("epoch")
    series = {label: frame.filter(like=prefix).rename(columns=lambda c: c.removeprefix(prefix)).reset_index()
              for label, prefix in [("Обучение", "train_"), ("Валидация", "validation_")]}
    save_metric_plot(series, step="epoch", title="Дообучение DistilBERT на SciQ",
                     loss_label="Кросс-энтропия", path=output / "training_curves.png")
    click.echo(f"Best epoch {config['best_epoch']}. Encoder saved to {output}")
    return config


@experiment_command(
    "distilbert_sciq_logreg", bert=True,
    help="Fine-tune on SciQ and fit logistic regression on SciLLM with the best frozen encoder.",
)
@click.option("--sciq-dir", type=click.Path(file_okay=False, path_type=Path), default=SCIQ_DIR,
              help="Directory with the SciQ train and validation files.")
@click.option("--checkpoint-dir", type=click.Path(file_okay=False, path_type=Path), default=SCIQ_CHECKPOINT,
              help="Write the best SciQ encoder and its training history here.")
@click.option("--model-path", type=click.Path(exists=True, file_okay=False, path_type=Path),
              help="Reuse an already tuned encoder and skip SciQ fine-tuning.")
@click.option("--finetune-batch-size", type=click.IntRange(min=1), default=4,
              help="SciQ questions per fine-tuning batch. --batch-size controls frozen encoding.")
@sciq_training_options
def main(scillm_train, scillm_test, kaggle_test, folds, seed, output, batch_size, device, sciq_dir,
         checkpoint_dir, model_path, finetune_batch_size, epochs, grad_accum, max_length, learning_rate):
    checkpoint = model_path if model_path is not None else checkpoint_dir
    if checkpoint.resolve() == output.resolve():
        raise click.UsageError("The encoder checkpoint and classifier results need separate directories.")

    metadata = {"encoder": "distilbert", "classifier": "logreg", "logistic_regression": LOGISTIC_PARAMS}
    if model_path is None:
        click.echo("Fine-tuning DistilBERT on SciQ")
        training = finetune_sciq(
            data_dir=sciq_dir, scillm_test=scillm_test, kaggle_test=kaggle_test, model_path=None,
            output=checkpoint, device=device, epochs=epochs, batch_size=finetune_batch_size,
            grad_accum=grad_accum, max_length=max_length, learning_rate=learning_rate, seed=seed,
        )
        metadata["sciq_best_epoch"] = training["best_epoch"]
        metadata["sciq_validation_map_at_3"] = training["best_validation_map_at_3"]

    click.echo(f"Training logistic regression using the frozen encoder from {checkpoint}")
    encoder = load_frozen_encoder(batch_size, device, checkpoint, seed)
    data = prepare_scillm_data(scillm_train, scillm_test, kaggle_test, folds)
    train, test = data.train, data.test
    targets = (train["answer"].to_numpy()[:, None] == OPTIONS).ravel()
    weights = np.full(targets.size, 1 / len(OPTIONS))

    scores = {}
    for method, include_question in INPUT_METHODS:
        click.echo(f"Training SciQ DistilBERT + logistic regression ({method})")
        model = LogisticRegression(random_state=seed, **LOGISTIC_PARAMS)
        train_features = encoder.encode(train["prompt"], train[OPTIONS], include_question)
        model.fit(train_features, targets, sample_weight=weights)
        del train_features

        test_features = encoder.encode(test["prompt"], test[OPTIONS], include_question)
        scores[method] = model.predict_proba(test_features)[:, 1].reshape(len(test), len(OPTIONS))

    metadata["distilbert"] = encoder.config
    weights_file = checkpoint / "model.safetensors"
    if weights_file.is_file():
        metadata["encoder_sha256"] = sha256(weights_file)
    save_results(output, data, scores, seed, metadata)


if __name__ == "__main__":
    main()
