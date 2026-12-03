from pathlib import Path

import click

from experiments.hw2.common import INPUT_METHODS, experiment_command, load_frozen_encoder, save_results
from experiments.hw2.run_distilbert_sciq_logreg import finetune_sciq, sciq_training_options
from science_exam.config import OPTIONS, ROOT, SCIQ_CHECKPOINT
from science_exam.datasets import SCIQ_DIR, sha256
from science_exam.models.choice_mlp import (
    MLP_PARAMS, batch_metric_sums, initialize_mlp, log_epoch, predict_scores, question_batches,
)
from science_exam.preprocessing import prepare_scillm_data


@experiment_command(
    "distilbert_sciq_mlp_no_regularization", bert=True,
    help="Disable encoder dropout and SciQ weight decay, freeze the best encoder, and fit the MLP.",
)
@click.option("--sciq-dir", type=click.Path(exists=True, file_okay=False, path_type=Path), default=SCIQ_DIR,
              help="Directory with the SciQ train and validation files.")
@click.option("--checkpoint-dir", type=click.Path(file_okay=False, path_type=Path),
              default=ROOT / "checkpoints" / "distilbert_sciq_no_regularization",
              help="Directory for the best unregularized SciQ encoder and its training history.")
@click.option("--finetune-batch-size", type=click.IntRange(min=1), default=4,
              help="SciQ questions per fine-tuning batch. --batch-size controls frozen encoding.")
@sciq_training_options
def main(scillm_train, scillm_test, kaggle_test, folds, seed, output, batch_size, device, sciq_dir,
         checkpoint_dir, finetune_batch_size, epochs, grad_accum, max_length, learning_rate):
    if checkpoint_dir.resolve() == SCIQ_CHECKPOINT.resolve():
        raise click.UsageError("Choose a checkpoint directory separate from the regularized control.")
    if checkpoint_dir.resolve() == output.resolve():
        raise click.UsageError("The encoder checkpoint and classifier results need separate directories.")

    training = finetune_sciq(
        data_dir=sciq_dir, scillm_test=scillm_test, kaggle_test=kaggle_test, model_path=None,
        output=checkpoint_dir, device=device, epochs=epochs, batch_size=finetune_batch_size,
        grad_accum=grad_accum, max_length=max_length, learning_rate=learning_rate, seed=seed,
        regularization=False,
    )
    encoder = load_frozen_encoder(batch_size, device, checkpoint_dir, seed)
    import torch

    data = prepare_scillm_data(scillm_train, scillm_test, kaggle_test, folds)
    train, test = data.train, data.test
    labels = (train["answer"].to_numpy()[:, None] == OPTIONS).argmax(axis=1)
    scores = {}
    history = []
    for method, include_question in INPUT_METHODS:
        click.echo(f"Training SciLLM MLP on the frozen SciQ encoder ({method})")
        train_features = encoder.encode(train["prompt"], train[OPTIONS], include_question)
        head, optimizer, generator = initialize_mlp(train_features.shape[1], encoder.device, seed)
        for epoch in range(1, MLP_PARAMS["epochs"] + 1):
            totals = torch.zeros(3, device=encoder.device)
            for batch, targets in question_batches(train_features, labels, generator, encoder.device):
                optimizer.zero_grad(set_to_none=True)
                logits = head(batch).squeeze(-1)
                loss = torch.nn.functional.cross_entropy(logits, targets)
                loss.backward()
                optimizer.step()
                totals += batch_metric_sums(loss, logits, targets)
            log_epoch(history, method, epoch, totals, len(labels))
        del train_features

        test_features = encoder.encode(test["prompt"], test[OPTIONS], include_question)
        scores[method] = predict_scores(head, test_features, encoder.device)

    metadata = {
        "encoder": "distilbert", "distilbert": encoder.config, "classifier": "mlp", "mlp": MLP_PARAMS,
        "comparison_experiment": "distilbert_sciq_mlp", "hypothesis": training["hypothesis"],
        "sciq_regularization": training["regularization"], "sciq_best_epoch": training["best_epoch"],
        "sciq_validation_map_at_3": training["best_validation_map_at_3"],
        "encoder_sha256": sha256(checkpoint_dir / "model.safetensors"),
    }
    save_results(output, data, scores, seed, metadata, history)


if __name__ == "__main__":
    main()
