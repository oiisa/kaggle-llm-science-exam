import click

from experiments.hw2.common import INPUT_METHODS, experiment_command, load_frozen_encoder, save_results
from science_exam.config import OPTIONS, SCIQ_CHECKPOINT
from science_exam.datasets import sha256
from science_exam.models.choice_mlp import (
    MLP_PARAMS, batch_metric_sums, initialize_mlp, log_epoch, predict_scores, question_batches,
)
from science_exam.preprocessing import prepare_scillm_data


@experiment_command(
    "distilbert_sciq_mlp", bert=True, checkpoint=SCIQ_CHECKPOINT,
    help="Train a two-layer multiple-choice MLP on frozen embeddings from the SciQ-tuned DistilBERT.",
)
def main(scillm_train, scillm_test, kaggle_test, folds, seed, output, batch_size, device, model_path):
    encoder = load_frozen_encoder(batch_size, device, model_path, seed)
    import torch

    data = prepare_scillm_data(scillm_train, scillm_test, kaggle_test, folds)
    train, test = data.train, data.test
    labels = (train["answer"].to_numpy()[:, None] == OPTIONS).argmax(axis=1)

    scores = {}
    history = []
    for method, include_question in INPUT_METHODS:
        click.echo(f"Training SciQ DistilBERT + MLP ({method})")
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
        "hypothesis": ("A nonlinear scorer trained to choose among the five options improves MAP@3 "
                       "over pairwise logistic regression on the same frozen embeddings."),
    }
    weights_file = model_path / "model.safetensors"
    if weights_file.is_file():
        metadata["encoder_sha256"] = sha256(weights_file)
    save_results(output, data, scores, seed, metadata, history)


if __name__ == "__main__":
    main()
