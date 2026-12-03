import click

from experiments.hw2.common import INPUT_METHODS, experiment_command, load_frozen_encoder, save_results
from science_exam.config import OPTIONS
from science_exam.models.choice_mlp import (
    MLP_PARAMS, batch_metric_sums, initialize_mlp, log_epoch, predict_scores, question_batches,
)
from science_exam.preprocessing import prepare_scillm_data


def fit_mlp(features, labels, device, seed, method, history):
    import torch

    head, optimizer, generator = initialize_mlp(features.shape[-1], device, seed)
    for epoch in range(1, MLP_PARAMS["epochs"] + 1):
        totals = torch.zeros(3, device=device)
        for batch, targets in question_batches(features, labels, generator, device):
            optimizer.zero_grad(set_to_none=True)
            logits = head(batch).squeeze(-1)
            loss = torch.nn.functional.cross_entropy(logits, targets)
            loss.backward()
            optimizer.step()
            totals += batch_metric_sums(loss, logits, targets)
        log_epoch(history, method, epoch, totals, len(labels))
    return head


@experiment_command(
    "distilbert_mlp", bert=True,
    help="Train a two-layer multiple-choice MLP on frozen embeddings from the original DistilBERT.",
)
def main(scillm_train, scillm_test, kaggle_test, folds, seed, output, batch_size, device):
    encoder = load_frozen_encoder(batch_size, device, None, seed)

    data = prepare_scillm_data(scillm_train, scillm_test, kaggle_test, folds)
    train, test = data.train, data.test
    labels = (train["answer"].to_numpy()[:, None] == OPTIONS).argmax(axis=1)

    scores = {}
    history = []
    for method, include_question in INPUT_METHODS:
        click.echo(f"Training DistilBERT + MLP ({method})")
        train_features = encoder.encode(train["prompt"], train[OPTIONS], include_question)
        head = fit_mlp(train_features, labels, encoder.device, seed, method, history)
        del train_features

        test_features = encoder.encode(test["prompt"], test[OPTIONS], include_question)
        scores[method] = predict_scores(head, test_features, encoder.device)

    metadata = {
        "encoder": "distilbert", "distilbert": encoder.config, "classifier": "mlp", "mlp": MLP_PARAMS,
        "hypothesis": ("A nonlinear scorer trained to choose among the five options improves MAP@3 "
                       "over pairwise logistic regression on the same frozen embeddings."),
    }
    save_results(output, data, scores, seed, metadata, history)


if __name__ == "__main__":
    main()
