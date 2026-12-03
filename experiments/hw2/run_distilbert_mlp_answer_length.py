import click
import numpy as np
from sklearn.preprocessing import StandardScaler

from experiments.hw2.common import INPUT_METHODS, experiment_command, load_frozen_encoder, save_results
from science_exam.config import OPTIONS
from science_exam.models.choice_mlp import (
    MLP_PARAMS, batch_metric_sums, initialize_mlp, log_epoch, predict_scores, question_batches,
)
from science_exam.preprocessing import prepare_scillm_data


def encode_with_length(encoder, questions, include_question, lengths):
    embeddings = encoder.encode(questions["prompt"], questions[OPTIONS], include_question)
    return np.column_stack((embeddings, lengths))


@experiment_command(
    "distilbert_mlp_answer_length", bert=True,
    help="Train DistilBERT + MLP with one extra feature, the answer's WordPiece token count.",
)
def main(scillm_train, scillm_test, kaggle_test, folds, seed, output, batch_size, device):
    encoder = load_frozen_encoder(batch_size, device, None, seed)
    import torch

    data = prepare_scillm_data(scillm_train, scillm_test, kaggle_test, folds)
    train, test = data.train, data.test
    labels = (train["answer"].to_numpy()[:, None] == OPTIONS).argmax(axis=1)
    scaler = StandardScaler()
    train_lengths = scaler.fit_transform(encoder.answer_token_lengths(train[OPTIONS]))
    test_lengths = scaler.transform(encoder.answer_token_lengths(test[OPTIONS]))

    scores = {}
    history = []
    for method, include_question in INPUT_METHODS:
        click.echo(f"Training DistilBERT + MLP with answer length ({method})")
        train_features = encode_with_length(encoder, train, include_question, train_lengths)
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

        test_features = encode_with_length(encoder, test, include_question, test_lengths)
        scores[method] = predict_scores(head, test_features, encoder.device)

    metadata = {
        "encoder": "distilbert", "distilbert": encoder.config, "classifier": "mlp", "mlp": MLP_PARAMS,
        "hypothesis": ("Answer length carries a signal about correctness beyond the frozen embedding. "
                       "Adding it to the same MLP improves MAP@3 over the embedding-only MLP."),
        "answer_length": {
            "unit": "DistilBERT WordPiece tokens in the full answer, excluding added special tokens",
            "scaling": "z-score over all answer options in screened SciLLM train",
            "train_mean": scaler.mean_[0].item(), "train_scale": scaler.scale_[0].item(),
        },
    }
    save_results(output, data, scores, seed, metadata, history)


if __name__ == "__main__":
    main()
