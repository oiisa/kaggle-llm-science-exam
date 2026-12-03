import click

from science_exam.config import OPTIONS


MLP_PARAMS = {
    "hidden_size": 128, "activation": "relu", "loss": "cross_entropy_over_choices",
    "optimizer": "AdamW", "learning_rate": 0.001, "weight_decay": 0.01,
    "batch_questions": 128, "epochs": 10,
}


def build_mlp(input_size):
    from torch import nn

    return nn.Sequential(
        nn.Linear(input_size, MLP_PARAMS["hidden_size"]),
        nn.ReLU(),
        nn.Linear(MLP_PARAMS["hidden_size"], 1),
    )


def initialize_mlp(input_size, device, seed):
    import torch

    torch.manual_seed(seed)
    head = build_mlp(input_size).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=MLP_PARAMS["learning_rate"],
                                  weight_decay=MLP_PARAMS["weight_decay"], foreach=False)
    return head, optimizer, torch.Generator().manual_seed(seed)


def question_batches(features, labels, generator, device):
    import torch

    train = torch.from_numpy(features).reshape(len(labels), len(OPTIONS), features.shape[1])
    targets = torch.from_numpy(labels).long()
    order = torch.randperm(len(labels), generator=generator)
    for indices in order.split(MLP_PARAMS["batch_questions"]):
        yield train[indices].to(device), targets[indices].to(device)


def batch_metric_sums(loss, logits, targets):
    import torch

    scores = logits.detach()
    correct = scores.gather(1, targets[:, None])
    earlier = torch.arange(scores.size(1), device=scores.device) < targets[:, None]
    ranks = 1 + ((scores > correct) | ((scores == correct) & earlier)).sum(dim=1)
    ap_at_3 = (ranks <= 3) * ranks.float().reciprocal()
    return torch.stack((loss.detach() * len(targets), ap_at_3.sum(), (ranks == 1).sum()))


def log_epoch(history, method, epoch, totals, questions):
    loss, map_at_3, accuracy = (totals / questions).tolist()
    history.append({"method": method, "epoch": epoch, "train_loss": loss,
                    "train_map_at_3": map_at_3, "train_accuracy_at_1": accuracy})
    click.echo(f"Epoch {epoch}/{MLP_PARAMS['epochs']}: train loss {loss:.4f}, MAP@3 {map_at_3:.4f}")


def predict_scores(head, features, device):
    import torch

    head.eval()
    test = torch.from_numpy(features).reshape(-1, len(OPTIONS), features.shape[1])
    with torch.inference_mode():
        return torch.cat([
            head(batch.to(device)).squeeze(-1).cpu() for batch in test.split(MLP_PARAMS["batch_questions"])
        ]).numpy()
