import click
import numpy as np
import torch
import transformers
from transformers import AutoModel, AutoTokenizer

from science_exam.config import SEED


MODEL_ID = "distilbert/distilbert-base-uncased"
MODEL_REVISION = "12040accade4e8a0f71eabdb258fecc2e7e948be"


def load_distilbert(model_path=None, *, seed=SEED, disable_dropout=False):
    torch.manual_seed(seed)
    checkpoint = model_path or MODEL_ID
    load_args = {"local_files_only": True} if model_path else {"revision": MODEL_REVISION}
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, **load_args)
    config_overrides = {"dropout": 0.0, "attention_dropout": 0.0} if disable_dropout else {}
    model = AutoModel.from_pretrained(checkpoint, use_safetensors=True, **load_args, **config_overrides)
    if model.config.model_type != "distilbert":
        raise click.ClickException("Expected a DistilBERT checkpoint.")
    return tokenizer, model


def pooled_embeddings(model, tokenizer, first, second, device, max_length):
    tokens = tokenizer(
        first, text_pair=second, padding=True, truncation=True, max_length=max_length,
        return_tensors="pt", return_special_tokens_mask=True, return_token_type_ids=False,
    ).to(device)
    mask = tokens["attention_mask"].bool() & ~tokens.pop("special_tokens_mask").bool()
    hidden = model(**tokens).last_hidden_state
    pooled = (hidden * mask.unsqueeze(-1)).sum(dim=1) / mask.sum(dim=1, keepdim=True).clamp_min(1)
    return torch.nn.functional.normalize(pooled, dim=1)


def resolve_device(device):
    if device != "auto":
        return device
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class FrozenDistilBert:
    def __init__(self, batch_size, device="auto", model_path=None, *, seed=SEED):
        device = resolve_device(device)
        self.device = torch.device(device)
        self.batch_size = batch_size
        self.tokenizer, self.model = load_distilbert(model_path, seed=seed)
        self.model.requires_grad_(False).eval().to(self.device)
        self.max_length = self.model.config.max_position_embeddings
        self.config = {
            "checkpoint": str(model_path or MODEL_ID), "revision": None if model_path else MODEL_REVISION,
            "device": device, "batch_size": batch_size, "max_length": self.max_length,
            "pooling": "mean over non-special, non-padding tokens", "normalization": "l2",
            "frozen": True, "torch": torch.__version__, "transformers": transformers.__version__,
        }

    def answer_token_lengths(self, options):
        answers = options.to_numpy().ravel()
        lengths = np.empty((len(answers), 1), dtype=np.float32)
        for start in range(0, len(answers), self.batch_size):
            batch = slice(start, start + self.batch_size)
            tokens = self.tokenizer(answers[batch].tolist(), add_special_tokens=False,
                                    truncation=False, padding=False, return_attention_mask=False,
                                    verbose=False)
            lengths[batch, 0] = [len(ids) for ids in tokens["input_ids"]]
        return lengths

    @torch.inference_mode()
    def encode(self, prompts, options, include_question):
        answers = options.to_numpy().ravel()
        questions = np.repeat(prompts.to_numpy(), options.shape[1]) if include_question else None
        vectors = np.empty((len(answers), self.model.config.hidden_size), dtype=np.float32)
        batches = range(0, len(answers), self.batch_size)
        with click.progressbar(batches, label=f"Encoding {len(answers):,} pairs on {self.device}") as progress:
            for start in progress:
                batch = slice(start, start + self.batch_size)
                answer_texts = answers[batch].tolist()
                if include_question:
                    first, second = questions[batch].tolist(), answer_texts
                else:
                    first, second = answer_texts, None
                vectors[batch] = pooled_embeddings(
                    self.model, self.tokenizer, first, second, self.device, self.max_length,
                ).cpu().numpy()
        return vectors
