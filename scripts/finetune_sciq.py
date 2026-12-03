from pathlib import Path

import click

from experiments.hw2.run_distilbert_sciq_logreg import finetune_sciq, sciq_training_options
from science_exam.config import KAGGLE_TRAIN, SCIQ_CHECKPOINT, SEED
from science_exam.datasets import DATA_DIR, SCIQ_DIR, split_filename


@click.command(
    context_settings={"help_option_names": ["-h", "--help"], "show_default": True},
    help="Fine-tune the encoder on SciQ and save the best validation checkpoint.",
)
@click.option("--data-dir", type=click.Path(exists=True, file_okay=False, path_type=Path), default=SCIQ_DIR,
              help="Directory populated by scripts/downloads/download_sciq.py.")
@click.option("--scillm-test", type=click.Path(exists=True, dir_okay=False, path_type=Path),
              default=DATA_DIR / split_filename("test"), help="SciLLM test for overlap screening.")
@click.option("--kaggle-test", type=click.Path(exists=True, dir_okay=False, path_type=Path),
              default=KAGGLE_TRAIN, help="Kaggle questions for overlap screening.")
@click.option("--model-path", type=click.Path(exists=True, file_okay=False, path_type=Path),
              help="Optional local starting DistilBERT snapshot.")
@click.option("--output", type=click.Path(file_okay=False, path_type=Path), default=SCIQ_CHECKPOINT)
@click.option("--device", type=click.Choice(["mps", "cpu", "cuda"]), default="mps")
@click.option("--batch-size", type=click.IntRange(min=1), default=4, help="Questions per batch (four pairs each).")
@sciq_training_options
@click.option("--seed", type=int, default=SEED)
def main(**options):
    finetune_sciq(**options)


if __name__ == "__main__":
    main()
