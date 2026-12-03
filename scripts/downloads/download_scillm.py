from pathlib import Path

import click

from science_exam.datasets import DATA_DIR, HUB_REVISION, SPLIT_SHA256
from scripts.downloads.common import download_splits


def download_scillm(output=DATA_DIR):
    download_splits("h2oai/scillm", HUB_REVISION, SPLIT_SHA256, output)


@click.command(context_settings={"help_option_names": ["-h", "--help"]})
@click.option("--output", type=click.Path(file_okay=False, path_type=Path),
              default=DATA_DIR, show_default=True, help="Directory for the two Parquet files.")
def main(output):
    download_scillm(output)


if __name__ == "__main__":
    main()
