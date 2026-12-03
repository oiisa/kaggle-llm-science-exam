from pathlib import Path

import click

from science_exam.datasets import SCIQ_DIR, SCIQ_REVISION, SCIQ_SHA256
from scripts.downloads.common import download_splits


def download_sciq(output=SCIQ_DIR):
    download_splits("allenai/sciq", SCIQ_REVISION, SCIQ_SHA256, output)


@click.command()
@click.option("--output", type=click.Path(file_okay=False, path_type=Path), default=SCIQ_DIR, show_default=True)
def main(output):
    download_sciq(output)


if __name__ == "__main__":
    main()
