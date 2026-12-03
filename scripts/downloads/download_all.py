from pathlib import Path

import click

from science_exam.config import ROOT
from scripts.downloads.download_kaggle import download_kaggle
from scripts.downloads.download_scillm import download_scillm
from scripts.downloads.download_sciq import download_sciq


@click.command()
@click.option("--output", type=click.Path(file_okay=False, path_type=Path), default=ROOT / "data", show_default=True)
def main(output):
    failures = []
    for name, download in (("kaggle", download_kaggle), ("scillm", download_scillm), ("sciq", download_sciq)):
        try:
            download(output / name)
        except click.Abort:
            raise
        except Exception as exc:
            click.echo(f"{name}: {exc}", err=True)
            failures.append(name)
    if failures:
        raise click.ClickException("Не удалось подготовить: " + ", ".join(failures))


if __name__ == "__main__":
    main()
