import csv
import io
import os
import sys
from pathlib import Path

import click

from science_exam.config import KAGGLE_TRAIN
from science_exam.datasets import KAGGLE_COMPETITION, KAGGLE_SHA256
from scripts.downloads.common import download_files


class KaggleTokenRequired(click.ClickException):
    pass


def download_kaggle(output=KAGGLE_TRAIN.parent):
    def fetch(name, staged):
        from kagglehub import competition_download
        from kagglehub.exceptions import KaggleApiHTTPError, UnauthenticatedError

        try:
            source = Path(competition_download(KAGGLE_COMPETITION, path=name))
        except UnauthenticatedError as exc:
            raise KaggleTokenRequired(
                "Требуется токен Kaggle. Запустите скрипт в терминале или задайте KAGGLE_API_TOKEN."
            ) from exc
        except KaggleApiHTTPError as exc:
            if exc.response is not None and exc.response.status_code in (401, 403):
                raise click.ClickException(
                    "Kaggle отклонил запрос. Проверьте токен и принятие правил соревнования: "
                    f"https://www.kaggle.com/competitions/{KAGGLE_COMPETITION}/rules"
                ) from exc
            raise
        buffer = io.StringIO(newline="")
        with source.open(encoding="utf-8-sig", newline="") as src:
            csv.writer(buffer).writerows(csv.reader(src))
        staged.write_bytes(buffer.getvalue().removesuffix("\r\n").encode("utf-8"))

    try:
        download_files(output, KAGGLE_SHA256, fetch)
        return
    except KaggleTokenRequired:
        if not sys.stdin.isatty():
            raise

    click.echo("Создать API-токен Kaggle можно на https://www.kaggle.com/settings/api", err=True)
    token = click.prompt("Токен Kaggle (скрытый ввод)", hide_input=True, err=True).strip()
    if not token:
        raise click.ClickException("Введён пустой токен Kaggle.")
    previous = os.environ.get("KAGGLE_API_TOKEN")
    os.environ["KAGGLE_API_TOKEN"] = token
    try:
        download_files(output, KAGGLE_SHA256, fetch)
    finally:
        if previous is None:
            del os.environ["KAGGLE_API_TOKEN"]
        else:
            os.environ["KAGGLE_API_TOKEN"] = previous


@click.command(help="Save train.csv and test.csv from the Kaggle competition.")
@click.option("--output", type=click.Path(file_okay=False, path_type=Path), default=KAGGLE_TRAIN.parent, show_default=True)
def main(output):
    download_kaggle(output)


if __name__ == "__main__":
    main()
