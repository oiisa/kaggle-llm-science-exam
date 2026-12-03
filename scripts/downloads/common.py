import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import click

from science_exam.datasets import sha256, split_filename


def download_files(output, checksums, fetch):
    output.mkdir(parents=True, exist_ok=True)
    for name, expected_hash in checksums.items():
        destination = output / name
        if destination.is_file() and sha256(destination) == expected_hash:
            click.echo(f"Already available: {destination}")
            continue

        click.echo(f"Downloading: {destination}")
        with TemporaryDirectory(dir=output) as staging:
            staged = Path(staging) / name
            fetch(name, staged)
            if sha256(staged) != expected_hash:
                raise click.ClickException(f"SHA-256 mismatch for {destination}.")
            staged.replace(destination)
        click.echo(f"Saved: {destination}")


def download_splits(repo_id, revision, checksums, output):
    def fetch(name, staged):
        from huggingface_hub import hf_hub_download

        source = hf_hub_download(repo_id, f"data/{name}", repo_type="dataset", revision=revision, token=False)
        shutil.copyfile(source, staged)

    download_files(output, {split_filename(split): digest for split, digest in checksums.items()}, fetch)
