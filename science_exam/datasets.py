import hashlib

from science_exam.config import ROOT


KAGGLE_COMPETITION = "kaggle-llm-science-exam"
KAGGLE_SHA256 = {
    "train.csv": "a8cf16a486fefdde0da95399d3e85d6356e6cca01a42b5b2b8c224095dc67baa",
    "test.csv": "254f772ea68aaa7c4790a60606ce74aece05da22580769800b78e1a81d818a38",
}

DATA_DIR = ROOT / "data" / "scillm"
HUB_REVISION = "3067ce812cd923522b2b013677b7267afee44254"
SPLIT_SHA256 = {
    "train": "983d63b3cf69eb12a5cb3b37c92e6c0420fa673d2c1644a3f9fba117e937c716",
    "test": "03bc4ead84a5a24fe7bf9e6ff3f42a42ad068529e6dec978456963fde8c1f53e",
}

SCIQ_DIR = ROOT / "data" / "sciq"
SCIQ_REVISION = "2c94ad3e1aafab77146f384e23536f97a4849815"
SCIQ_SHA256 = {
    "train": "19644360954006d06e9ad3df07bddb34f8535c081b831d48f604603c713ac167",
    "validation": "455dd9f1d725cd3ecbce369799a2fbbdbbfecf51ab84a86d56ba3370dc847b8a",
}


def split_filename(split):
    return f"{split}-00000-of-00001.parquet"


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()
