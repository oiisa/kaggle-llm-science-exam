from dataclasses import dataclass

import click
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import HashingVectorizer

from science_exam.config import OPTIONS, SPLIT_SEED
from science_exam.datasets import HUB_REVISION, SPLIT_SHA256, sha256
from science_exam.evaluation import assign_test_folds


NEAR_DUPLICATE_COSINE = 0.90


def pair_texts(questions, include_question):
    candidates = questions[OPTIONS]
    if include_question:
        candidates = candidates.radd(questions["prompt"] + " [SEP] ", axis="index")
    return candidates.to_numpy().ravel()


def normalize(text):
    return text.str.normalize("NFKC").str.casefold().str.split().str.join(" ")


def read_scillm(path):
    rows = pd.read_parquet(path, columns=["question", *OPTIONS, "answer"])
    rows = rows.rename(columns={"question": "prompt"}).reset_index(drop=True)
    rows["id"] = rows.index
    return rows


def valid_questions(rows, prompts, options=OPTIONS):
    option_keys = rows[options].apply(normalize)
    complete = prompts.fillna("").ne("") & option_keys.fillna("").ne("").all(axis=1)
    return complete & rows["answer"].isin(options) & option_keys.nunique(axis=1).eq(len(options))


def screen_against(reference_rows, candidates, options=OPTIONS):
    prompts = normalize(candidates["prompt"])
    reference_prompts = normalize(reference_rows["prompt"])
    valid = valid_questions(candidates, prompts, options)

    shingles = HashingVectorizer(analyzer="char", ngram_range=(3, 5), alternate_sign=False)
    reference = shingles.transform(reference_prompts).T.tocsr()
    closest = np.zeros(len(candidates), dtype=int)
    cosine = np.zeros(len(candidates))
    for start in range(0, len(candidates), 128):
        batch = slice(start, start + 128)
        similarity = (shingles.transform(prompts.iloc[batch].fillna("")) @ reference).toarray()
        closest[batch] = similarity.argmax(axis=1)
        cosine[batch] = similarity.max(axis=1)
    exact = prompts.isin(reference_prompts)
    near = cosine >= NEAR_DUPLICATE_COSINE
    eligible = valid & ~exact & ~near
    repeated = eligible & prompts.where(eligible).duplicated()
    source = reference_rows["source"].to_numpy(dtype=str)[closest]
    repeat_reason = candidates["source"].str.split("_").str[0].add("_exact_repeat").to_numpy(dtype=str)
    reasons = np.select(
        [~valid, exact, near, repeated],
        ["invalid_question_or_options", np.char.add(source, "_exact"), np.char.add(source, "_near"), repeat_reason],
        default="keep",
    )
    audit = pd.DataFrame({
        "source": candidates["source"], "id": candidates["id"], "decision": reasons,
        "nearest_source": source, "nearest_id": reference_rows["id"].to_numpy()[closest],
        "prompt_cosine": cosine,
    })
    return candidates.loc[audit["decision"] == "keep"], audit


@dataclass
class ExperimentData:
    train: pd.DataFrame
    test: pd.DataFrame
    train_audit: pd.DataFrame
    test_audit: pd.DataFrame
    metadata: dict


def prepare_scillm_data(scillm_train, scillm_test, kaggle_test, folds):
    kaggle = pd.read_csv(kaggle_test).assign(source="kaggle")
    prompts = normalize(kaggle["prompt"])

    raw_test = read_scillm(scillm_test).assign(source="scillm_test")
    clean_test, test_audit = screen_against(kaggle, raw_test)
    test = pd.concat([assign_test_folds(rows, folds) for rows in (clean_test, kaggle)], ignore_index=True)

    raw_train = read_scillm(scillm_train).assign(source="scillm_train")
    train, train_audit = screen_against(test, raw_train)
    click.echo(f"Training: SciLLM train ({len(train)} questions).")
    click.echo(f"Combined test: {len(test)} questions ({len(clean_test)} SciLLM test + {len(kaggle)} Kaggle).")

    test_audit = pd.concat([test_audit, kaggle[["source", "id"]].assign(decision="keep")], ignore_index=True)
    hashes = {"scillm_train": sha256(scillm_train), "scillm_test": sha256(scillm_test), "kaggle": sha256(kaggle_test)}
    metadata = {
        "training_source": "scillm_train", "train_questions": len(train),
        "test_folds_requested": folds, "split_seed": SPLIT_SEED,
        "raw_train_questions": len(raw_train), "test_questions": len(test),
        "test_questions_by_source": test["source"].value_counts().to_dict(),
        "raw_test_questions_by_source": {"scillm_test": len(raw_test), "kaggle": len(kaggle)},
        "sha256": hashes, "near_duplicate_cosine": NEAR_DUPLICATE_COSINE,
        "train_screening": train_audit["decision"].value_counts().to_dict(),
    }
    if all(hashes[f"scillm_{split}"] == digest for split, digest in SPLIT_SHA256.items()):
        metadata["hub_revision"] = HUB_REVISION
    return ExperimentData(train, test, train_audit, test_audit, metadata)
