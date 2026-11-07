from __future__ import annotations

from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd

from .config import SplitConfig
from .data import AlignedCohort, study_timestamps

SPLIT_NAMES = ("train", "val", "test")
SplitIndices = tuple[np.ndarray, np.ndarray, np.ndarray]


def patient_disjoint_split(aligned: AlignedCohort, split_cfg: SplitConfig) -> SplitIndices:
    if not 0 < split_cfg.test_size < 1 or not 0 < split_cfg.val_size_from_temp < 1:
        raise ValueError("Both split fractions must be between 0 and 1.")

    cohort = aligned.sample_meta[["subject_id", "study_id"]].astype("string")
    if cohort.empty or cohort.isna().any().any():
        raise ValueError("The aligned cohort must contain studies with valid subject and study IDs.")
    if cohort.isin(["", "nan", "None", "<NA>"]).any().any():
        raise ValueError("The aligned cohort contains missing subject or study IDs.")

    study_ids = (cohort.subject_id + "::" + cohort.study_id).to_numpy(str)
    if not (
        np.array_equal(study_ids, aligned.sample_meta["sample_id"])
        and np.array_equal(study_ids, aligned.sample_ids)
        and len(study_ids) == len(aligned.y) == len(aligned.x_new) == len(aligned.x_bio)
    ):
        raise ValueError("Aligned cohort metadata and sample arrays are out of order or differ in size.")
    if not pd.Index(study_ids).is_unique:
        raise ValueError("The aligned cohort contains duplicate study identifiers.")

    timestamps = study_timestamps(aligned.study_dates)
    if len(timestamps) != len(study_ids) or np.isnat(timestamps).any():
        raise ValueError("Every aligned study must have a valid index_time from the released metadata.")

    cohort["index_time"] = timestamps
    subjects = cohort.groupby("subject_id", sort=True).agg(
        first_study=("index_time", "min"), study_count=("study_id", "size")
    )
    subjects = subjects.sort_values("first_study", kind="quicksort")
    cum_studies = subjects.study_count.cumsum()
    total = len(cohort)
    train_cut = total * (1 - split_cfg.test_size) * (1 - split_cfg.val_size_from_temp)
    val_cut = total * (1 - split_cfg.test_size)

    is_train = cohort.subject_id.isin(cum_studies.index[cum_studies <= train_cut]).to_numpy()
    is_val = cohort.subject_id.isin(
        cum_studies.index[(cum_studies > train_cut) & (cum_studies <= val_cut)]
    ).to_numpy()
    is_test = ~is_train & ~is_val
    if not (is_train.any() and is_val.any() and is_test.any()):
        raise ValueError("The patient-disjoint study-count boundaries produce an empty partition.")

    return np.flatnonzero(is_train), np.flatnonzero(is_val), np.flatnonzero(is_test)


temporal_split = patient_disjoint_split


def save_partition(path: Path, aligned: AlignedCohort, indices: SplitIndices) -> None:
    with NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as temporary_file:
        temporary_path = Path(temporary_file.name)
    try:
        np.savez_compressed(
            temporary_path, sample_ids=aligned.sample_ids, **dict(zip(SPLIT_NAMES, indices, strict=True))
        )
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def load_partition(path: Path, aligned: AlignedCohort, split_cfg: SplitConfig) -> SplitIndices:
    expected = patient_disjoint_split(aligned, split_cfg)
    if path.exists():
        with np.load(path, allow_pickle=False) as saved:
            sample_ids_match = "sample_ids" not in saved or np.array_equal(
                saved["sample_ids"], aligned.sample_ids
            )
            indices_match = all(
                name in saved and np.array_equal(saved[name], indices)
                for name, indices in zip(SPLIT_NAMES, expected, strict=True)
            )
        if not sample_ids_match or not indices_match:
            raise ValueError("Saved partitions do not match the current cohort. Rerun prepare_data.py.")

    return expected
