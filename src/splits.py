from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

SPLIT_NAMES = ("train", "val", "test")


def load_prepared_labels(labels_path: Path) -> pd.DataFrame:
    labels_df = pd.read_csv(labels_path, dtype={"patient_id": str})
    required_columns = ("image", "level", "binary_label", "patient_id", "split")
    missing_columns = set(required_columns).difference(labels_df.columns)
    if missing_columns:
        raise ValueError(
            f"{labels_path} is missing required columns: {sorted(missing_columns)}"
        )

    if labels_df[list(required_columns)].isna().any().any():
        raise ValueError(f"{labels_path} contains missing values in required columns")

    invalid_splits = labels_df.loc[
        ~labels_df["split"].isin(SPLIT_NAMES), "split"
    ].drop_duplicates().tolist()
    if invalid_splits:
        raise ValueError(f"{labels_path} contains invalid split values: {invalid_splits}")

    missing_splits = [split for split in SPLIT_NAMES if not labels_df["split"].eq(split).any()]
    if missing_splits:
        raise ValueError(f"{labels_path} has no rows for splits: {missing_splits}")

    patient_split_counts = labels_df.groupby("patient_id")["split"].nunique()
    patients_in_multiple_splits = patient_split_counts[patient_split_counts > 1]
    if not patients_in_multiple_splits.empty:
        raise ValueError(
            f"{labels_path} assigns patients to multiple splits: "
            f"{patients_in_multiple_splits.index[:5].tolist()}"
        )

    return labels_df


def add_eye_metadata(labels_df: pd.DataFrame) -> pd.DataFrame:
    labels_df = labels_df.copy()

    labels_df['side'] = labels_df['image'].str.extract(r'_(left|right)$')
    labels_df["patient_id"] = labels_df["image"].str.replace(
        r"_(left|right)$",
        "",
        regex=True
    )
    labels_df['binary_label'] = (labels_df['level'] > 0).astype(int)

    return labels_df


def create_patient_level_split(
        labels_df: pd.DataFrame,
        train_size: float = 0.7,
        val_size: float = 0.15,
        test_size: float = 0.15,
        random_seed: int = 42,
) -> pd.DataFrame:
    if round(train_size + val_size + test_size, 6) != 1.0:
        raise ValueError('train_size + val_size + test_size must be equal to 1')
    
    labels_df = add_eye_metadata(labels_df)

    patient_df = (
        labels_df
        .groupby('patient_id')
        .agg(
            max_level=('level', 'max'),
            has_dr=('binary_label', 'max'),
            image_count=('image', 'count')
        )
        .reset_index()
    )

    train_patients, temp_patients = train_test_split(
        patient_df,
        test_size= val_size + test_size,
        random_state=random_seed,
        stratify=patient_df['max_level']
    )

    relative_test_size = test_size / (val_size + test_size)

    val_patients, test_patients = train_test_split(
        temp_patients,
        test_size=relative_test_size,
        random_state=random_seed,
        stratify=temp_patients['max_level']
    )

    labels_df['split'] = 'none'

    labels_df.loc[
        labels_df['patient_id'].isin(train_patients['patient_id']),
        'split'
    ] = 'train'

    labels_df.loc[
        labels_df['patient_id'].isin(val_patients['patient_id']),
        'split'
    ] = 'val'


    labels_df.loc[
        labels_df['patient_id'].isin(test_patients['patient_id']),
        'split'
    ] = 'test'

    return labels_df


def load_training_labels(
    labels_path: Path,
    *,
    use_prepared_splits: bool = False,
    random_seed: int = 42,
) -> pd.DataFrame:
    if use_prepared_splits:
        return load_prepared_labels(labels_path)
    return create_patient_level_split(
        pd.read_csv(labels_path),
        random_seed=random_seed,
    )
