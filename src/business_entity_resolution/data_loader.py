"""
Data loading module for Business Entity Resolution Challenge.
Provides safe, configurable, raw-preserving TSV loading and schema verification.
"""

from pathlib import Path
from typing import Dict, List, Optional, Union
import os
import yaml
import pandas as pd


EXPECTED_SOURCE_COLUMNS = ["entity_id", "business_name", "business_address", "country"]
EXPECTED_GROUND_TRUTH_COLUMNS = ["source1_entity_id", "matched_entity_ids"]


def get_project_root() -> Path:
    """Return the absolute Path to the project root (coding folder)."""
    current_file = Path(__file__).resolve()
    # current_file is at src/business_entity_resolution/data_loader.py
    # parents: [0] business_entity_resolution, [1] src, [2] coding
    for parent in current_file.parents:
        if (parent / "config" / "local.yaml").exists() or (parent / "src" / "business_entity_resolution").exists():
            return parent
    return Path.cwd()


def load_config(config_path: Optional[Union[str, Path]] = None) -> dict:
    """
    Load configuration from YAML file.
    If config_path is not specified, defaults to config/local.yaml relative to project root.
    """
    if config_path is None:
        project_root = get_project_root()
        config_path = project_root / "config" / "local.yaml"
    else:
        config_path = Path(config_path)
        if not config_path.is_absolute():
            config_path = (get_project_root() / config_path).resolve()

    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    return config or {}


def resolve_dataset_root(
    dataset_root: Optional[Union[str, Path]] = None,
    config: Optional[dict] = None
) -> Path:
    """
    Resolve the dataset root path safely.
    Checks config, provided argument, and standard discovery locations.
    """
    if dataset_root is None:
        if config is None:
            try:
                config = load_config()
            except Exception:
                config = {}
        dataset_root = config.get("dataset_root", "../student_resource/dataset")

    path = Path(dataset_root)
    if not path.is_absolute():
        project_root = get_project_root()
        path = (project_root / path).resolve()

    if path.exists():
        return path

    # Fallback discovery paths
    candidate_paths = [
        get_project_root().parent / "student_resource" / "dataset",
        get_project_root().parent / "6ab10eb3b23ba_student_resource" / "student_resource" / "dataset",
        Path("D:/ml/student_resource/dataset"),
        Path("D:/ml/6ab10eb3b23ba_student_resource/student_resource/dataset"),
    ]

    for candidate in candidate_paths:
        if candidate.exists():
            return candidate.resolve()

    raise FileNotFoundError(
        f"Dataset root directory could not be resolved. Tried {path} and standard fallback paths."
    )


def discover_files(dataset_root: Optional[Union[str, Path]] = None) -> Dict[str, dict]:
    """
    Inspect the dataset directory and discover actual train, test, and ground-truth files.
    Returns a dictionary mapping file key to metadata {path, exists, size_bytes, role, split}.
    """
    root = resolve_dataset_root(dataset_root)

    expected_files = {
        "train_source1": ("train/train_source1.tsv", "Source 1 reference records (train)", "train"),
        "train_source2": ("train/train_source2.tsv", "Source 2 records to match (train)", "train"),
        "train_source3": ("train/train_source3.tsv", "Source 3 records to match (train)", "train"),
        "train_ground_truth": ("train/train_ground_truth.tsv", "Ground-truth match labels (train)", "train"),
        "test_source1": ("test/test_source1.tsv", "Source 1 query records (test)", "test"),
        "test_source2": ("test/test_source2.tsv", "Source 2 candidate records (test)", "test"),
        "test_source3": ("test/test_source3.tsv", "Source 3 candidate records (test)", "test"),
    }

    discovered = {}
    for key, (rel_path, role, split) in expected_files.items():
        file_path = root / rel_path
        exists = file_path.exists()
        size_bytes = file_path.stat().st_size if exists else 0
        discovered[key] = {
            "key": key,
            "filename": file_path.name,
            "path": str(file_path.resolve()) if exists else str(file_path),
            "exists": exists,
            "size_bytes": size_bytes,
            "size_mb": round(size_bytes / (1024 * 1024), 2),
            "role": role,
            "split": split,
            "extension": file_path.suffix,
        }

    return discovered


def load_tsv_file(
    file_path: Union[str, Path],
    expected_columns: Optional[List[str]] = None,
    keep_default_na: bool = False,
    nrows: Optional[int] = None,
    dtype: Optional[dict] = None
) -> pd.DataFrame:
    """
    Load a TSV file using tab separation with schema validation.
    
    Parameters:
    -----------
    file_path: Path to the TSV file.
    expected_columns: Optional list of expected columns to validate.
    keep_default_na: Whether to convert default NA strings like 'NA' or empty fields to NaN.
                     Defaults to False to preserve raw string values.
    nrows: Number of rows to read (useful for testing and inspection).
    dtype: Dictionary of column types, or str for all columns.
    
    Returns:
    --------
    pd.DataFrame with loaded data.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"TSV file does not exist: {path}")

    # Default dtype=str to preserve exact raw strings without numeric coercion
    if dtype is None:
        dtype = str

    try:
        df = pd.read_csv(
            path,
            sep="\t",
            dtype=dtype,
            keep_default_na=keep_default_na,
            nrows=nrows,
            encoding="utf-8",
            on_bad_lines="error"
        )
    except UnicodeDecodeError:
        # Fallback to replace on bad byte sequence while keeping TSV parsing
        df = pd.read_csv(
            path,
            sep="\t",
            dtype=dtype,
            keep_default_na=keep_default_na,
            nrows=nrows,
            encoding="utf-8",
            encoding_errors="replace",
            on_bad_lines="error"
        )

    # Validate that the file was not accidentally read as a single column (e.g., if comma separated)
    if len(df.columns) == 1 and expected_columns and len(expected_columns) > 1:
        raise ValueError(
            f"File {path.name} parsed into a single column {df.columns[0]!r}. "
            "Verify tab separation."
        )

    # Validate schema if expected_columns provided
    if expected_columns:
        missing_cols = [c for c in expected_columns if c not in df.columns]
        if missing_cols:
            raise ValueError(
                f"Missing expected column(s) in {path.name}: {missing_cols}. Found: {list(df.columns)}"
            )

    return df


def load_source_file(
    file_path: Union[str, Path],
    keep_default_na: bool = False,
    nrows: Optional[int] = None
) -> pd.DataFrame:
    """Load a Source 1, 2, or 3 TSV file and validate expected columns."""
    return load_tsv_file(
        file_path=file_path,
        expected_columns=EXPECTED_SOURCE_COLUMNS,
        keep_default_na=keep_default_na,
        nrows=nrows
    )


def load_ground_truth(
    file_path: Union[str, Path],
    keep_default_na: bool = False,
    nrows: Optional[int] = None
) -> pd.DataFrame:
    """Load train ground truth TSV file and validate expected columns."""
    return load_tsv_file(
        file_path=file_path,
        expected_columns=EXPECTED_GROUND_TRUTH_COLUMNS,
        keep_default_na=keep_default_na,
        nrows=nrows
    )


def load_all_datasets(
    dataset_root: Optional[Union[str, Path]] = None,
    keep_default_na: bool = False,
    nrows: Optional[int] = None
) -> Dict[str, pd.DataFrame]:
    """
    Load all 7 challenge datasets into a dictionary.
    Keys: train_source1, train_source2, train_source3, train_ground_truth,
          test_source1, test_source2, test_source3.
    """
    discovery = discover_files(dataset_root)
    dfs = {}

    for key, info in discovery.items():
        if not info["exists"]:
            raise FileNotFoundError(f"Required dataset file missing: {info['path']}")
        
        if key == "train_ground_truth":
            dfs[key] = load_ground_truth(info["path"], keep_default_na=keep_default_na, nrows=nrows)
        else:
            dfs[key] = load_source_file(info["path"], keep_default_na=keep_default_na, nrows=nrows)

    return dfs
