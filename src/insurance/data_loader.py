"""Load and prepare the medical insurance dataset."""

import logging
import urllib.request
from pathlib import Path

import pandas as pd

from infra.config import DATA_DIR, DATASET_PATH, DATASET_URL

logger = logging.getLogger(__name__)


def download_dataset(url: str = DATASET_URL, dest: Path = DATASET_PATH) -> Path:
    """Download the insurance CSV if not cached locally.

    Args:
        url: Remote URL for the CSV.
        dest: Local save path.

    Returns:
        Path to the downloaded file.
    """
    if dest.exists():
        logger.info("Dataset already at %s", dest)
        return dest

    existing = list(DATA_DIR.glob("*.csv"))
    if existing:
        return existing[0]

    dest.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading from %s", url)
    urllib.request.urlretrieve(url, dest)
    logger.info("Saved to %s", dest)
    return dest


def load_and_clean(path: Path = DATASET_PATH) -> pd.DataFrame:
    """Load CSV and apply baseline cleaning.

    Steps:
        1. Strip column whitespace.
        2. Map sex to binary (male=1, female=0).
        3. Map smoker to binary (yes=1, no=0).
        4. Derive bmi_category and age_group buckets.

    Args:
        path: Path to the raw CSV.

    Returns:
        Cleaned DataFrame.
    """
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    logger.info("Loaded %d rows x %d columns", *df.shape)

    df["sex_encoded"] = df["sex"].map({"male": 1, "female": 0})
    df["smoker_encoded"] = df["smoker"].map({"yes": 1, "no": 0})

    df["bmi_category"] = pd.cut(
        df["bmi"],
        bins=[0, 18.5, 25, 30, 100],
        labels=["Underweight", "Normal", "Overweight", "Obese"],
    )

    df["age_group"] = pd.cut(
        df["age"],
        bins=[17, 30, 40, 50, 65],
        labels=["18-30", "31-40", "41-50", "51-64"],
    )

    logger.info("Cleaning complete. Shape: %s", df.shape)
    return df
