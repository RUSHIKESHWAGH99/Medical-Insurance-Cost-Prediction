from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"

DATASET_URL = (
    "https://raw.githubusercontent.com/"
    "stedy/Machine-Learning-with-R-datasets/master/insurance.csv"
)
DATASET_PATH = DATA_DIR / "insurance.csv"
