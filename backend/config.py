from pathlib import Path
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "Loan_Default.csv"
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"
DB_DIR = BASE_DIR / "database"
TARGET = "Status"
ID_COLUMN = "ID"
RANDOM_STATE = 42
TEST_SIZE = 0.20
