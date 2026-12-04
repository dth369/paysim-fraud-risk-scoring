from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "PS_20174392719_1491204439457_log.csv"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
SQL_PATH = ROOT / "sql" / "eda.sql"

FRAUD_TYPES = ("TRANSFER", "CASH_OUT")
TARGET = "isFraud"
RANDOM_STATE = 42
REVIEW_COST = 50.0  # cost of one false alarm (manual review)
