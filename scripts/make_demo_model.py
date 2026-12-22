"""Train a tiny model on synthetic data, for CI and quick demos (no real data needed).

Usage:  python scripts/make_demo_model.py --out models
"""
import argparse
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fraud.synthetic import make_paysim  # noqa: E402
from fraud.train import run  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("models"))
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:  # MLflow keeps sqlite open on Windows
        tmp = Path(tmp)
        os.environ.setdefault("MLFLOW_TRACKING_URI", f"sqlite:///{(tmp / 'mlflow.db').as_posix()}")
        csv = tmp / "tx.csv"
        make_paysim(n=3000, n_steps=60, fraud_rate=0.1).to_csv(csv, index=False)
        run(csv, nrows=None, n_trials=2, model_dir=args.out, report_dir=tmp / "reports")
    print(f"demo model written to {args.out}")


if __name__ == "__main__":
    main()
