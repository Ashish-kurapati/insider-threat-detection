"""
train_pipeline.py
-----------------
Entry-point script that orchestrates the full training pipeline:

    1. Load activity logs from a CSV file
    2. Train the IsolationForest-based ThreatModel
    3. Validate model calibration (compare flagged % to contamination target)
    4. Persist the trained model (+ metadata sidecar) to disk

Usage
-----
    # Default paths (activity_logs.csv → model.pkl)
    python train_pipeline.py

    # Custom paths
    python train_pipeline.py --data path/to/logs.csv --model path/to/output.pkl

    # Tune contamination ratio
    python train_pipeline.py --contamination 0.05
"""

import argparse
import logging
import sys
from pathlib import Path

# Ensure the project root is on sys.path so this module works both when run
# directly from data_engine/ and when imported from backend/main.py.
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from data_engine.model import RISK_THRESHOLD, ThreatModel  # noqa: E402

# ---------------------------------------------------------------------------
# Logging — structured, timestamp-prefixed output
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("train_pipeline")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="train_pipeline",
        description="Train the Insider Threat Detection model.",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("activity_logs.csv"),
        metavar="PATH",
        help="Path to the activity-log CSV (default: activity_logs.csv)",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("model.pkl"),
        metavar="PATH",
        help="Destination path for the trained model (default: model.pkl)",
    )
    parser.add_argument(
        "--contamination",
        type=float,
        default=0.1,
        metavar="FLOAT",
        help="Expected fraction of outliers in the dataset (default: 0.1)",
    )
    parser.add_argument(
        "--n-estimators",
        type=int,
        default=100,
        metavar="INT",
        help="Number of trees in the IsolationForest (default: 100)",
    )
    return parser


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------
def run_pipeline(
    data_path: Path,
    model_path: Path,
    contamination: float,
    n_estimators: int,
) -> None:
    """
    Execute the full train → validate → save pipeline.

    Parameters
    ----------
    data_path : Path
        CSV file containing activity logs.
    model_path : Path
        Destination ``.pkl`` file for the trained model.
    contamination : float
        IsolationForest contamination parameter.
    n_estimators : int
        Number of trees in the IsolationForest.
    """
    logger.info("=" * 60)
    logger.info("Insider Threat Detection — Training Pipeline")
    logger.info("=" * 60)
    logger.info("Data path     : %s", data_path.resolve())
    logger.info("Model path    : %s", model_path.resolve())
    logger.info("Contamination : %.2f", contamination)
    logger.info("N estimators  : %d", n_estimators)
    logger.info("-" * 60)

    # 1. Initialise model
    tm = ThreatModel(contamination=contamination, n_estimators=n_estimators)

    # 2. Load & validate data
    logger.info("Step 1/4 — Loading data …")
    df = tm.load_data(data_path)

    # 3. Train
    logger.info("Step 2/4 — Training model …")
    tm.train(df)

    # 4. Cross-validation report (score training set; compare to contamination target)
    logger.info("Step 3/4 — Validating model calibration …")
    scores   = tm.predict(df)
    flagged  = int((scores > RISK_THRESHOLD).sum())
    pct_flag = flagged / len(df) * 100
    pct_exp  = contamination * 100
    delta    = pct_flag - pct_exp
    logger.info(
        "   Flagged: %d / %d  (%.1f%%)  |  Expected: %.1f%%  |  Delta: %+.1f%%",
        flagged, len(df), pct_flag, pct_exp, delta,
    )
    if abs(delta) > 5:
        logger.warning(
            "   ⚠️  Flagging rate deviates >5 pp from contamination target. "
            "Consider adjusting --contamination."
        )
    else:
        logger.info("   ✅ Model calibration looks good.")

    # 5. Save
    logger.info("Step 4/4 — Saving model …")
    tm.save_model(model_path)

    logger.info("=" * 60)
    logger.info("✅ Pipeline complete.")
    logger.info("=" * 60)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    try:
        run_pipeline(
            data_path=args.data,
            model_path=args.model,
            contamination=args.contamination,
            n_estimators=args.n_estimators,
        )
    except FileNotFoundError as exc:
        logger.error("File not found: %s", exc)
        sys.exit(1)
    except ValueError as exc:
        logger.error("Data validation error: %s", exc)
        sys.exit(2)
    except Exception as exc:  # noqa: BLE001
        logger.exception("Unexpected error during training: %s", exc)
        sys.exit(3)


if __name__ == "__main__":
    main()