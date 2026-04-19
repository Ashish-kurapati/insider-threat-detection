"""
generator.py
------------
Synthetic activity-log generator for the Insider Threat Detection system.

Produces a CSV whose rows represent individual user sessions.  The majority
of records are "normal" behaviour; a configurable fraction (~10 % by default)
are injected as realistic insider-threat anomalies.

Feature schema
--------------
  login_hour        int     0-23   Hour the session began
  files_accessed    int     0-200  Unique files opened
  data_download_mb  float   0-1000 Data transferred (MB)
  device_change     int     0/1    1 = new device since last session
  ip_change         int     0/1    1 = new IP address since last session

Usage
-----
    # Default: 500 rows → activity_logs.csv
    python generator.py

    # Custom size and output path
    python generator.py --n 2000 --output data/logs_v2.csv

    # Fix the random seed for reproducible output
    python generator.py --seed 0

    # Tune anomaly fraction
    python generator.py --anomaly-rate 0.15
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("generator")

# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------
FEATURE_COLUMNS: list[str] = [
    "login_hour",
    "files_accessed",
    "data_download_mb",
    "device_change",
    "ip_change",
]


@dataclass
class GeneratorConfig:
    """Hyperparameters that control synthetic-data generation."""
    n:            int   = 500    # total number of records
    anomaly_rate: float = 0.10   # fraction that are anomalous
    seed:         int   = 42     # NumPy random seed (−1 = non-deterministic)

    # Normal behaviour distributions
    normal_login_hour_range:   tuple[int, int]     = field(default=(8, 20))
    normal_files_range:        tuple[int, int]     = field(default=(5, 30))
    normal_download_range:     tuple[float, float] = field(default=(10.0, 100.0))
    normal_device_change_prob: float               = 0.10
    normal_ip_change_prob:     float               = 0.10

    # Anomalous behaviour distributions (deliberate exaggeration)
    anomaly_login_hour_range:   tuple[int, int]     = field(default=(0, 6))
    anomaly_files_range:        tuple[int, int]     = field(default=(80, 200))
    anomaly_download_range:     tuple[float, float] = field(default=(500.0, 1000.0))
    anomaly_device_change_prob: float               = 0.80
    anomaly_ip_change_prob:     float               = 0.75

    def __post_init__(self) -> None:
        if not 0.0 <= self.anomaly_rate <= 1.0:
            raise ValueError(f"anomaly_rate must be in [0, 1], got {self.anomaly_rate}")
        if self.n < 1:
            raise ValueError(f"n must be >= 1, got {self.n}")


# ---------------------------------------------------------------------------
# Core generator
# ---------------------------------------------------------------------------

def _bernoulli(rng: np.random.Generator, p: float, size: int) -> np.ndarray:
    """Draw binary flag array with probability *p* of being 1."""
    return rng.choice([0, 1], size=size, p=[1 - p, p])


def _generate_normal(rng: np.random.Generator, cfg: GeneratorConfig, n: int) -> pd.DataFrame:
    """Return *n* rows of normal activity."""
    return pd.DataFrame({
        "login_hour":       rng.integers(*cfg.normal_login_hour_range,   size=n),
        "files_accessed":   rng.integers(*cfg.normal_files_range,        size=n),
        "data_download_mb": rng.uniform( *cfg.normal_download_range,     size=n).round(2),
        "device_change":    _bernoulli(rng, cfg.normal_device_change_prob, n),
        "ip_change":        _bernoulli(rng, cfg.normal_ip_change_prob,     n),
    })


def _generate_anomalous(rng: np.random.Generator, cfg: GeneratorConfig, n: int) -> pd.DataFrame:
    """Return *n* rows of anomalous (insider-threat) activity."""
    return pd.DataFrame({
        "login_hour":       rng.integers(*cfg.anomaly_login_hour_range,   size=n),
        "files_accessed":   rng.integers(*cfg.anomaly_files_range,        size=n),
        "data_download_mb": rng.uniform( *cfg.anomaly_download_range,     size=n).round(2),
        "device_change":    _bernoulli(rng, cfg.anomaly_device_change_prob, n),
        "ip_change":        _bernoulli(rng, cfg.anomaly_ip_change_prob,     n),
    })


def generate_data(cfg: GeneratorConfig | None = None) -> pd.DataFrame:
    """
    Generate a synthetic activity-log dataframe.

    Parameters
    ----------
    cfg : GeneratorConfig | None
        Generation config.  Uses default values when *None*.

    Returns
    -------
    pd.DataFrame
        Shuffled dataframe with ``len(df) == cfg.n`` and columns
        matching ``FEATURE_COLUMNS``.
    """
    if cfg is None:
        cfg = GeneratorConfig()

    rng = (
        np.random.default_rng(cfg.seed)
        if cfg.seed >= 0
        else np.random.default_rng()
    )

    n_anomalies = max(1, int(cfg.n * cfg.anomaly_rate))
    n_normal    = cfg.n - n_anomalies

    logger.info(
        "Generating %d records (%d normal, %d anomalous) | seed=%s",
        cfg.n, n_normal, n_anomalies,
        cfg.seed if cfg.seed >= 0 else "random",
    )

    df = pd.concat(
        [
            _generate_normal(rng, cfg, n_normal),
            _generate_anomalous(rng, cfg, n_anomalies),
        ],
        ignore_index=True,
    )

    # Shuffle so anomalies aren't all at the bottom
    df = df.sample(frac=1, random_state=rng.integers(1 << 31)).reset_index(drop=True)

    # Enforce correct dtypes
    df["login_hour"]      = df["login_hour"].astype(int)
    df["files_accessed"]  = df["files_accessed"].astype(int)
    df["device_change"]   = df["device_change"].astype(int)
    df["ip_change"]       = df["ip_change"].astype(int)

    return df[FEATURE_COLUMNS]


def save_data(df: pd.DataFrame, output: str | Path = "activity_logs.csv") -> None:
    """
    Persist *df* to a CSV file, creating parent directories if needed.

    Parameters
    ----------
    df : pd.DataFrame
        Dataframe to save.
    output : str | Path
        Destination CSV path.
    """
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output, index=False)
    logger.info("✅ Saved %d records to: %s", len(df), output.resolve())


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="generator",
        description="Generate synthetic insider-threat activity logs.",
    )
    parser.add_argument(
        "--n", type=int, default=500, metavar="INT",
        help="Total number of records to generate (default: 500)",
    )
    parser.add_argument(
        "--output", type=Path, default=Path("activity_logs.csv"), metavar="PATH",
        help="Output CSV path (default: activity_logs.csv)",
    )
    parser.add_argument(
        "--anomaly-rate", type=float, default=0.10, metavar="FLOAT",
        help="Fraction of anomalous records, e.g. 0.10 for 10 %% (default: 0.10)",
    )
    parser.add_argument(
        "--seed", type=int, default=42, metavar="INT",
        help="NumPy random seed; use -1 for non-deterministic output (default: 42)",
    )
    return parser


def main() -> None:
    args = _build_parser().parse_args()

    try:
        cfg = GeneratorConfig(
            n=args.n,
            anomaly_rate=args.anomaly_rate,
            seed=args.seed,
        )
    except ValueError as exc:
        logger.error("Invalid argument: %s", exc)
        raise SystemExit(1) from exc

    df = generate_data(cfg)
    save_data(df, args.output)

    logger.info("Preview (first 5 rows):\n%s", df.head().to_string(index=False))


if __name__ == "__main__":
    main()