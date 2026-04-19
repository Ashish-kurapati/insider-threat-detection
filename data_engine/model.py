"""
model.py
--------
ThreatModel — wraps an IsolationForest inside a sklearn Pipeline so that
feature scaling happens automatically.  Adds proper logging, input validation,
and saves a small metadata sidecar alongside the model artefact.
"""

import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------------
# Logger
# ---------------------------------------------------------------------------
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
FEATURE_COLUMNS: list[str] = [
    "login_hour",
    "files_accessed",
    "data_download_mb",
    "device_change",
    "ip_change",
]

RISK_THRESHOLD: float = 0.0   # scores > threshold → HIGH


# ---------------------------------------------------------------------------
# ThreatModel
# ---------------------------------------------------------------------------
class ThreatModel:
    """
    Insider-threat anomaly detector built on IsolationForest.

    Workflow
    --------
    1. ``load_data(path)``  — read & validate a CSV of activity logs
    2. ``train(df)``        — fit the internal sklearn Pipeline
    3. ``save_model(path)`` — persist the Pipeline (+ metadata sidecar)
    4. ``load_model(path)`` — restore a previously saved Pipeline
    5. ``predict(data)``    — return anomaly scores for new records
    """

    def __init__(
        self,
        contamination: float = 0.1,
        random_state: int = 42,
        n_estimators: int = 100,
    ) -> None:
        self.contamination = contamination
        self.random_state = random_state
        self.n_estimators = n_estimators
        self._pipeline: Optional[Pipeline] = None
        self._trained_at: Optional[str] = None
        self._n_samples_trained: Optional[int] = None

    # ------------------------------------------------------------------
    # Public helpers
    # ------------------------------------------------------------------
    @property
    def is_trained(self) -> bool:
        return self._pipeline is not None

    # ------------------------------------------------------------------
    # Data
    # ------------------------------------------------------------------
    def load_data(self, path: str | os.PathLike = "activity_logs.csv") -> pd.DataFrame:
        """
        Load a CSV of activity logs and validate its schema.

        Parameters
        ----------
        path : str | PathLike
            Path to the CSV file.

        Returns
        -------
        pd.DataFrame
            Validated dataframe containing only the required feature columns.

        Raises
        ------
        FileNotFoundError
            If the CSV does not exist.
        ValueError
            If required columns are missing or the dataframe is empty.
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Data file not found: {path}")

        logger.info("Loading data from: %s", path)
        df = pd.read_csv(path)

        missing = set(FEATURE_COLUMNS) - set(df.columns)
        if missing:
            raise ValueError(f"CSV is missing required columns: {missing}")

        df = df[FEATURE_COLUMNS].copy()

        if df.empty:
            raise ValueError("The loaded dataframe is empty — nothing to train on.")

        null_counts = df.isnull().sum()
        if null_counts.any():
            logger.warning("Null values detected:\n%s\nDropping affected rows.", null_counts[null_counts > 0])
            df = df.dropna()

        logger.info("Loaded %d records with columns %s", len(df), FEATURE_COLUMNS)
        return df

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------
    def train(self, df: pd.DataFrame) -> None:
        """
        Fit a StandardScaler → IsolationForest pipeline on *df*.

        Parameters
        ----------
        df : pd.DataFrame
            Activity-log dataframe (must contain all FEATURE_COLUMNS).

        Raises
        ------
        ValueError
            If *df* is empty or missing required columns.
        """
        missing = set(FEATURE_COLUMNS) - set(df.columns)
        if missing:
            raise ValueError(f"Training dataframe is missing columns: {missing}")
        if df.empty:
            raise ValueError("Cannot train on an empty dataframe.")

        logger.info("Training IsolationForest on %d samples …", len(df))

        self._pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("iforest", IsolationForest(
                n_estimators=self.n_estimators,
                contamination=self.contamination,
                random_state=self.random_state,
            )),
        ])

        self._pipeline.fit(df[FEATURE_COLUMNS])
        self._trained_at = datetime.now(timezone.utc).isoformat()
        self._n_samples_trained = len(df)

        logger.info("✅ Model trained successfully (trained_at=%s)", self._trained_at)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------
    def save_model(self, path: str | os.PathLike = "model.pkl") -> None:
        """
        Persist the fitted Pipeline to *path* and write a JSON metadata sidecar.

        Parameters
        ----------
        path : str | PathLike
            Destination path for the ``.pkl`` file.

        Raises
        ------
        RuntimeError
            If the model has not been trained yet.
        """
        if not self.is_trained:
            raise RuntimeError("Model has not been trained yet — call train() first.")

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self._pipeline, path)
        logger.info("✅ Model saved: %s", path)

        # Write metadata sidecar
        meta_path = path.with_suffix(".meta.json")
        metadata = {
            "trained_at": self._trained_at,
            "n_samples_trained": self._n_samples_trained,
            "feature_columns": FEATURE_COLUMNS,
            "contamination": self.contamination,
            "n_estimators": self.n_estimators,
            "random_state": self.random_state,
        }
        meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        logger.info("📄 Metadata saved: %s", meta_path)

    def load_model(self, path: str | os.PathLike = "model.pkl") -> None:
        """
        Restore a previously saved Pipeline from *path*.

        Parameters
        ----------
        path : str | PathLike
            Path to the ``.pkl`` file.

        Raises
        ------
        FileNotFoundError
            If the file does not exist.
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Model file not found: {path}")

        self._pipeline = joblib.load(path)
        logger.info("✅ Model loaded from: %s", path)

        # Restore metadata if sidecar exists
        meta_path = path.with_suffix(".meta.json")
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            self._trained_at = meta.get("trained_at")
            self._n_samples_trained = meta.get("n_samples_trained")
            logger.info("📄 Metadata restored from: %s", meta_path)

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------
    def predict(self, data: pd.DataFrame) -> np.ndarray:
        """
        Return anomaly scores for each row in *data*.

        Higher scores indicate more anomalous / suspicious behaviour.
        Scores above ``RISK_THRESHOLD`` (``0.0``) are considered **HIGH** risk.

        Parameters
        ----------
        data : pd.DataFrame
            Must contain all FEATURE_COLUMNS.

        Returns
        -------
        np.ndarray
            1-D array of float anomaly scores, one per row.

        Raises
        ------
        RuntimeError
            If the model has not been trained / loaded yet.
        ValueError
            If required feature columns are missing from *data*.
        """
        if not self.is_trained:
            raise RuntimeError("Model is not loaded — call train() or load_model() first.")

        missing = set(FEATURE_COLUMNS) - set(data.columns)
        if missing:
            raise ValueError(f"Input data is missing columns: {missing}")

        scores: np.ndarray = -self._pipeline.decision_function(data[FEATURE_COLUMNS])
        return scores

    # ------------------------------------------------------------------
    # Explainability
    # ------------------------------------------------------------------
    def explain(self, data: pd.DataFrame) -> list[dict[str, float]]:
        """
        Return SHAP feature contributions for each row in *data*.

        Uses ``shap.TreeExplainer`` on the IsolationForest step inside the
        Pipeline.  Positive SHAP values indicate features that drove the
        anomaly score **up** (toward HIGH risk); negative values are
        suppressive.

        Parameters
        ----------
        data : pd.DataFrame
            Must contain all FEATURE_COLUMNS.

        Returns
        -------
        list[dict[str, float]]
            One dict per input row mapping each feature name to its SHAP value.

        Raises
        ------
        RuntimeError
            If the model has not been trained / loaded yet.
        ImportError
            If the ``shap`` package is not installed.
        ValueError
            If required feature columns are missing from *data*.
        """
        if not self.is_trained:
            raise RuntimeError(
                "Model is not loaded — call train() or load_model() first."
            )

        try:
            import shap  # noqa: PLC0415
        except ImportError as exc:
            raise ImportError(
                "The 'shap' package is required for explanations. "
                "Install it with:  pip install shap"
            ) from exc

        missing = set(FEATURE_COLUMNS) - set(data.columns)
        if missing:
            raise ValueError(f"Input data is missing columns: {missing}")

        scaler  = self._pipeline.named_steps["scaler"]
        iforest = self._pipeline.named_steps["iforest"]

        X_scaled = scaler.transform(data[FEATURE_COLUMNS])
        explainer   = shap.TreeExplainer(iforest)
        shap_values = explainer.shap_values(X_scaled)

        return [
            {col: round(float(val), 6) for col, val in zip(FEATURE_COLUMNS, row)}
            for row in shap_values
        ]