"""
MLOps Batch Job: Rolling Mean Signal Pipeline
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


def setup_logging(log_file: str) -> logging.Logger:
    logger = logging.getLogger("mlops_pipeline")
    logger.setLevel(logging.DEBUG)
    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
    )
    # File handler
    fh = logging.FileHandler(log_file)
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    # Console handler
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(fmt)
    logger.addHandler(ch)
    return logger


def write_metrics(output_path: str, payload: dict, logger: logging.Logger) -> None:
    try:
        Path(output_path).write_text(json.dumps(payload, indent=2))
        logger.info(f"Metrics written to {output_path}")
    except Exception as e:
        logger.error(f"Failed to write metrics: {e}")


def load_config(config_path: str, logger: logging.Logger) -> dict:
    if not Path(config_path).exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError("Config file is empty or malformed.")
    required = {"seed", "window", "version"}
    missing = required - cfg.keys()
    if missing:
        raise ValueError(f"Config missing required fields: {missing}")
    if not isinstance(cfg["seed"], int):
        raise ValueError(f"'seed' must be an integer, got: {type(cfg['seed'])}")
    if not isinstance(cfg["window"], int) or cfg["window"] < 1:
        raise ValueError(f"'window' must be a positive integer, got: {cfg['window']}")
    if not isinstance(cfg["version"], str):
        raise ValueError(f"'version' must be a string, got: {type(cfg['version'])}")
    logger.info(
        f"Config loaded — seed={cfg['seed']}, window={cfg['window']}, version={cfg['version']}"
    )
    return cfg


def load_dataset(input_path: str, logger: logging.Logger) -> pd.DataFrame:
    if not Path(input_path).exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    if Path(input_path).stat().st_size == 0:
        raise ValueError("Input file is empty.")
    try:
        df = pd.read_csv(input_path)
    except Exception as e:
        raise ValueError(f"Failed to parse CSV: {e}")
    if df.empty:
        raise ValueError("Dataset has no rows.")
    if "close" not in df.columns:
        raise ValueError(
            f"Required column 'close' not found. Columns present: {list(df.columns)}"
        )
    logger.info(f"Dataset loaded — {len(df)} rows, columns: {list(df.columns)}")
    return df


def compute_rolling_mean(series: pd.Series, window: int, logger: logging.Logger) -> pd.Series:
    """
    Compute rolling mean. The first (window-1) rows will be NaN;
    these rows are excluded from signal computation downstream.
    """
    rolling = series.rolling(window=window, min_periods=window).mean()
    nan_count = rolling.isna().sum()
    logger.info(
        f"Rolling mean computed — window={window}, "
        f"NaN rows (excluded from signal): {nan_count}"
    )
    return rolling


def compute_signal(close: pd.Series, rolling_mean: pd.Series, logger: logging.Logger) -> pd.Series:
    """
    signal = 1 if close > rolling_mean, else 0.
    Rows where rolling_mean is NaN are excluded (signal = NaN).
    """
    valid_mask = rolling_mean.notna()
    signal = pd.Series(np.nan, index=close.index)
    signal[valid_mask] = (close[valid_mask] > rolling_mean[valid_mask]).astype(int)
    valid_count = valid_mask.sum()
    signal_ones = int(signal[valid_mask].sum())
    logger.info(
        f"Signal generated — {valid_count} valid rows, "
        f"signal=1: {signal_ones}, signal=0: {valid_count - signal_ones}"
    )
    return signal


def main():
    parser = argparse.ArgumentParser(description="MLOps Rolling Mean Signal Pipeline")
    parser.add_argument("--input", required=True, help="Path to input CSV file")
    parser.add_argument("--config", required=True, help="Path to YAML config file")
    parser.add_argument("--output", required=True, help="Path for output metrics JSON")
    parser.add_argument("--log-file", required=True, help="Path for log file")
    args = parser.parse_args()

    logger = setup_logging(args.log_file)
    logger.info("=" * 60)
    logger.info("Job started")
    logger.info(f"Args: input={args.input}, config={args.config}, output={args.output}, log={args.log_file}")

    start_time = time.time()
    version = "unknown"

    try:
        # 1) Load + validate config
        cfg = load_config(args.config, logger)
        version = cfg["version"]
        seed = cfg["seed"]
        window = cfg["window"]

        # 2) Set random seed for reproducibility
        np.random.seed(seed)
        logger.info(f"Random seed set: {seed}")

        # 3) Load + validate dataset
        df = load_dataset(args.input, logger)

        # 4) Compute rolling mean
        logger.info("Computing rolling mean on 'close'...")
        rolling_mean = compute_rolling_mean(df["close"], window, logger)

        # 5) Compute signal
        logger.info("Generating binary signal...")
        signal = compute_signal(df["close"], rolling_mean, logger)

        # 6) Compute metrics
        valid_mask = rolling_mean.notna()
        rows_processed = int(valid_mask.sum())
        signal_rate = float(signal[valid_mask].mean())
        latency_ms = int((time.time() - start_time) * 1000)

        logger.info(
            f"Metrics — rows_processed={rows_processed}, "
            f"signal_rate={signal_rate:.4f}, latency_ms={latency_ms}"
        )

        metrics = {
            "version": version,
            "rows_processed": rows_processed,
            "metric": "signal_rate",
            "value": round(signal_rate, 4),
            "latency_ms": latency_ms,
            "seed": seed,
            "status": "success",
        }
        write_metrics(args.output, metrics, logger)
        logger.info("Job completed successfully")
        logger.info("=" * 60)

        # Print final metrics to stdout
        print(json.dumps(metrics, indent=2))
        sys.exit(0)

    except Exception as exc:
        logger.exception(f"Pipeline failed: {exc}")
        latency_ms = int((time.time() - start_time) * 1000)
        error_metrics = {
            "version": version,
            "status": "error",
            "error_message": str(exc),
        }
        write_metrics(args.output, error_metrics, logger)
        logger.info("Job ended with error")
        logger.info("=" * 60)
        print(json.dumps(error_metrics, indent=2))
        sys.exit(1)


if __name__ == "__main__":
    main()
