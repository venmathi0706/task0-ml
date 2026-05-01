# MLOps Batch Job — Rolling Mean Signal Pipeline

A minimal, reproducible MLOps pipeline that computes a rolling-mean crossover signal on OHLCV data and emits structured metrics.

---

## Repository Structure

```
.
├── run.py           # Main pipeline script
├── config.yaml      # Job configuration (seed, window, version)
├── data.csv         # Input OHLCV dataset (10 000 rows)
├── requirements.txt # Python dependencies
├── Dockerfile       # Container definition
├── metrics.json     # Sample output from a successful run
├── run.log          # Sample log from a successful run
└── README.md
```

---

## Local Run

### Prerequisites

- Python 3.9+
- pip

### Install dependencies

```bash
pip install -r requirements.txt
```

### Run

```bash
python run.py \
  --input    data.csv \
  --config   config.yaml \
  --output   metrics.json \
  --log-file run.log
```

After a successful run you will see the metrics printed to stdout and two files written:

| File           | Contents                         |
|----------------|----------------------------------|
| `metrics.json` | Machine-readable run metrics     |
| `run.log`      | Timestamped structured log       |

---

## Docker Build & Run

```bash
# Build
docker build -t mlops-task .

# Run (data.csv and config.yaml are baked into the image)
docker run --rm mlops-task
```

Exit code `0` = success, non-zero = failure.

---

## Configuration (`config.yaml`)

| Key       | Type    | Description                              |
|-----------|---------|------------------------------------------|
| `seed`    | int     | NumPy random seed for reproducibility    |
| `window`  | int     | Rolling mean window size (rows)          |
| `version` | string  | Pipeline version label in output JSON    |

---

## Signal Logic

1. **Rolling mean** is computed on the `close` column with the configured `window`.  
   The first `window - 1` rows produce `NaN` and are **excluded** from signal computation and `rows_processed`.

2. **Signal rule**:  
   `signal = 1` if `close > rolling_mean`, else `signal = 0`

3. **`signal_rate`** = `mean(signal)` over all valid (non-NaN) rows.

---

## Example `metrics.json`

```json
{
  "version": "v1",
  "rows_processed": 9996,
  "metric": "signal_rate",
  "value": 0.4991,
  "latency_ms": 42,
  "seed": 42,
  "status": "success"
}
```

### Error output format

```json
{
  "version": "v1",
  "status": "error",
  "error_message": "Required column 'close' not found. Columns present: ['open', 'high']"
}
```

---

## Validation & Error Handling

The pipeline validates:
- Config file exists and contains `seed` (int), `window` (positive int), `version` (str)
- Input CSV exists, is non-empty, is parseable, and contains a `close` column

All errors are logged, written to `metrics.json` with `"status": "error"`, and cause a non-zero exit.

---

## Reproducibility

Results are fully deterministic given the same `config.yaml` and `data.csv`:
- `numpy.random.seed(seed)` is set at job start
- Rolling mean uses a fixed `min_periods=window` (no partial windows)
