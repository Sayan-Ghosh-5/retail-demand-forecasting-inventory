# Retail Demand Forecasting & Inventory Decision Engine

<p align="center">
  <strong>End-to-end SKU-store demand forecasting and inventory replenishment system built on the Walmart M5 dataset.</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white" alt="Python 3.13">
  <img src="https://img.shields.io/badge/Model-LightGBM-2EA44F" alt="LightGBM">
  <img src="https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white" alt="FastAPI">
  <img src="https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B?logo=streamlit&logoColor=white" alt="Streamlit">
  <img src="https://img.shields.io/badge/Container-Docker-2496ED?logo=docker&logoColor=white" alt="Docker">
  <img src="https://img.shields.io/badge/License-MIT-yellow" alt="MIT License">
</p>

Retail forecasts only create business value when they drive replenishment decisions. This repository pairs **leakage-safe LightGBM demand forecasting** and **empirical 90% prediction intervals** with an **inventory decision engine** that computes safety stock, reorder points, recommended order quantities, stockout/overstock risk, and SKU triage priority scores—exposed through a **FastAPI** service, a **Streamlit** dashboard, and **Docker Compose**.

---

## Key Results (Sample Mode: 100 Series, 28-Day Horizon)

Evaluated in `sample` mode (`MAX_SERIES=100`, `194,100` prepared rows from `2011-01-29` to `2016-05-22`) across **3 contiguous 28-day rolling-origin folds** with zero random shuffling:

| Metric | Seasonal Naive (7d) | LightGBM (`regression_l1`) | Improvement |
| :--- | :---: | :---: | :---: |
| **WMAPE** | 1.156 | **0.840** | **−27.4%** |
| **MAE** | 1.388 | **1.010** | **−27.3%** |
| **RMSSE** | 1.086 | **0.864** | **−20.4%** |
| **Signed Bias** | −0.035 | −0.523 | Under-forecasts (L1 median) |
| **90% Interval Coverage** | — | **0.900** | Target: `0.90` |

**28-Day Holdout Validation Snapshot** (`2016-04-25` → `2016-05-22`, `2,800` rows):
- **MAE:** `1.0359` · **WMAPE:** `0.8356` · **RMSSE:** `0.8724` · **Bias:** `−0.5464`
- **Interval Coverage:** `0.9164` · **Average Interval Width:** `3.5023` units

> **Note:** These metrics reflect `DATA_MODE=sample` (`100` `HOBBIES_1` items in store `CA_1`) rather than an official full 30,490-series M5 WRMSSE benchmark. The negative bias is reported transparently and addressed downstream via interval-driven safety stock.

---

## Architecture

```mermaid
flowchart LR
    A["Raw M5 CSVs<br/>(sales, calendar, prices)"] --> B["Validation & Prep<br/>(Wide → Long Panel)"]
    B --> C["37 Leakage-Safe Features<br/>(Lags, Shifted Rolling, Price, Calendar)"]
    C --> D["Seasonal Naive (7d)<br/>Baseline"]
    C --> E["LightGBM<br/>(regression_l1)"]
    D --> F["3-Fold Rolling-Origin<br/>Backtesting"]
    E --> F
    E --> G["Recursive 28-Day Forecast<br/>+ 90% Residual Intervals"]
    G --> H["Inventory Decision Engine<br/>(Safety Stock, ROP, Order Qty, Risk)"]
    H --> I["FastAPI + Streamlit UI"]
```

The repository supports two workflows from the same codebase:
1. **Full Local ML Pipeline (`scripts/` + `src/`):** Validates raw M5 CSVs, builds features, trains LightGBM, runs 3-fold backtesting, generates 28-day forecasts, and computes batch inventory recommendations.
2. **Lightweight Serving App (`api/` + `dashboard/`):** Serves precomputed 28-day LightGBM forecasts (`demo/forecasts/`) over FastAPI and runs the inventory decision engine interactively in Streamlit.

---

## Methodology

### 1. Data & Leakage-Safe Feature Engineering (`src/data/`, `src/features/`)
- **Wide-to-Long Preparation:** Melts M5 `d_1`–`d_1941` columns into `(series_id, date)` grain and left-joins calendar events, state SNAP flags (`snap_CA`, `snap_TX`, `snap_WI`), and weekly selling prices with `many_to_one` join validation.
- **37 Engineered Features:**
  - **Demand Lags:** `lag_1`, `lag_2`, `lag_3`, `lag_7`, `lag_14`, `lag_28`, `lag_56`
  - **Shifted Rolling Windows:** `rolling_mean_{7,14,28,56}` and `rolling_std_{7,28}` computed strictly after `shift(1)` so current/future demand never leaks into features
  - **Price Dynamics:** `current_price`, `previous_price`, `price_change`, `price_change_pct`, 28-day `rolling_average_price`, `relative_price`
  - **Calendar & Identifiers:** `day_of_week`, `week`, `month`, `quarter`, `year`, `is_weekend`, `is_month_start`, `is_month_end`, `event_indicator`, `snap_{CA,TX,WI}`, plus deterministic `zlib.crc32` hashes for hierarchy IDs (`item`, `dept`, `cat`, `store`, `state`, `series`)

### 2. Forecasting, Backtesting & Uncertainty (`src/forecasting/`, `src/evaluation/`)
- **Benchmarking:** Compares LightGBM against a recursive 7-day `SeasonalNaive(7)` baseline across 3 expanding-window 28-day folds (`run_backtest`).
- **Recursive Multi-Step Inference:** `recursive_predict` hides future `demand` as `NaN` and steps day-by-day, feeding each day's non-negative prediction back into subsequent lag/rolling features.
- **Empirical Prediction Intervals:** Computes `5th` and `95th` quantiles from out-of-sample validation residuals (`actual - forecast`) to form 90% bounds (`lower_bound`, `upper_bound`). On Fold 1 (where no earlier fold exists), validation dates are split in half chronologically so calibration and coverage evaluation remain strictly out-of-sample.
- **Metrics:** Evaluated with **MAE**, **WMAPE** (handles the 65.33% zero-demand rows where MAPE divides by zero), **RMSSE** (M5 scale-free metric), signed **Bias**, **interval coverage**, and **interval width**.

### 3. Inventory Decision Engine (`src/inventory/`)
Translates point forecasts and 90% bounds into operational replenishment decisions:
- **Daily Demand Std ($\hat{\sigma}$):** Approximated from the 90% interval width over supplier lead time $L$ via `(upper - lower) / 3.29`.
- **Safety Stock & Reorder Point:**
  - $\text{Safety Stock} = Z \cdot \hat{\sigma} \cdot \sqrt{L}$ (`Z = 1.282` for 90%, `1.645` for 95%, `2.326` for 99% service level)
  - $\text{Reorder Point} = \text{Expected Lead-Time Demand} + \text{Safety Stock}$
- **Order Quantity & Triage:** Recommends ordering up to `28-day expected demand + safety stock` whenever `current_inventory <= reorder_point`, classifies `stockout_risk` and `overstock_risk` (`LOW` / `MEDIUM` / `HIGH`), assigns an action (`REORDER`, `MONITOR`, `HOLD`, `OVERSTOCK`), and computes a `0–100` `priority_score`.

---

## Project Structure

```text
retail-demand-forecasting-inventory/
├── api/                         # FastAPI app & routes (/health, /products, /forecast, /inventory, /backtest)
├── dashboard/                   # Streamlit interactive UI & lightweight requirements
├── demo/                        # 7 demo SKUs metadata & precomputed 28-day LightGBM forecasts
├── data/                        # Raw M5 CSVs (ignored), prepared sample data, predictions
├── docs/                        # Focused design docs (architecture, data_setup, forecasting, evaluation, inventory)
├── models/                      # Native LightGBM booster (lightgbm_model.txt), feature list, metadata
├── notebooks/                   # 8 walkthrough notebooks importing reusable src/ modules
├── results/metrics/             # Validation & backtest JSON/CSV outputs
├── scripts/                     # CLI entry points for validation, prep, training, backtesting, forecasting, inventory
├── src/                         # Core production modules (data, features, forecasting, evaluation, hierarchy, inventory, utils)
├── tests/                       # unittest suite (loader, features, baseline, metrics, backtesting, inventory, API)
├── Dockerfile                   # Python 3.13-slim + libgomp1 container for API/Dashboard
├── docker-compose.yml           # Local multi-service stack (API :8000, Dashboard :8501)
├── .env.example                 # Configuration defaults (DATA_MODE, MAX_SERIES, FORECAST_HORIZON, etc.)
└── requirements.txt
```

---

## Quick Start

### 1. Local Setup (Windows PowerShell)

```powershell
git clone https://github.com/Sayan-Ghosh-5/retail-demand-forecasting-inventory.git
cd retail-demand-forecasting-inventory

python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 2. Run the End-to-End ML Pipeline

> To run on the full M5 dataset, place `calendar.csv`, `sales_train_validation.csv`, `sales_train_evaluation.csv`, `sell_prices.csv`, and `sample_submission.csv` in `data/raw/m5/` and set `DATA_MODE=full` (or keep `DATA_MODE=sample` for `MAX_SERIES=100`).

```powershell
python scripts/validate_data.py
python scripts/prepare_data.py
python scripts/train_model.py
python scripts/run_backtest.py
python scripts/generate_forecast.py --series-id HOBBIES_1_001_CA_1
python scripts/run_inventory_engine.py
```

Optional inventory CSV input for `run_inventory_engine.py`:
```powershell
python scripts/run_inventory_engine.py --inventory-file path\to\inventory.csv
# Expected columns: series_id,current_inventory,lead_time,service_level,holding_cost,stockout_cost
```

### 3. Run API, Dashboard, or Docker Stack

```powershell
# Option A: Docker Compose (starts API on :8000 and Dashboard on :8501)
docker compose up --build

# Option B: Run services directly
hypercorn api.main:app --bind 0.0.0.0:8000
streamlit run dashboard/streamlit_app.py
```

### 4. Run Tests

```powershell
python -m unittest discover -v
```

---

## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Service status and active `DATA_MODE` |
| `GET` | `/models` | Availability check for `models/lightgbm_model.txt` |
| `GET` | `/metrics` | Validation metrics from `results/metrics/validation_metrics.json` |
| `GET` | `/products` | Filterable demo SKU-store catalog (`state_id`, `store_id`, `cat_id`, `dept_id`) |
| `GET` / `POST` | `/forecast/{series_id}` · `/forecast` | 1–28 day forecast with `lower_bound` and `upper_bound` |
| `POST` | `/inventory/recommendation` | Live safety stock, reorder point, order quantity, risk, and priority score |
| `POST` | `/backtest` | Trigger rolling-origin backtest on `m5_prepared.csv` |

---

## Notebooks & Documentation

| Notebooks (`notebooks/`) | Topic | Docs (`docs/`) |
| :--- | :--- | :--- |
| `01_data_understanding.ipynb` | EDA, missingness, demand skew | [architecture.md](docs/architecture.md) |
| `02_data_preparation.ipynb` | Validation & wide-to-long prep | [data_setup.md](docs/data_setup.md) |
| `03_feature_engineering.ipynb` | Leakage-safe lags & rolling windows | [forecasting.md](docs/forecasting.md) |
| `04_baseline_forecasting.ipynb` | 7-day Seasonal Naive benchmark | [evaluation.md](docs/evaluation.md) |
| `05_lightgbm_forecasting.ipynb` | LightGBM training & gain importance | [inventory.md](docs/inventory.md) |
| `06_time_series_backtesting.ipynb` | 3-fold rolling-origin backtest | |
| `07_inventory_decision_engine.ipynb` | Intervals → reorder decisions | |
| `08_model_evaluation.ipynb` | Residual analysis & comparison | |

---

## Limitations & Roadmap

- **Sample-mode scope:** Default `sample` mode loads the first `100` rows (`CA_1` / `HOBBIES_1`), so results should not be extrapolated to all 10 stores without running `DATA_MODE=full` or stratified sampling.
- **Negative L1 bias:** `regression_l1` predicts conditional medians on zero-inflated demand (`65.3%` zeros), yielding negative bias (`-0.523`). Next steps: Tweedie/Poisson objectives or post-hoc bias calibration.
- **Global residual intervals:** Prediction intervals use pooled empirical quantiles rather than SKU-specific heteroscedastic quantile models (`alpha=0.05, 0.95`).
- **Hierarchy & constraints:** `src/hierarchy/` implements bottom-up aggregation; future work includes MinT reconciliation, supplier MOQs, and dynamic lead-time variability.

---

## License

Released under the [MIT License](LICENSE).
