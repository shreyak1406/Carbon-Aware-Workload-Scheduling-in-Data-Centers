# Carbon-Aware Scheduling Advisor (Phase 4 data product)

A small web app that predicts how much carbon a data center job will produce and shows where to run it to emit less. It uses the three models from Phase 2 (XGBoost, Random Forest, Linear Regression).

**Team:** Shreya Kamandla, Jitendar Reddy Kanna, Naga Vamsi Parimi (CSE 4/587, University at Buffalo)

## What you can do with it

| Tab | What it does |
|---|---|
| 1. Predict one job | Describe a job, and the app predicts its carbon in every region and time of day, then recommends the best option and the possible saving. |
| 2. Upload your data | Upload a CSV of jobs. You get a prediction for every row, accuracy numbers if your file has the real carbon values, a "what if all jobs ran in one region" check, and a download of the results. |
| 3. Explore | Filter by region, server type, time of day and workload, and watch the charts change. Works on the built-in data or on your uploaded file. |
| 4. Models | See how each model scored, what drives the predictions, and try your own XGBoost settings. |

## How to run it

You need Python 3.10 or newer.

1. Open a terminal in this folder (`src/phase4`).
2. Make a clean environment and install the packages:
   ```
   python -m venv venv
   source venv/bin/activate        # on Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```
3. Train and save the models (about a minute). You can skip this step, because the app trains them by itself the first time it starts if they are missing:
   ```
   python train_models.py
   ```
4. Start the app:
   ```
   streamlit run app.py
   ```
   Your browser opens at http://localhost:8501.

## Using your own data

Upload a CSV with these columns (any extra columns are ignored):

`workload_intensity, cpu_utilization, memory_utilization, network_throughput_gbps, inlet_temperature_c, cooling_efficiency, pue, server_type, cooling_type, datacenter_region, time_of_day, energy_efficiency_class`

- Add `carbon_emission_kg` if you have it, and the app will show RMSE, MAE and R² for your file.
- `server_type`: Compute, Edge, GPU or Storage. `cooling_type`: Air, Hybrid or Liquid. `time_of_day`: Night, Off-Peak or Peak. `energy_efficiency_class`: High, Medium or Low. `datacenter_region`: APAC, EU, ME, or NA/blank (both become "Unknown").
- Rows with missing or non-numeric values are skipped, and the app tells you how many.
- Two ready-made files are in `data/`: `sample_upload.csv` (with real carbon values) and `sample_upload_no_target.csv` (without them).

## Files

| File | What it is |
|---|---|
| `app.py` | The Streamlit web app |
| `core.py` | Cleaning, the three models, training, saving and prediction code |
| `train_models.py` | Trains and saves the models into `models/` |
| `requirements.txt` | Packages needed |
| `data/DIC_Proj1_dataset.csv` | The dataset used in all phases (Kaggle, deeplumiere) |
| `data/sample_upload*.csv` | Example files for the upload tab |

## How the models were set up

- Same cleaning as Phase 1 and 2 (the region value NA becomes "Unknown").
- Same split as Phase 2: 8,000 training rows and 2,000 test rows (random seed 42).
- Measured power and compute cost are left out, because a scheduler would not know them before a job runs.
- Settings from Phase 2: XGBoost 400 trees, learning rate 0.03, depth 3, subsample 0.7, column subsample 0.7. Random Forest 200 trees, minimum leaf 3, square-root of features per split. Linear Regression with standardized numbers.
- Test results: XGBoost RMSE 8.872 kg and R² 0.682, Random Forest 9.008 and 0.672, Linear Regression 9.156 and 0.661.

## Things to know

- Predictions are about ±5.6 kg per job on average (XGBoost MAE). That is good for comparing placement options, not for exact per-job accounting.
- The dataset has no real grid carbon-intensity values, and 39.9% of regions are "Unknown".
- The CPU, memory and network values you enter should be what you expect the job to use.
- The models under-predict the very highest-emission jobs.
