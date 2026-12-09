# Predicting Pothole Repair Times in Chicago

Can we predict how many days the City of Chicago will take to fix a reported pothole?
This project cleans ~560,000 historical 311 pothole requests (2009–2018), engineers workload
features, compares regression models, and wraps the final model in an AI assistant that
residents could chat with.

*Group final project, ASDS 5302 (Fall 2026), University of Texas at Arlington.*

## Key results

Models were trained on 2011–2016 and tested on 2017–2018 (a **time-based split**, so the
model only learns from the past, the way it would be used in real life).

| Model | MAE (days) | Within 7 days |
|---|---|---|
| Always guess the median (baseline) | 16.12 | – |
| Linear regression | 15.94 | – |
| Linear regression, log target | 14.83 | 65.3% |
| XGBoost, log target | 14.58 | 64.0% |
| **CatBoost, log target** | **14.56** | **64.1%** |

**What I learned**
- **Changing the target helped more than changing the model.** Repair times are heavily
  right-skewed (median 5 days, max 835), so a log target cut the error more than switching to
  gradient boosting did.
- **The bottleneck is the data, not the algorithm.** All the tree models scored about the same.
  Real gains would need features the dataset doesn't have, like crew schedules, weather and budget.
- **City-wide backlog** (requests still open on the day a new one comes in) was the strongest
  predictor. I engineered it, because no column in the raw data measured workload.
- **Random vs. time split matters.** In notebook 04, a random 80/20 split gives XGBoost
  R² ≈ 0.36, while a time split gives much lower scores. The time split is the honest number.

## AI assistant demo

`05_ai_assistant_demo.ipynb` is a chat assistant built with **LangChain + a local LLM
(Qwen 2.5 7B via Ollama) + Gradio**. When someone reports a pothole it:
1. checks for duplicate reports at that address in the last 30 days, and
2. estimates the repair time using the trained XGBoost model.

City workers can also ask about open requests and the most-reported addresses.

## Project structure

```
notebooks/
  01_data_cleaning.ipynb          # raw 311 export -> clean dataset, target variable, prior-reports feature
  02_feature_engineering.ipynb    # backlog (workload) features, day of week, log target
  03_models_time_split.ipynb      # baseline, linear, XGBoost, CatBoost with a time-based split
  04_final_model_and_shap.ipynb   # tuned XGBoost, SHAP explanations, saves the model
  05_ai_assistant_demo.ipynb      # LangChain + Ollama + Gradio assistant
data/                             # CSVs not included (too large), see data/README.md
models/                           # pothole_model.joblib is created by notebook 04
```

## How to run

```bash
pip install -r requirements.txt
```
1. Download the raw data (see `data/README.md`) into `data/export.csv`.
2. Run the notebooks in order, 01 → 05.
3. For notebook 05, install [Ollama](https://ollama.com) and run `ollama pull qwen2.5:7b`.

## Limitations
- The data only covers 2011–2018, so the model describes the past, not current repair times.
- R² is low (most repairs are quick, while a few take months), so MAE is the main metric.
- The assistant only gives estimates for addresses that appear in the data.

## Tools
Python, pandas, NumPy, scikit-learn, XGBoost, CatBoost, SHAP, matplotlib, LangChain, Ollama, Gradio
