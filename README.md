# GSMaP Rainfall Bias Correction

Super AI Engineer Season 5 hackathon "GSMaP Precipitation Bias Correction", organized by the Hydro-Informatics Institute (HII) and AIAT, May 2025. Team project; our team placed Winner.
My part: the graph neural network over neighbouring stations, the XGBoost feature pipeline, and the PBIASabs evaluation and error analysis. Teammates' models are listed under "What didn't work" and are not included.

## Question

GSMaP_NOW gives near-real-time satellite rainfall for any location, but at a rain gauge it can be far off. Given GSMaP rainfall and weather covariates at 495 HII stations, can we predict what each gauge measured, hour by hour? And does it help to look at neighbouring stations at the same hour?

Metric (from the competition): PBIASabs = 100 · Σ|pred − obs| / Σ obs over all station-hours. Lower is better.

## Data and split

- 495 HII gauge stations with latitude and longitude (an elevation file was also provided).
- Hourly values per station: GSMaP_NOW rainfall, gauge rainfall (the target), temperature, pressure, humidity.
- Training period 2015-2020: **52,608** hours x 495 stations. Test period 2021-2024: **35,064** hours, covariates only; gauge values were hidden.
- Aggregated to daily totals, GSMaP matched the gauge exactly on **454,757** of **1,085,040** training station-days.
- This repo splits by time: the last 20% of training hours (late October 2019 to the end of 2020) are validation. My original notebooks split at random (rows for XGBoost, hourly graphs for the GNN), which lets neighbouring hours of the same storm sit on both sides of the split.

The data is not redistributable. File schemas are in [data/README.md](data/README.md).

## Baseline

Two references, both computed by the scripts next to every model score:

1. Raw GSMaP, used as the prediction unchanged.
2. Per-station empirical quantile mapping: map each GSMaP value to the gauge value at the same quantile, with 1,000 quantiles fitted on the training period. This was in my notebook as a standalone correction.

## Method

```
wide CSVs (one column per station)
  -> long table (timestamp, station, gsmap, temperature, pressure, humidity, obs)
  -> features -> time-ordered split -> GNN or XGBoost
  -> post-process: round to 0.1, set values <= 0.1 to 0
  -> wide submission (index, Year, Month, Day, Hour, 495 stations)
```

The model is chosen by the config: `configs/gnn.yaml` or `configs/xgb.yaml`.

**Station graph neural network** (`src/gsmap_bc/gnn.py`, `graph.py`)

- One graph per hour. Nodes are the 495 stations. Each station is linked to its k = 12 nearest stations by Euclidean distance on (lat, long) in degrees, with edge weight exp(−d² / 2σ²), σ = 0.09.
- Node features: GSMaP, temperature, pressure, humidity, and sin/cos of hour of day and day of year. Standardised with training-split statistics.
- Target: bias = gauge − GSMaP. Prediction = GSMaP + predicted bias.
- Layers: SAGEConv(8 → 64) → ReLU → GATConv(64 → 32, 4 heads, dropout 0.1) → ReLU → MLP(128 → 64 → 1).
- MSE loss, AdamW (lr 3e-5, weight decay 1e-6), 4 hourly graphs per batch, up to 100 epochs with early stopping (patience 10) on validation MSE, mixed precision on CUDA.
- The graph is the same every hour, so a batch is built by offsetting one edge index B times instead of storing 52,608 graph objects. The original notebook cached every hourly graph in a PyTorch Geometric `InMemoryDataset`.

**XGBoost** (`src/gsmap_bc/features.py`, `xgb_model.py`)

- One row per station-hour. Features: station code, GSMaP, temperature, humidity, pressure; sin/cos of hour, weekday and month; for GSMaP, temperature, humidity and pressure: lags of 24, 48 and 168 hours, 24-hour rolling mean, std and sum, and magnitudes of FFT components 1-2 over the trailing 24 hours.
- Target: gauge rainfall directly.
- `XGBRegressor`: 1,000 trees, learning rate 0.03, max depth 8, subsample 0.8, column sample 0.8, L1 0.5, L2 1.0, `hist`, early stopping after 20 rounds without validation improvement.
- Other things I tried in the notebook and did not port: a daily-aggregated variant, and a loop over linear regression, KNN, XGBoost, LightGBM and CatBoost on the same features.

**What this repo fixes compared with my original notebooks**

1. Time-ordered validation split instead of random splits (see above).
2. Edge weights. The original passed the Gaussian weights to `GATConv` without `edge_dim`, so the layer ignored them, and `SAGEConv` takes no weights at all. The distance weighting had no effect. Here the weight goes into the GAT attention as a 1-d edge feature (`GATConv(edge_dim=1)`). SAGEConv still uses an unweighted mean. Setting `gnn.use_edge_weight: false` reproduces the original behaviour.
3. Edge direction. The original edge index was (station → its neighbours), so in PyTorch Geometric each station received messages from the stations that listed it as a neighbour, not from its own nearest neighbours. Reversed here.
4. Scaler handling. The original saved `scaler.pkl` in a shared working folder. At test time the GNN loaded a scaler the XGBoost pipeline had written there (the inference log lists the XGBoost scaler's 11 feature names), so test inputs were scaled differently from training inputs. Here the feature means and stds are saved inside the model checkpoint.
5. Validation score. The original GNN `evaluate()` computed PBIASabs on the bias target over the training set. Here it is computed on corrected rainfall over the validation split.
6. Per-station sequence features. The original shifted and rolled the whole long column, so lags and windows crossed from one station into the next, and it took a single FFT over the full column, so row i got the magnitude of frequency i. Here lags, rolling windows and a trailing-window FFT are computed inside each station's series and only look backwards.
7. No feature standardisation before XGBoost. Trees are not affected by it.

## Results

| metric | test set | baseline (raw GSMaP) | mine |
|---|---|---|---|
| PBIASabs (%) | 2021-2024 hidden test, 495 stations, hourly | [TODO: raw GSMaP PBIASabs on the test period] | [TODO: PBIASabs of the winning team submission] |

The team won the competition. My notebooks do not record which model or blend produced the final team submission: [TODO: model behind the winning submission]. The cleaned code in this repo has only been run on synthetic data: [TODO: validation PBIASabs of this repo's GNN and XGBoost on the real training data].

## What didn't work

- **My first GNN.** 4 node features (GSMaP, temperature, pressure, humidity), k = 8, σ = 0.1, trained on all training hours. Scored against test-period gauge observations over **17,341,830** station-hours, its submission had PBIASabs **215.2291%**, with a mean absolute error of **0.2946** per station-hour against a mean observed value of **0.1369**. Errors were worst in the wet season: per-month MAE was **0.657** in September, **0.565** in July and **0.512** in August, against **0.074** in December. While porting the code I found the scaler mix-up, the unused edge weights and the reversed edges listed above. I cannot say how much each one cost without rerunning on the data.
- **Scores I don't report.** The GNN notebook's own "PBIASabs" was computed on the bias target. The XGBoost notebook's validation scores came from random row splits. Neither tells you how the model does on future hours.
- **Training only on rainy hours.** One XGBoost variant dropped all rows where the gauge read zero. A model trained that way never sees a dry hour, so it cannot learn to predict zero.
- **Second GNN.** I added time features, k = 12 and early stopping on a random 80/20 split of hours, but did not score its test predictions, so I cannot say whether it fixed anything.
- **Teammates' components (not included):**
  - AutoGluon ensemble built around LightGBM.
  - Keras 1D-CNN that predicts all stations jointly. Its training notebook fit on test-period gauge data, which is a leak.
  - Chronos time-series forecasting. It did not produce usable results.
  - A Colab preprocessing notebook.

## Next steps

- Run both cleaned models on the real data with the time-ordered split, and fill in the TODOs above.
- Ablate `use_edge_weight` and the edge direction to see whether the neighbour graph helps at all.
- Use the elevation file as a node feature.
- Try a rain/no-rain classifier in front of the amount regressor, so dry hours come out as exactly zero.
- Blend GNN and XGBoost predictions, weighted on the validation split.

## How to reproduce

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
pip install -e .

# put the competition files under data/ (see data/README.md), then:
python scripts/train.py --config configs/gnn.yaml
python scripts/evaluate.py --config configs/gnn.yaml
python scripts/train.py --config configs/xgb.yaml
python scripts/evaluate.py --config configs/xgb.yaml

# no data needed: synthetic 20 stations x 200 hours, tiny model, 2 epochs
python scripts/train.py --config configs/gnn.yaml --dry-run
python scripts/evaluate.py --config configs/xgb.yaml --dry-run
pytest -q
```

`train.py` saves the model and `val_metrics.json` (raw GSMaP, quantile mapping, model) to `outputs/<model>/`. `evaluate.py` writes `outputs/<model>/submission.csv` in the sample-submission layout. If `data.test_obs` points to gauge data for 2021-2024, it also writes `test_metrics.json`. Seeds are set from the config. The real GNN run needs a GPU and enough RAM to hold the training period as a (52,608 x 495 x 8) float32 array.

## Based on

- Inductive Representation Learning on Large Graphs (Hamilton, Ying, Leskovec, 2017) - https://arxiv.org/abs/1706.02216
- Graph Attention Networks (Veličković, Cucurull, Casanova, Romero, Liò, Bengio, 2017) - https://arxiv.org/abs/1710.10903
- XGBoost: A Scalable Tree Boosting System (Chen, Guestrin, 2016) - https://arxiv.org/abs/1603.02754
- Fast Graph Representation Learning with PyTorch Geometric (Fey, Lenssen, 2019) - https://arxiv.org/abs/1903.02428
- GSMaP: Global Satellite Mapping of Precipitation (JAXA, official page) - https://sharaku.eorc.jaxa.jp/GSMaP/
