# 🏙️ Digital Twin City

A simulated urban digital twin that models disaster response, evacuation, and traffic dynamics on a **real city's road network** — then trains ML models to forecast congestion, air quality, and evacuation outcomes under disaster conditions.

Built on real OpenStreetMap data for **Piedmont, California**, this project chains together geospatial data engineering, multi-agent simulation, and time-series forecasting into a single reproducible pipeline.

---

## What it does

1. **Builds a city** from real road network + infrastructure data (hospitals, shelters, fire stations)
2. **Simulates** civilians, emergency vehicles, and background traffic reacting to scheduled disasters (floods, fires, earthquakes) over 21 simulated days
3. **Trains models** (XGBoost + PyTorch LSTM) to predict traffic, air quality, evacuation rate, and emergency response time — including multi-step forecasting

```
build_city.py  →  city.graphml + city_metadata.json
       │
       ▼
 simulate.py   →  traffic_simulation.csv + simulation plots
       │
       ▼
  train.py     →  trained models + metrics.json + prediction plots
```

---

## Pipeline

### 1. `build_city.py` — City construction

- Downloads the drivable road network for the target city via [OSMnx](https://osmnx.readthedocs.io/)
- Reduces the graph to its largest connected component (ensures every node is reachable)
- Partitions the city into **N zones** using a lat/lon grid (zones drive disaster targeting, evacuation logic, and per-zone KPIs)
- Queries OSM for real **hospitals, fire stations, and shelters**, snapping each to its nearest drivable road node
- Falls back to high-degree intersection nodes for any infrastructure category missing from OSM (common in small cities)
- Estimates a **synthetic population per zone** from road network density
- Saves the tagged graph (`city.graphml`) and metadata (`city_metadata.json`)

### 2. `simulate.py` — Multi-agent disaster simulation

An hour-by-hour agent-based simulation (default: 21 days / 504 steps) featuring:

| Agent | Behavior |
|---|---|
| **Civilians** | Wander normally; evacuate to the nearest reachable shelter when a disaster hits their zone; re-route live if their path is blocked |
| **Emergency vehicles** | Deploy from fire stations toward the disaster zone; re-route around new damage |
| **Background vehicles** | Simulate ambient traffic load across the network |

**Disaster engine** — floods, fires, and earthquakes each damage the road graph differently:
- **Flood**: probabilistically removes or heavily weights edges within the affected zone
- **Fire**: spreading hazard that increases edge-removal probability over time
- **Earthquake**: city-wide random edge damage, independent of zone

**Key design decision:** agents route on a **per-timestep working graph** (`G_live`) that has disaster damage applied, rather than the static base graph. This means blocked roads are actually avoided, emergency vehicles genuinely detour, and the resulting metrics (evacuation rate, response time, traffic) are causally downstream of the disaster — which matters for the ML models trained in step 3.

Each timestep logs traffic load, AQI (modeled from traffic, weather, and disaster hazard), evacuation rate, shelter utilization, and emergency response time to `data/traffic_simulation.csv`, along with a summary plot.

### 3. `train.py` — Forecasting models

Trains two families of models on the simulation output:

**XGBoost (one-step prediction)**
- `traffic`, `aqi`, `evac_rate`, `avg_response_time`
- Features: temporal (hour, weekday), weather, network load, disaster state (type/zone/severity/hazard), evacuation state, and lag features (1, 2, 3, 24 steps back)
- Includes a **per-disaster-type metric breakdown** (flood vs. fire vs. earthquake vs. none) to see how model accuracy changes under different disaster conditions

**PyTorch LSTM (multi-step forecasting)**
- Forecasts `evac_rate` 6 steps ahead from a 24-step look-back window
- Time-ordered train/val/test split (no shuffling — this is a time series)
- Early-stopping-style checkpointing on validation loss, with an LR scheduler

Outputs: trained model files, `metrics.json`, prediction-vs-actual plots, feature importance plots, and LSTM training/forecast curves — all saved to `models/` and `data/`.

---

## Getting started

### Requirements

```
osmnx
networkx
numpy
pandas
matplotlib
scikit-learn
xgboost
torch
joblib
```

```bash
pip install osmnx networkx numpy pandas matplotlib scikit-learn xgboost torch joblib
```

### Run the pipeline

```bash
python build_city.py    # ~1-5 min, depending on OSM API response time
python simulate.py      # ~2-10 min, depending on step count / agent count
python train.py         # ~5-15 min, depending on hardware (GPU optional)
```

### Configuration

The city, zone count, simulation length, and agent counts are set as constants at the top of each script:

```python
# build_city.py
PLACE = "Piedmont, California, USA"
NUM_ZONES = 6

# simulate.py
STEPS = 24 * 21          # 21 simulated days
NUM_CIVILIANS = 40
NUM_EMERGENCY = 3

# train.py
LSTM_SEQ_LEN = 24         # look-back window (hours)
LSTM_HORIZON = 6          # forecast horizon (hours)
```

Swap `PLACE` for any [Nominatim](https://nominatim.org/)-resolvable location string to build a digital twin of a different city.

---

## Output artifacts

```
data/
├── city.graphml                        # tagged road network graph
├── city_metadata.json                  # zones, population, infrastructure
├── traffic_simulation.csv              # full simulation log
├── traffic_simulation.png              # simulation summary plot
├── lstm_training_curve.png
├── lstm_evac_forecast.png
└── {target}_prediction_vs_actual.png / {target}_feature_importance.png

models/
├── {target}_model.pkl                  # one XGBoost model per target
├── evac_lstm.pt                        # LSTM weights
├── lstm_scaler_X.pkl / lstm_scaler_y.pkl
├── feature_cols.pkl
└── metrics.json                        # full evaluation report
```

---

## Why this exists

Most traffic/urban simulations either use synthetic road networks (unrealistic) or real ones with no disaster dynamics (unhelpful for emergency planning). Digital Twin City combines both: a **real road network**, **causally consistent disaster propagation**, and agents that **actually reroute** around damage — producing training data where disasters visibly cause the downstream effects a model should learn, rather than being a disconnected label column.

## License

Add your preferred license here.
