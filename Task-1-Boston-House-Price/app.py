"""Task 1 web dashboard. Run: python app.py"""
from pathlib import Path
from io import StringIO
from uuid import uuid4
from collections import OrderedDict
from threading import Lock
import math
import os
import re

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import uvicorn

ROOT = Path(__file__).resolve().parent
app = FastAPI(title="Boston Housing Lab", version="1.0.0")
SEED = 42
COLUMNS = "CRIM ZN INDUS CHAS NOX RM AGE DIS RAD TAX PTRATIO B LSTAT MEDV".split()
NAMES = {
    "CRIM": ("Crime rate", "Per-capita crime rate"),
    "ZN": ("Residential zoning", "Percent of land zoned for large lots"),
    "INDUS": ("Industrial land", "Percent of non-retail business acres"),
    "CHAS": ("Charles River", "0 = no, 1 = yes"),
    "NOX": ("Nitric oxide", "Pollution concentration"),
    "RM": ("Average rooms", "Rooms per dwelling"),
    "AGE": ("Older housing", "Percent built before 1940"),
    "DIS": ("Employment distance", "Weighted distance to employment centers"),
    "RAD": ("Highway access", "Accessibility index"),
    "TAX": ("Property tax", "Historical tax rate"),
    "PTRATIO": ("Pupil–teacher ratio", "Local school ratio"),
    "LSTAT": ("Socioeconomic indicator", "Historical area-level measure"),
}
TARGETS = {"MEDV", "PRICE", "TARGET", "HOUSE_PRICE", "MEDIAN_VALUE", "MEDIAN_HOUSE_VALUE", "VALUE"}
EXCLUDED = {"B", "BLACK", "B_1000", "ID", "INDEX", "ROW_ID"}
sessions = OrderedDict()
sessions_lock = Lock()

class TrainRequest(BaseModel):
    source: str
    csv_text: str | None = Field(default=None, max_length=3_000_000)

class PredictRequest(BaseModel):
    session_id: str
    features: dict[str, float]

def normalize(s):
    return re.sub(r"[^A-Z0-9]+", "_", str(s).strip().upper()).strip("_")

def read_data(text):
    if not text or not text.strip():
        raise ValueError("Select a labeled Boston housing file first.")
    frame = pd.read_csv(StringIO(text), sep=None, engine="python", na_values=["?", "NA", "null"])
    frame.columns = [normalize(c) for c in frame.columns]
    if not TARGETS.intersection(frame.columns):
        for sep in [r"\s+", ","]:
            raw = pd.read_csv(StringIO(text), sep=sep, header=None, engine="python", na_values=["?", "NA"])
            if raw.shape[1] == 14 and pd.to_numeric(raw.iloc[0], errors="coerce").notna().sum() >= 12:
                raw.columns = COLUMNS
                return raw
        raise ValueError("No recognized target column. Expected MEDV, PRICE, TARGET or HOUSE_PRICE.")
    return frame

def synthetic_demo():
    """Fabricated data solely for exercising the UI, not internship performance."""
    rng = np.random.default_rng(SEED)
    n = 506
    rm = rng.normal(6.3, .7, n).clip(3.5, 9)
    crim = rng.exponential(3, n)
    lstat = rng.uniform(3, 30, n)
    age = rng.uniform(20, 100, n)
    ptratio = rng.uniform(13, 22, n)
    dis = rng.uniform(1, 10, n)
    medv = (9.2 * rm - .45 * lstat - .55 * crim - .55 * ptratio + rng.normal(0, 2.6, n) - 15).clip(5, 50)
    return pd.DataFrame({
        "CRIM": crim, "RM": rm, "AGE": age, "DIS": dis, "PTRATIO": ptratio, "LSTAT": lstat,
        "MEDV": medv
    })

def clean_data(frame):
    if len(frame) > 10000 or len(frame.columns) > 100:
        raise ValueError("Use a dataset of at most 10,000 rows and 100 columns.")
    if not frame.columns.is_unique:
        raise ValueError("Duplicate column names detected.")
    target = next((t for t in ["MEDV", "PRICE", "TARGET", "HOUSE_PRICE", "MEDIAN_VALUE", "MEDIAN_HOUSE_VALUE", "VALUE"] if t in frame), None)
    if target is None:
        raise ValueError("Missing recognized target column.")
    frame = frame.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    frame = frame.dropna(subset=[target]).drop_duplicates()
    X = frame.drop(columns=[c for c in frame if c in EXCLUDED or c.startswith("UNNAMED")] + [target])
    X = X.dropna(axis=1, how="all")
    # Remove constant predictors.
    X = X.loc[:, X.nunique(dropna=True) > 1]
    y = frame[target]
    if len(X) < 40 or X.shape[1] == 0 or y.nunique() < 2:
        raise ValueError("At least 40 labeled rows, one varying feature, and a varying target are needed.")
    return X, y, target

def pipeline(regressor, scale=False):
    steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale:
        steps.append(("scaler", StandardScaler()))
    return Pipeline(steps + [("regressor", regressor)])

def train(frame, source):
    X, y, target = clean_data(frame)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.2, random_state=SEED)
    usable = Xtr.columns[Xtr.notna().any()].tolist()
    Xtr, Xte = Xtr[usable], Xte[usable]
    cv = KFold(5, shuffle=True, random_state=SEED)
    models = {
        "Mean baseline": pipeline(DummyRegressor(strategy="mean")),
        "Linear regression": pipeline(LinearRegression(), True),
        "Ridge regression": pipeline(Ridge(), True),
        "Random forest": pipeline(RandomForestRegressor(n_estimators=120, min_samples_leaf=2, random_state=SEED, n_jobs=1)),
        "Extra trees": pipeline(ExtraTreesRegressor(n_estimators=120, min_samples_leaf=2, random_state=SEED, n_jobs=1)),
        "Gradient boosting": pipeline(GradientBoostingRegressor(random_state=SEED)),
    }
    board = []
    for name, model in models.items():
        score = -cross_val_score(model, Xtr, ytr, cv=cv, scoring="neg_root_mean_squared_error", n_jobs=1).mean()
        board.append({"name": name, "rmse": float(score)})
    board.sort(key=lambda v: v["rmse"])
    winner = next(item["name"] for item in board if item["name"] != "Mean baseline")
    model = models[winner].fit(Xtr, ytr)
    pred = model.predict(Xte)
    scores = {"r2": float(r2_score(yte, pred)), "mae": float(mean_absolute_error(yte, pred)),
              "rmse": float(np.sqrt(mean_squared_error(yte, pred)))}
    fields = []
    for c in usable:
        vals = Xtr[c].dropna()
        name, hint = NAMES.get(c, (c.replace("_", " ").title(), "Dataset feature"))
        mn, mx, med = float(vals.min()), float(vals.max()), float(vals.median())
        fields.append({"key": c, "name": name, "hint": hint, "min": mn, "max": mx,
                       "default": med, "binary": bool(set(vals.unique()).issubset({0,1}))})
    sid = uuid4().hex
    with sessions_lock:
        sessions[sid] = (model, usable, target, source, fields)
        while len(sessions) > 12:
            sessions.popitem(last=False)
    return {"session_id": sid, "source": source, "target": target,
            "unit": "synthetic target units" if source == "demo" else ("historical $1,000s" if target == "MEDV" else "dataset target units"),
            "rows": len(X), "train_rows": len(Xtr), "test_rows": len(Xte), "model": winner,
            "scores": scores, "comparison": board, "fields": fields,
            "scatter": [{"actual": float(a), "predicted": float(p)} for a,p in zip(yte.iloc[:250], pred[:250])],
            "target_median": float(ytr.median())}

@app.get("/")
def home():
    return FileResponse(ROOT / "index.html")

@app.get("/api/health")
def health():
    return {"status": "ok"}

@app.post("/api/train")
def train_endpoint(request: TrainRequest):
    try:
        if request.source == "demo":
            return train(synthetic_demo(), "demo")
        if request.source == "official":
            return train(read_data(request.csv_text), "official")
        raise ValueError("Choose demo or official dataset.")
    except (ValueError, pd.errors.ParserError, UnicodeError) as exc:
        raise HTTPException(400, str(exc)) from exc

@app.post("/api/predict")
def predict_endpoint(request: PredictRequest):
    with sessions_lock:
        data = sessions.get(request.session_id)
    if data is None:
        raise HTTPException(404, "Training session expired. Please train again.")
    model, keys, target, source, fields = data
    if set(request.features) != set(keys) or any(not math.isfinite(v) for v in request.features.values()):
        raise HTTPException(400, "Provide a finite number for each required feature.")
    invalid = [f["key"] for f in fields if f["binary"] and request.features[f["key"]] not in (0, 1)]
    if invalid:
        raise HTTPException(400, "Binary features must be 0 or 1.")
    values = pd.DataFrame([[request.features[k] for k in keys]], columns=keys)
    estimate = float(model.predict(values)[0])
    if not math.isfinite(estimate):
        raise HTTPException(400, "Prediction was not finite. Check input magnitudes.")
    outside = [f["name"] for f in fields if not f["min"] <= request.features[f["key"]] <= f["max"]]
    return {"estimate": estimate, "source": source, "target": target, "outside_training_range": outside}

if __name__ == "__main__":
    uvicorn.run(app, host=os.environ.get("HOST","127.0.0.1"), port=int(os.environ.get("PORT","8000")))
