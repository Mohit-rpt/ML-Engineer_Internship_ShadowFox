"""Educational loan-label classification dashboard. Run python app.py."""
from collections import OrderedDict
from io import StringIO
from pathlib import Path
from threading import Lock
from uuid import uuid4
import math
import os
import re

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
import uvicorn

ROOT = Path(__file__).resolve().parent
app = FastAPI(title="Loan Model Lab", version="1.0.0")
SEED = 42
TARGETS = ["loan_status", "approval_status", "loan_approval_status", "loan_approval",
           "loan_approved", "approval", "approved", "status", "target"]
SENSITIVE = {"gender", "sex", "race", "ethnicity", "religion", "caste", "nationality",
             "married", "marital_status", "age", "person_age", "date_of_birth",
             "disability", "person_gender", "applicant_gender", "applicant_age", "birth_date"}
IDENTIFIERS = {"id", "loan_id", "application_id", "applicant_id", "customer_id", "name",
               "full_name", "email", "phone", "address", "ssn", "aadhaar", "pan"}
POST_DECISION = {"approval_date", "rejection_reason", "decision", "decision_date",
                 "loan_disbursed", "disbursed_amount", "disbursement_date", "loan_outcome",
                 "loan_default", "default_status", "repayment_status", "amount_repaid"} | set(TARGETS)
LABELS = {"y":1,"yes":1,"approved":1,"approve":1,"accepted":1,"accept":1,"true":1,
          "n":0,"no":0,"rejected":0,"reject":0,"denied":0,"declined":0,"false":0,
          "not approved":0,"not_approved":0}
sessions = OrderedDict()
lock = Lock()

class TrainRequest(BaseModel):
    source: str
    csv_text: str | None = Field(default=None, max_length=3_000_000)
    numeric_approved_value: int | None = None

class PredictRequest(BaseModel):
    session_id: str
    features: dict[str, float | str]

def normalize_column(name):
    name = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", str(name).strip())
    return re.sub(r"[^a-zA-Z0-9]+", "_", name).strip("_").lower()

def synthetic_demo():
    """Invented data only; not evidence of real credit outcomes."""
    rng = np.random.default_rng(SEED)
    n = 600
    income = rng.lognormal(8.55, .36, n).round(0)
    loan = rng.uniform(35, 280, n).round(1)
    history = rng.binomial(1, .72, n)
    employment = rng.choice(["Salaried","Self-employed"], n, p=[.72,.28])
    term = rng.choice([120,180,240,360], n)
    score = (income-5200)/1900 - (loan-135)/66 + 2.3*history - .9 + rng.normal(0,1.2,n)
    return pd.DataFrame({"ApplicantIncome":income,"LoanAmount":loan,"Credit_History":history,
                         "Employment_Status":employment,"Loan_Amount_Term":term,
                         "Loan_Status":np.where(score>0,"Y","N")})

def load_frame(text):
    if not text or not text.strip():
        raise ValueError("Select a labeled CSV first.")
    return pd.read_csv(StringIO(text), na_values=["?", "NA", "N/A", "null"])

def clean(frame, numeric_approved_value):
    if len(frame)>10000 or len(frame.columns)>100:
        raise ValueError("Use a file with at most 10,000 rows and 100 columns.")
    df=frame.copy()
    df.columns=[normalize_column(c) for c in df]
    if not df.columns.is_unique:
        raise ValueError("Duplicate column names after normalization.")
    target=next((c for c in TARGETS if c in df),None)
    if target is None:
        raise ValueError("No recognized historical approval label. Expected loan_status or approval_status.")
    for c in df.select_dtypes(include=["object","string","category"]).columns:
        df[c]=df[c].astype("string").str.strip().replace({"":pd.NA,"?":pd.NA,"NA":pd.NA,"null":pd.NA}).astype(object)
        df[c]=df[c].where(pd.notna(df[c]),np.nan)
    df=df.replace([np.inf,-np.inf],np.nan).dropna(subset=[target])
    labels=df[target].astype(str).str.strip().str.lower()
    numbers=pd.to_numeric(labels,errors="coerce")
    if numbers.notna().all() and set(numbers.unique()).issubset({0,1}):
        if numeric_approved_value not in (0,1):
            raise ValueError("Numeric labels detected. Confirm which value means historically approved and select 0 or 1.")
        df[target]=(numbers==numeric_approved_value).astype(int)
    else:
        encoded=labels.map(LABELS)
        if encoded.isna().any():
            raise ValueError("Unrecognized target values. Use a dataset labeled Y/N, Approved/Rejected, or verified 0/1.")
        df[target]=encoded.astype(int)
    df=df.drop_duplicates().reset_index(drop=True)
    excluded=[c for c in df if c!=target and (c in SENSITIVE|IDENTIFIERS|POST_DECISION or
              c.endswith("_id") or c.startswith("unnamed") or any(s in c for s in ("email","phone","address","full_name","applicant_name")))]
    X=df.drop(columns=[target]+excluded)
    y=df[target]
    if y.nunique()!=2 or y.value_counts().min()<10 or X.shape[1]==0:
        raise ValueError("Both historical label classes need at least 10 rows and usable predictors.")
    return X,y,excluded

def prepare_split(X,y):
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,random_state=SEED,stratify=y)
    Xtr,Xte=Xtr.copy(),Xte.copy()
    # Numeric inference from training data only.
    for c in Xtr:
        if not pd.api.types.is_numeric_dtype(Xtr[c]):
            observed=Xtr[c].dropna()
            if len(observed) and pd.to_numeric(observed,errors="coerce").notna().all():
                Xtr[c]=pd.to_numeric(Xtr[c],errors="coerce")
                Xte[c]=pd.to_numeric(Xte[c],errors="coerce")
    usable=[c for c in Xtr if Xtr[c].notna().any() and Xtr[c].nunique(dropna=True)>1]
    numeric=[c for c in usable if pd.api.types.is_numeric_dtype(Xtr[c])]
    # High-cardinality string columns are excluded (potential IDs / free text).
    categorical=[c for c in usable if c not in numeric and Xtr[c].nunique(dropna=True)<=35]
    usable=numeric+categorical
    if not usable:
        raise ValueError("No usable numeric or low-cardinality categorical predictors.")
    Xtr,Xte=Xtr[usable],Xte[usable]
    for c in categorical:
        for data in (Xtr,Xte):
            data[c]=data[c].map(lambda v:str(v).strip() if pd.notna(v) else np.nan)
    return Xtr,Xte,ytr,yte,numeric,categorical

def pipeline(estimator,numeric,categorical):
    transforms=[]
    if numeric:
        transforms.append(("num",Pipeline([("impute",SimpleImputer(strategy="median")),("scale",StandardScaler())]),numeric))
    if categorical:
        transforms.append(("cat",Pipeline([("impute",SimpleImputer(strategy="constant",fill_value="__MISSING__")),
                          ("onehot",OneHotEncoder(handle_unknown="ignore"))]),categorical))
    return Pipeline([("preprocess",ColumnTransformer(transforms)),("classifier",estimator)])

def positive_probability(model,X):
    return model.predict_proba(X)[:,list(model.classes_).index(1)]

def train(frame,source,numeric_approved_value=None):
    X,y,excluded=clean(frame,numeric_approved_value)
    Xtr,Xte,ytr,yte,numeric,categorical=prepare_split(X,y)
    models={
       "Prior baseline":DummyClassifier(strategy="prior"),
       "Logistic regression":LogisticRegression(max_iter=2000,random_state=SEED),
       "Decision tree":DecisionTreeClassifier(max_depth=6,random_state=SEED),
       "Random forest":RandomForestClassifier(n_estimators=100,min_samples_leaf=2,random_state=SEED,n_jobs=1),
       "Extra trees":ExtraTreesClassifier(n_estimators=100,min_samples_leaf=2,random_state=SEED,n_jobs=1),
       "Gradient boosting":GradientBoostingClassifier(random_state=SEED)
    }
    cv=StratifiedKFold(n_splits=min(5,int(ytr.value_counts().min())),shuffle=True,random_state=SEED)
    board=[]
    for name,estimator in models.items():
        candidate=pipeline(estimator,numeric,categorical)
        score=cross_val_score(candidate,Xtr,ytr,cv=cv,scoring="roc_auc",n_jobs=1,error_score="raise").mean()
        board.append({"name":name,"auc":float(score)})
    board.sort(key=lambda row:row["auc"],reverse=True)
    selected=next(row["name"] for row in board if row["name"]!="Prior baseline")
    model=pipeline(models[selected],numeric,categorical).fit(Xtr,ytr)
    prob=positive_probability(model,Xte)
    pred=(prob>=.5).astype(int)
    fpr,tpr,_=roc_curve(yte,prob)
    tn,fp,fn,tp=confusion_matrix(yte,pred,labels=[0,1]).ravel()
    scores={"accuracy":float(accuracy_score(yte,pred)),"precision":float(precision_score(yte,pred,zero_division=0)),
            "recall":float(recall_score(yte,pred,zero_division=0)),"f1":float(f1_score(yte,pred,zero_division=0)),
            "auc":float(roc_auc_score(yte,prob)),"average_precision":float(average_precision_score(yte,prob))}
    fields=[]
    for c in Xtr:
        vals=Xtr[c].dropna()
        label=c.replace("_"," ").title()
        if c in numeric:
            fields.append({"key":c,"label":label,"type":"number","default":float(vals.median()),
                           "min":float(vals.min()),"max":float(vals.max()),"binary":bool(set(vals.unique()).issubset({0,1}))})
        else:
            fields.append({"key":c,"label":label,"type":"category","default":str(vals.mode().iloc[0]),
                           "options":sorted(str(v) for v in vals.unique())})
    sid=uuid4().hex
    with lock:
        sessions[sid]=(model,fields)
        while len(sessions)>12:
            sessions.popitem(last=False)
    return {"session_id":sid,"source":source,"model":selected,"rows":len(X),
            "train_rows":len(Xtr),"test_rows":len(Xte),"scores":scores,"comparison":board,
            "confusion":[[int(tn),int(fp)],[int(fn),int(tp)]],
            "roc":[{"fpr":float(a),"tpr":float(b)} for a,b in zip(fpr,tpr)],
            "fields":fields,"historical_positive_rate":float(ytr.mean()),"excluded_count":len(excluded)}

@app.get("/")
def home():
    return FileResponse(ROOT/"index.html")

@app.get("/api/health")
def health():
    return {"status":"ok"}

@app.post("/api/train")
def train_endpoint(request:TrainRequest):
    try:
        if request.source=="demo":
            return train(synthetic_demo(),"demo")
        if request.source=="official":
            return train(load_frame(request.csv_text),"official",request.numeric_approved_value)
        raise ValueError("Choose demo or uploaded dataset.")
    except (ValueError,pd.errors.ParserError,UnicodeError) as exc:
        raise HTTPException(400,str(exc)) from exc

@app.post("/api/predict")
def predict_endpoint(request:PredictRequest):
    with lock:
        session=sessions.get(request.session_id)
    if session is None:
        raise HTTPException(404,"Training session expired. Train again.")
    model,fields=session
    if set(request.features)!={f["key"] for f in fields}:
        raise HTTPException(400,"Each model feature is required.")
    values={}
    outside=[]
    for field in fields:
        k=field["key"]
        value=request.features[k]
        if field["type"]=="number":
            try:
                value=float(value)
            except (TypeError,ValueError):
                raise HTTPException(400,f"{field['label']} must be numeric.")
            if not math.isfinite(value):
                raise HTTPException(400,f"{field['label']} must be finite.")
            if field["binary"] and value not in (0,1):
                raise HTTPException(400,f"{field['label']} must be 0 or 1.")
            if not field["min"]<=value<=field["max"]:
                outside.append(field["label"])
        elif value not in field["options"]:
            raise HTTPException(400,f"Select a known category for {field['label']}.")
        values[k]=value
    prob=float(positive_probability(model,pd.DataFrame([values]))[0])
    return {"historical_positive_probability":prob,
            "historical_label": "Approved-like historical label" if prob>=.5 else "Rejected-like historical label",
            "outside_training_range":outside,
            "disclaimer":"Educational historical-label prediction, not a credit decision."}

if __name__=="__main__":
    uvicorn.run(app,host=os.environ.get("HOST","127.0.0.1"),port=int(os.environ.get("PORT","8001")))
