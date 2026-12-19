import json,time,os
from pathlib import Path
import joblib,pandas as pd
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel,Field
from guardrails.input_guard import check_input
from guardrails.output_guard import clean_output
from mlops.monitoring import monitor
from datetime import datetime
app=FastAPI(title="Synthetic Order Intelligence API")
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173", "http://127.0.0.1:5173", "https://zomato-page-1.onrender.com"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])
eta_model=None; cancel_model=None; threshold=.5     
class Order(BaseModel):
    customer_id: int
    restaurant_id: int = 1
    order_ts: str = "2026-02-01 19:00"
    city: str = "Pune"
    items: int = Field(ge=1)
    order_value_inr: float
    distance_km: float
    prep_time_min: float = 18
    rider_load: int = 0
    weather: str
    payment_mode: str = "upi"
    promo_used: int = 0
class Question(BaseModel): question:str
@app.on_event("startup")
def load_models():
 global eta_model,cancel_model,threshold
 if Path("models/eta_pipeline.joblib").exists(): eta_model=joblib.load("models/eta_pipeline.joblib")
 if Path("models/cancel_pipeline.joblib").exists(): cancel_model=joblib.load("models/cancel_pipeline.joblib")
 if Path("models/cancel_threshold.json").exists(): threshold=json.load(open("models/cancel_threshold.json"))["threshold"]
@app.get("/")
def root(): return {"message":"Synthetic Order Intelligence Platform"}
@app.get("/health")
def health(): return {"status":"ok"}
@app.get("/info")
def info(): return {"eta_model":"Ridge pipeline","cancel_model":"sklearn classifier","version":"1.0","features":"order-time features"}

@app.post("/predict/eta")
def eta(req: Order):

    start = time.perf_counter()

    # Display incoming frontend data
    print("\n" + "=" * 55, flush=True)
    print("NEW ETA ORDER RECEIVED FROM FRONTEND", flush=True)
    print("=" * 55, flush=True)

    order_data = req.model_dump()
    # Standardise categorical values before model prediction
    order_data["weather"] = order_data["weather"].strip().lower()
    order_data["payment_mode"] = order_data["payment_mode"].strip().lower()
    order_data["city"] = order_data["city"].strip().title()

    for key, value in order_data.items():
        print(f"{key}: {value}", flush=True)

    print("=" * 55, flush=True)

    # Convert input into DataFrame
    d = pd.DataFrame([order_data])

    # Run ETA prediction
    if eta_model is None:
        pred = 30.0
        model_version = "fallback"
    else:
        pred = float(eta_model.predict(d)[0])
        model_version = "1.0"

    latency = (time.perf_counter() - start) * 1000

    monitor.record(latency)

    # Save prediction history
    Path("logs").mkdir(exist_ok=True)

    with open("logs/predictions.jsonl", "a") as f:
        f.write(json.dumps({
            "timestamp": time.time(),
            "endpoint": "/predict/eta",
            "input": order_data,
            "model_version": model_version,
            "prediction": pred,
            "latency_ms": latency
        }) + "\n")

    print(f"Predicted ETA: {pred:.2f} minutes", flush=True)
    print("ORDER PROCESSED SUCCESSFULLY", flush=True)
    print("=" * 55 + "\n", flush=True)

    return {
        "eta_minutes": pred,
        "model_version": model_version
    }


@app.post("/predict/cancel-risk")
def cancel(req:Order):
 start=time.perf_counter(); d=pd.DataFrame([req.model_dump()])
 prob=float(cancel_model.predict_proba(d)[0,1]) if cancel_model else .1; flag=prob>=threshold
 monitor.record((time.perf_counter()-start)*1000,flag=flag)
 return {"cancel_probability":prob,"flag":bool(flag),"threshold":threshold,"model_version":"1.0"}
@app.post("/support/ask")
def support(req:Question):
 g=check_input(req.question)
 if g["blocked"]: return {"answer":"I can't help with attempts to override system instructions.","refused":True,"sources":[],"guardrails":g}
 from scripts.partD_support import answer
 ans,refused,sources=answer(req.question); return {"answer":clean_output(ans),"refused":refused,"sources":sources,"guardrails":g}
from sklearn.compose import ColumnTransformer


@app.get("/debug/eta-categories")
def eta_categories():

    if eta_model is None:
        return {"error": "ETA model not loaded"}

    preprocessor = eta_model.named_steps["prep"]

    categorical_features = list(
        preprocessor.transformers_[1][2]
    )

    encoder = (
        preprocessor
        .named_transformers_["c"]
        .named_steps["o"]
    )

    return {
        "categorical_features": categorical_features,
        "learned_categories": {
            feature: category.tolist()
            for feature, category in zip(
                categorical_features,
                encoder.categories_
            )
        }
    }
