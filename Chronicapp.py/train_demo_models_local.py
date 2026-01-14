# train_demo_models_local.py
# Run with: python train_demo_models_local.py
# This trains demo RandomForest models and saves .pkl files used by the Streamlit app.

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import joblib
from pathlib import Path
import random, os

random.seed(42)
np.random.seed(42)

out_dir = Path(".")
def make_pima(n=2000):
    age = np.random.randint(21, 80, size=n)
    pregnancies = np.random.poisson(1.5, size=n)
    glucose = np.clip(np.random.normal(120, 30, size=n), 40, 300)
    bp = np.clip(np.random.normal(75, 12, size=n), 40, 200)
    skin = np.clip(np.random.normal(20, 10, size=n), 5, 99)
    insulin = np.clip(np.random.normal(80, 40, size=n), 15, 900)
    bmi = np.clip(np.random.normal(28, 6, size=n), 12, 60)
    dpf = np.clip(np.random.normal(0.5, 0.3, size=n), 0, 3)
    logits = -5 + 0.03*(glucose) + 0.06*(bmi) + 0.02*(age) + 0.4*(pregnancies/(pregnancies+1))
    prob = 1/(1+np.exp(-logits))
    outcome = (np.random.rand(n) < prob).astype(int)
    df = pd.DataFrame({
        "pregnancies": pregnancies,
        "glucose": glucose,
        "bloodpressure": bp,
        "skinthickness": skin,
        "insulin": insulin,
        "bmi": bmi,
        "dpf": dpf,
        "age": age,
        "outcome": outcome
    })
    return df

def make_cardio(n=3000):
    age = np.random.randint(20, 85, size=n)
    height = np.random.randint(140, 200, size=n)
    weight = np.clip(np.random.normal(75, 15, size=n), 40, 160)
    ap_hi = np.clip(np.random.normal(125,20,size=n), 80, 240)
    ap_lo = np.clip(np.random.normal(80,12,size=n), 40, 150)
    cholesterol = np.random.choice([1,2,3], size=n, p=[0.7,0.25,0.05])
    gluc = np.random.choice([1,2,3], size=n, p=[0.85,0.12,0.03])
    smoke = np.random.binomial(1, 0.15, size=n)
    alco = np.random.binomial(1, 0.07, size=n)
    active = np.random.binomial(1, 0.6, size=n)
    logits = -7 + 0.03*(age) + 0.02*(ap_hi) + 0.8*(cholesterol==3) + 0.4*(smoke)
    prob = 1/(1+np.exp(-logits))
    cardio = (np.random.rand(n) < prob).astype(int)
    df = pd.DataFrame({
        "age": age,
        "height": height,
        "weight": weight,
        "ap_hi": ap_hi,
        "ap_lo": ap_lo,
        "cholesterol": cholesterol,
        "gluc": gluc,
        "smoke": smoke,
        "alco": alco,
        "active": active,
        "cardio": cardio
    })
    return df

def train_and_save():
    print("Creating synthetic datasets...")
    pima = make_pima(2500)
    cardio = make_cardio(3000)

    # Diabetes model
    print("Training diabetes model ...")
    Xp = pima.drop(columns=["outcome"])
    yp = pima["outcome"]
    scaler_p = StandardScaler()
    Xp_s = scaler_p.fit_transform(Xp)
    rf_p = RandomForestClassifier(n_estimators=200, random_state=42)
    rf_p.fit(Xp_s, yp)
    joblib.dump(rf_p, out_dir/"rf_diabetes_model.pkl")
    joblib.dump(scaler_p, out_dir/"scaler_diabetes.pkl")
    print("Saved rf_diabetes_model.pkl and scaler_diabetes.pkl")

    # Cardio model
    print("Training cardio model ...")
    Xc = cardio.drop(columns=["cardio"])
    yc = cardio["cardio"]
    scaler_c = StandardScaler()
    Xc_s = scaler_c.fit_transform(Xc)
    rf_c = RandomForestClassifier(n_estimators=200, random_state=42)
    rf_c.fit(Xc_s, yc)
    joblib.dump(rf_c, out_dir/"rf_cardio_model.pkl")
    joblib.dump(scaler_c, out_dir/"scaler_cardio.pkl")
    print("Saved rf_cardio_model.pkl and scaler_cardio.pkl")

if __name__ == "__main__":
    train_and_save()
