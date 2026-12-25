import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from xgboost import XGBRegressor

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "data" / "padel_rackets.csv"
CATS = ["vendor", "shape", "balance", "game_level", "frame", "surface", "color", "racket_type"]

df = pd.read_csv(DATA, sep=";")[CATS + ["price"]].drop_duplicates()
df["price"] = pd.to_numeric(df["price"], errors="coerce")
df = df.dropna(subset=["price"])
df[CATS] = df[CATS].fillna("Unknown")
q1, q3 = df["price"].quantile([0.25, 0.75])
margin = 1.5 * (q3 - q1)
df = df[df["price"].between(q1 - margin, q3 + margin) & (df["price"] > 100)]

X = pd.get_dummies(df[CATS], drop_first=True).astype(float)
y = df["price"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

rf = RandomForestRegressor(n_estimators=600, max_depth=20, random_state=42)
grid = GridSearchCV(
    XGBRegressor(random_state=42),
    {"n_estimators": [300, 500, 700], "max_depth": [4, 6, 8],
     "learning_rate": [0.01, 0.03, 0.05], "subsample": [0.8, 1],
     "colsample_bytree": [0.8, 1]},
    cv=5, scoring="neg_root_mean_squared_error", n_jobs=-1)
grid.fit(X_train, y_train)
models = {"Random Forest": rf.fit(X_train, y_train), "XGBoost": grid.best_estimator_}

cv = {}
for name, model in models.items():
    pred = model.predict(X_test)
    cv[name] = cross_val_score(model, X_train, y_train, cv=5, scoring="r2").mean()
    print(f"{name}: R2={r2_score(y_test, pred):.3f} "
          f"RMSE={np.sqrt(mean_squared_error(y_test, pred)):.2f} CV={cv[name]:.3f}")

best = max(cv, key=cv.get)
(HERE / "models").mkdir(exist_ok=True)
with open(HERE / "models" / "price_model.pkl", "wb") as f:
    pickle.dump({"model": models[best], "columns": X.columns.tolist()}, f)
print("Modele retenu :", best)
