import numpy as np
import lightgbm as lgb
from sklearn.metrics import mean_absolute_error, mean_squared_error
from features import load, fit_fill, build

tr = load("data/train_test.csv")
tr = tr.sort_values("date").reset_index(drop=True)
cut = tr["date"].max() - np.timedelta64(61, "D")
a = tr[tr["date"] <= cut]
b = tr[tr["date"] > cut]
print(len(a), len(b), a["date"].max(), b["date"].min())

fill = fit_fill(a)
ya = np.log(a["posted_rate"])
yb = b["posted_rate"].values


def score(p):
    mae = mean_absolute_error(yb, p)
    rmse = np.sqrt(mean_squared_error(yb, p))
    mape = np.mean(np.abs(yb - p) / yb) * 100
    return round(float(mae), 1), round(float(rmse), 1), round(float(mape), 2)


p = a.groupby("equipment").apply(lambda g: (g["posted_rate"] / g["distance"]).median())
base = b["distance"] * b["equipment"].map(p)
print("baseline rate/mile", score(base.values))

for use_market in (True, False):
    xa = build(a, fill, use_market)
    xb = build(b, fill, use_market)
    m = lgb.LGBMRegressor(
        n_estimators=600,
        learning_rate=0.03,
        num_leaves=31,
        min_child_samples=40,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        random_state=42,
        verbose=-1,
    )
    m.fit(xa, ya)
    pr = np.exp(m.predict(xb))
    print("lgbm use_market =", use_market, score(pr))