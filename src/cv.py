import numpy as np
import lightgbm as lgb
from features import load, fit_fill, build

tr = load("data/train_test.csv").sort_values("date").reset_index(drop=True)
folds = [("2025-04-30", "2025-06-30"), ("2025-06-30", "2025-08-31"), ("2025-08-31", "2025-10-31")]

res = []
for c0, c1 in folds:
    a = tr[tr["date"] <= c0]
    b = tr[(tr["date"] > c0) & (tr["date"] <= c1)]
    fill = fit_fill(a)
    xa = build(a, fill, False)
    xb = build(b, fill, False)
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
    m.fit(xa, np.log(a["posted_rate"]))
    p = np.exp(m.predict(xb))
    y = b["posted_rate"].values
    mae = np.mean(np.abs(y - p))
    mape = np.mean(np.abs(y - p) / y) * 100
    res.append((mae, mape))
    print(c0, "->", c1, round(mae, 1), round(mape, 2))

print("average MAE / MAPE:", np.mean(res, axis=0).round(2))