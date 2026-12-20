import numpy as np
import pandas as pd
import lightgbm as lgb
from features import load, fit_fill, build

tr = load("data/train_test.csv")
va = load("data/validation.csv")
dec = load("data/december_chart_inputs.csv")
tmpl = pd.read_csv("data/validation_predictions_template.csv")

fill = fit_fill(tr)
y = np.log(tr["posted_rate"])


def model(seed):
    return lgb.LGBMRegressor(
        n_estimators=600,
        learning_rate=0.03,
        num_leaves=31,
        min_child_samples=40,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        random_state=seed,
        verbose=-1,
    )


m = model(42).fit(build(tr, fill, False), y)
pv = np.exp(m.predict(build(va, fill, False)))
out = pd.DataFrame({"load_id": va["load_id"], "predicted_rate": pv.round(2)})
out = tmpl[["load_id"]].merge(out, on="load_id", how="left")
out.to_csv("validation_predictions.csv", index=False)

city = pd.concat(
    [
        tr[["pickup", "pickup_lat", "pickup_lon"]].set_axis(["c", "lat", "lon"], axis=1),
        tr[["delivery", "delivery_lat", "delivery_lon"]].set_axis(["c", "lat", "lon"], axis=1),
    ]
).groupby("c").median()
d = dec.copy()
for k in ("pickup", "delivery"):
    d[k + "_lat"] = d[k].map(city["lat"])
    d[k + "_lon"] = d[k].map(city["lon"])
d["predicted_rate"] = np.exp(m.predict(build(d, fill, False))).round(2)
dec["predicted_rate"] = d["predicted_rate"]
dec["date"] = dec["date"].dt.strftime("%Y-%m-%d")
dec.to_csv("december_chart_inputs_filled.csv", index=False)
print(out.shape, out["predicted_rate"].isna().sum())
print(dec["predicted_rate"].describe())