import numpy as np
import pandas as pd

EQ = {"Dry Van": 0, "Flatbed": 1, "Reefer": 2}


def load(path):
    return pd.read_csv(path, parse_dates=["date"])


def clean(df):
    df = df.copy()
    df["weight"] = df["weight"].abs()
    return df


def fit_fill(train):
    return {
        "weight": train.groupby("equipment")["weight"].median().to_dict(),
        "market": train["market_index"].median(),
    }


def build(df, fill, use_market=True):
    df = clean(df)
    x = pd.DataFrame(index=df.index)
    x["distance"] = df["distance"]
    x["log_distance"] = np.log(df["distance"])
    x["equipment"] = df["equipment"].map(EQ)
    w = df["weight"].fillna(df["equipment"].map(fill["weight"]))
    x["weight"] = w
    x["weight_missing"] = df["weight"].isna().astype(int)
    x["heavy"] = (w > 40000).astype(int)
    x["dow"] = df["date"].dt.dayofweek
    x["pickup_lat"] = df["pickup_lat"]
    x["pickup_lon"] = df["pickup_lon"]
    x["delivery_lat"] = df["delivery_lat"]
    x["delivery_lon"] = df["delivery_lon"]
    if use_market:
        x["market_index"] = df["market_index"].fillna(fill["market"])
        x["market_missing"] = df["market_index"].isna().astype(int)
        x["quote_signal"] = df["quote_signal"]
    return x