"""
Bergamo pipeline (mirrors Group2_Bergamo_Final_Pipeline.ipynb) without DuckDB, so the
Streamlit app only needs pandas + scikit-learn.

Label rule : price_per_guest = valid nightly price / accommodates (accommodates >= 1)
             Competitive (1) = at/below the TRAINING-set median price_per_guest within
             its room type; Other (0) = above.

Two data modes
--------------
* "full"  : the DETAILED Inside Airbnb file (listings.csv.gz) is available -> has `accommodates`,
            bedrooms, amenities and the label rule is applied exactly as written.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, mean_absolute_error,
                             precision_score, r2_score, recall_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

SEED = 42
MAX_PPG = 500.0
MIN_GROUP = 5
CENTRE_LAT, CENTRE_LON = 45.6983, 9.6773
MIN_N = 10  # small-group suppression for aggregate displays

# Identity / free-text columns are dropped at ingest (privacy by design, as in the notebook)
DROP_AT_INGEST = [
    "listing_url", "name", "description", "picture_url", "host_id", "host_url",
    "host_profile_id", "host_profile_url", "host_name", "host_location", "host_about",
    "host_picture_url", "host_thumbnail_url", "price_quote_raw", "neighbourhood_overview",
    "host_neighbourhood", "host_thumbnail_url",
]

# Leakage columns (anything that encodes price or is a post-outcome estimate)
LEAKAGE = {
    "price_per_guest": "Regression target itself (the label is cut from it).",
    "price_num": "Nightly price: price_per_guest = price / accommodates, so it encodes the answer.",
    "price_quote_price_per_night": "A quoted nightly price for a sample stay: a copy of the price.",
    "estimated_revenue_l365d": "Inside Airbnb estimate = price x occupancy, so price is baked in.",
    "estimated_occupancy_l365d": "Post-outcome demand estimate derived from review rates.",
    "review_scores_value": "Guests' verdict on value-for-money AFTER the stay: encodes how they judged price.",
}

AMEN_FLAGS = {
    "am_wifi": "wifi", "am_kitchen": "kitchen", "am_aircon": "air conditioning",
    "am_parking": "parking", "am_washer": "washer", "am_dishwasher": "dishwasher",
    "am_pool": "pool", "am_view": "view", "am_balcony": ("balcony", "patio"),
    "am_elevator": "elevator",
}

FILE_NAMES = {
    "listings_summary": ["listings.csv"],
    "listings_detailed": ["listings.csv.gz", "listings_csv.gz"],
    "neighbourhoods": ["neighbourhoods.csv"],
    "reviews": ["reviews.csv", "reviews.csv.gz", "reviews_csv.gz"],
    "calendar": ["calendar.csv.gz", "calendar_csv.gz", "calendar.csv"],
}


# ----------------------------------------------------------------------------- file helpers
def find_file(search_dirs, key):
    for d in search_dirs:
        for n in FILE_NAMES[key]:
            p = Path(d) / n
            if p.exists():
                return p
    return None


def read_csv_any(src, **kw):
    """Read csv / csv.gz from a path or an uploaded file object."""
    name = getattr(src, "name", str(src))
    comp = "gzip" if str(name).endswith(".gz") else "infer"
    return pd.read_csv(src, compression=comp, **kw)


# ----------------------------------------------------------------------------- loading
def load_listings(summary_path=None, detailed_src=None):
    """Return (listings_df, mode). Detailed file wins when present."""
    if detailed_src is not None:
        df = read_csv_any(detailed_src, low_memory=False)
        mode = "full" if "accommodates" in df.columns else "proxy"
    elif summary_path is not None:
        df = read_csv_any(summary_path, low_memory=False)
        mode = "full" if "accommodates" in df.columns else "proxy"
    else:
        raise FileNotFoundError("No listings file found.")
    df = df.drop(columns=[c for c in DROP_AT_INGEST if c in df.columns])
    if "neighbourhood_cleansed" in df.columns:
        df["neighbourhood"] = df["neighbourhood_cleansed"]
    return df, mode


def calendar_features(path, chunksize=250_000):
    """Chunked aggregation of the calendar -> one row per listing (never holds it all)."""
    parts = []
    ref = None
    for ch in pd.read_csv(path, chunksize=chunksize, parse_dates=["date"]):
        if ref is None or ch["date"].min() < ref:
            ref = ch["date"].min()
        ch["is_avail"] = (ch["available"] == "t").astype(int)
        parts.append(ch[["listing_id", "date", "is_avail", "minimum_nights"]])
    cal = pd.concat(parts, ignore_index=True)
    cal["d30"] = cal["date"] < ref + pd.Timedelta(days=30)
    cal["d90"] = cal["date"] < ref + pd.Timedelta(days=90)
    cal["wkend"] = cal["date"].dt.dayofweek.isin([4, 5])
    g = cal.groupby("listing_id")
    out = pd.DataFrame({
        "cal_days": g.size(),
        "cal_avail_rate": g["is_avail"].mean(),
        "cal_avail_30d": cal[cal["d30"]].groupby("listing_id")["is_avail"].mean(),
        "cal_avail_90d": cal[cal["d90"]].groupby("listing_id")["is_avail"].mean(),
        "cal_avail_weekend": cal[cal["wkend"]].groupby("listing_id")["is_avail"].mean(),
        "cal_avail_weekday": cal[~cal["wkend"]].groupby("listing_id")["is_avail"].mean(),
        "cal_min_nights_avg": g["minimum_nights"].mean(),
        "cal_min_nights_max": g["minimum_nights"].max(),
    })
    out["cal_weekend_gap"] = out["cal_avail_weekend"] - out["cal_avail_weekday"]
    return out.reset_index(), ref


def review_features(path, ref):
    rv = pd.read_csv(path, usecols=["listing_id", "date"], parse_dates=["date"])
    g = rv.groupby("listing_id")["date"]
    out = pd.DataFrame({
        "rev_total": g.size(),
        "rev_last_365d": rv[rv["date"] >= ref - pd.Timedelta(days=365)].groupby("listing_id").size(),
        "rev_last_90d": rv[rv["date"] >= ref - pd.Timedelta(days=90)].groupby("listing_id").size(),
        "rev_days_since_last": (ref - g.max()).dt.days,
        "rev_days_since_first": (ref - g.min()).dt.days,
    })
    out[["rev_total", "rev_last_365d", "rev_last_90d"]] = out[["rev_total", "rev_last_365d", "rev_last_90d"]].fillna(0)
    return out.reset_index()


def haversine_km(lat, lon, lat0=CENTRE_LAT, lon0=CENTRE_LON):
    lat, lon = np.radians(lat), np.radians(lon)
    lat0, lon0 = np.radians(lat0), np.radians(lon0)
    a = np.sin((lat - lat0) / 2) ** 2 + np.cos(lat0) * np.cos(lat) * np.sin((lon - lon0) / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


def parse_price(s):
    return pd.to_numeric(s.astype(str).str.replace(r"[$,€]", "", regex=True), errors="coerce")


# ----------------------------------------------------------------------------- matrix
def build_matrix(lst, mode, cal_feat, rev_feat):
    d = lst.copy()
    d["price_num"] = parse_price(d["price"])
    out = pd.DataFrame({"listing_id": d["id"]})
    out["room_type"] = d["room_type"].values
    out["neighbourhood"] = d["neighbourhood"].values
    out["lat"] = d["latitude"].round(3).values
    out["lon"] = d["longitude"].round(3).values  # rounded to ~100 m, as in the notebook
    out["dist_centre_km"] = haversine_km(d["latitude"], d["longitude"]).values
    out["min_nights_listing"] = d["minimum_nights"].values

    if mode == "full":
        out["accommodates"] = d["accommodates"].values
        out["bedrooms"] = d.get("bedrooms", np.nan)
        out["beds"] = d.get("beds", np.nan)
        if "bathrooms_text" in d.columns:
            bt = d["bathrooms_text"].astype(str)
            out["bathrooms"] = np.where(bt.str.contains("half", case=False), 0.5,
                                        pd.to_numeric(bt.str.extract(r"([0-9]+\.?[0-9]*)")[0], errors="coerce"))
            out["shared_bath"] = bt.str.contains("shared", case=False).astype(int)
        if "amenities" in d.columns:
            am = d["amenities"].fillna("").astype(str)
            out["n_amenities"] = am.apply(lambda s: len(re.findall(r'"[^"]+"', s)) if s else 0)
            for col, kw in AMEN_FLAGS.items():
                kws = (kw,) if isinstance(kw, str) else kw
                out[col] = am.str.lower().apply(lambda s: int(any(k in s for k in kws)))
        for src, dst in [("property_type", "property_type"), ("host_is_superhost", "host_superhost"),
                         ("host_identity_verified", "host_verified")]:
            if src in d.columns:
                out[dst] = d[src].values if dst == "property_type" else (d[src] == "t").astype(int).values
        if "calculated_host_listings_count" in d.columns:
            out["host_n_listings"] = d["calculated_host_listings_count"].values
        if "license" in d.columns:
            out["has_license"] = d["license"].notna().astype(int).values
        for c in ["review_scores_rating", "review_scores_accuracy", "review_scores_cleanliness",
                  "review_scores_checkin", "review_scores_communication", "review_scores_location"]:
            if c in d.columns:
                out[c] = d[c].values
        for c in ["price_quote_price_per_night", "estimated_revenue_l365d", "estimated_occupancy_l365d",
                  "review_scores_value"]:
            if c in d.columns:  # kept ONLY so the leakage table can be shown; never a model input
                out[c] = d[c].values
        denom = d["accommodates"]
    else:
        out["host_n_listings"] = d.get("calculated_host_listings_count", np.nan)
        out["has_license"] = d["license"].notna().astype(int).values if "license" in d.columns else np.nan
        out["number_of_reviews"] = d.get("number_of_reviews", np.nan)
        out["reviews_per_month"] = d.get("reviews_per_month", np.nan)
        out["availability_365"] = d.get("availability_365", np.nan)
        denom = pd.Series(1, index=d.index)  # PROXY: no accommodates in the summary file

    out["price_num"] = d["price_num"].values
    out["price_per_guest"] = (d["price_num"] / denom).values

    out = out.merge(cal_feat, on="listing_id", how="left").merge(rev_feat, on="listing_id", how="left")
    for c in ["rev_total", "rev_last_365d", "rev_last_90d"]:
        out[c] = out[c].fillna(0)

    ok = (out["price_num"] > 0) & (out["price_per_guest"] <= MAX_PPG)
    if mode == "full":
        ok &= out["accommodates"] >= 1
    return out[ok].reset_index(drop=True)


def feature_groups(mm, mode):
    have = set(mm.columns)
    if mode == "full":
        app_num = ["accommodates", "bedrooms", "n_amenities"] + list(AMEN_FLAGS) + ["lat", "lon", "dist_centre_km"]
        extra_num = ["beds", "bathrooms", "shared_bath", "min_nights_listing", "host_superhost", "host_verified",
                     "host_n_listings", "has_license", "review_scores_rating", "review_scores_accuracy",
                     "review_scores_cleanliness", "review_scores_checkin", "review_scores_communication",
                     "review_scores_location"]
        extra_cat = ["property_type"]
    else:
        app_num = ["lat", "lon", "dist_centre_km", "min_nights_listing"]
        extra_num = ["host_n_listings", "has_license", "number_of_reviews", "reviews_per_month", "availability_365"]
        extra_cat = []
    cal_num = ["cal_avail_rate", "cal_avail_30d", "cal_avail_90d", "cal_avail_weekend", "cal_avail_weekday",
               "cal_weekend_gap", "cal_min_nights_avg", "cal_min_nights_max"]
    rev_num = ["rev_total", "rev_last_365d", "rev_last_90d", "rev_days_since_last", "rev_days_since_first"]
    app_cat = ["room_type", "neighbourhood"]
    keep = lambda cols: [c for c in cols if c in have]
    full_num = keep(app_num + extra_num + cal_num + rev_num)
    full_cat = keep(app_cat + extra_cat)
    assert not (set(full_num + full_cat) & set(LEAKAGE)), "leakage column slipped into features"
    return keep(app_num), keep(app_cat), full_num, full_cat


# ----------------------------------------------------------------------------- split + label
def split_and_label(base):
    prov = (base["price_per_guest"] <= base.groupby("room_type")["price_per_guest"].transform("median")).astype(int)
    tr_pos, _ = train_test_split(np.arange(len(base)), test_size=0.2, random_state=SEED, stratify=prov)
    mm = base.copy()
    mm["split"] = "test"
    mm.loc[mm.index[tr_pos], "split"] = "train"
    tr = mm[mm["split"] == "train"]
    grp = tr.groupby("room_type")["price_per_guest"].agg(n_train="count", median_ppg="median")
    overall = tr["price_per_guest"].median()
    cut = mm["room_type"].map(lambda r: grp.loc[r, "median_ppg"]
                              if (r in grp.index and grp.loc[r, "n_train"] >= MIN_GROUP) else overall)
    mm["competitive"] = (mm["price_per_guest"] <= cut).astype(int)
    return mm, grp, overall


def make_prep(num, cat, scale):
    steps = [("impute", SimpleImputer(strategy="median", add_indicator=True))]
    if scale:
        steps.append(("scale", StandardScaler()))
    return ColumnTransformer([
        ("num", Pipeline(steps), num),
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=30, sparse_output=False), cat),
    ])


def make_pipe(model, scale, num, cat):
    return Pipeline([("prep", make_prep(num, cat, scale)), ("model", model)])


# ----------------------------------------------------------------------------- train + evaluate
def train_and_evaluate(mm, mode):
    app_num, app_cat, full_num, full_cat = feature_groups(mm, mode)
    train, test = mm[mm["split"] == "train"], mm[mm["split"] == "test"]
    Xtr_full, Xte_full = train[full_num + full_cat], test[full_num + full_cat]
    Xtr_app, Xte_app = train[app_num + app_cat], test[app_num + app_cat]
    ytr, yte = train["competitive"], test["competitive"]

    specs = {
        "Logistic Regression (baseline)": (LogisticRegression(max_iter=1000), True, "full"),
        "Decision Tree": (DecisionTreeClassifier(random_state=SEED), False, "full"),
        "Random Forest": (RandomForestClassifier(random_state=SEED), False, "full"),
        "BU: KNN comparable listings": (KNeighborsClassifier(), True, "full"),
        "BU: App-ready RF (host inputs only)": (RandomForestClassifier(random_state=SEED), False, "app"),
    }
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    grid = np.round(np.arange(0.10, 0.91, 0.01), 2)
    rows, models = [], {}
    for name, (est, scale, feats) in specs.items():
        num, cat = (full_num, full_cat) if feats == "full" else (app_num, app_cat)
        Xtr, Xte = (Xtr_full, Xte_full) if feats == "full" else (Xtr_app, Xte_app)
        pipe = make_pipe(est, scale, num, cat)
        oof = cross_val_predict(clone(pipe), Xtr, ytr, cv=skf, method="predict_proba")[:, 1]
        f1s = np.array([f1_score(ytr, (oof >= t).astype(int)) for t in grid])
        best = grid[f1s == f1s.max()]
        thr = float(best[np.argmin(np.abs(best - 0.5))])  # tuned on TRAIN out-of-fold only
        pipe.fit(Xtr, ytr)
        proba = pipe.predict_proba(Xte)[:, 1]
        pred = (proba >= thr).astype(int)
        rows.append({
            "model": name, "threshold": thr,
            "precision": precision_score(yte, pred, zero_division=0), "recall": recall_score(yte, pred),
            "f1": f1_score(yte, pred), "accuracy": accuracy_score(yte, pred),
            "train_acc": accuracy_score(ytr, pipe.predict(Xtr)),
        })
        models[name] = {"pipe": pipe, "thr": thr, "feats": feats}
    tbl = pd.DataFrame(rows).set_index("model")
    base_f1 = tbl.loc["Logistic Regression (baseline)", "f1"]
    tbl["f1_vs_baseline"] = tbl["f1"] - base_f1
    d = tbl["f1_vs_baseline"].round(3)
    tbl["beats_baseline"] = np.where(tbl.index.str.contains("baseline"), "-",
                                     np.where(d > 0, "YES", np.where(d == 0, "tie", "no")))

    # benchmark regressor (app-ready inputs) for the "what do comparable listings charge" number
    reg = make_pipe(RandomForestRegressor(random_state=SEED), False, app_num, app_cat)
    reg.fit(Xtr_app, train["price_per_guest"])
    pr = reg.predict(Xte_app)
    reg_metrics = {"R2": r2_score(test["price_per_guest"], pr),
                   "MAE": mean_absolute_error(test["price_per_guest"], pr),
                   "median_test_ppg": float(test["price_per_guest"].median())}
    return {"table": tbl, "models": models, "reg": reg, "reg_metrics": reg_metrics,
            "app_num": app_num, "app_cat": app_cat, "full_num": full_num, "full_cat": full_cat,
            "n_train": len(train), "n_test": len(test)}


def predict_listing(result, mode, room_type, neighbourhood, lat, lon, **host_inputs):
    """Score ONE host-entered listing with the app-ready models."""
    row = {"room_type": room_type, "neighbourhood": neighbourhood, "lat": round(lat, 3), "lon": round(lon, 3),
           "dist_centre_km": float(haversine_km(lat, lon))}
    row.update(host_inputs)
    X = pd.DataFrame([row]).reindex(columns=result["app_num"] + result["app_cat"])
    m = result["models"]["BU: App-ready RF (host inputs only)"]
    p = float(m["pipe"].predict_proba(X)[:, 1][0])
    return {"prob": p, "label": "Competitive" if p >= m["thr"] else "Other", "thr": m["thr"],
            "benchmark": float(result["reg"].predict(X)[0])}


def aggregate_only(df, by, min_n=MIN_N):
    g = df.groupby(by, observed=True).agg(listings=("competitive", "size"),
                                          competitive_rate=("competitive", "mean"),
                                          median_ppg_eur=("price_per_guest", "median"))
    return g[g["listings"] >= min_n].round(3)


# ----------------------------------------------------------------------------- dashboard helpers
def calendar_monthly(path, chunksize=250_000):
    """Availability rate by calendar month + basic facts, computed in chunks."""
    sums, cnts, rows, dmin, dmax, ids = {}, {}, 0, None, None, set()
    for ch in pd.read_csv(path, chunksize=chunksize, parse_dates=["date"]):
        rows += len(ch)
        dmin = ch["date"].min() if dmin is None else min(dmin, ch["date"].min())
        dmax = ch["date"].max() if dmax is None else max(dmax, ch["date"].max())
        ids.update(ch["listing_id"].unique().tolist())
        av = (ch["available"] == "t").astype(int)
        m = ch["date"].dt.month
        for k, v in av.groupby(m).sum().items():
            sums[k] = sums.get(k, 0) + int(v)
        for k, v in av.groupby(m).size().items():
            cnts[k] = cnts.get(k, 0) + int(v)
    monthly = pd.DataFrame({"month": sorted(cnts)})
    monthly["avail_rate"] = [sums[k] / cnts[k] for k in monthly["month"]]
    monthly["n_days"] = [cnts[k] for k in monthly["month"]]
    return monthly, {"rows": rows, "date_min": dmin, "date_max": dmax, "n_listings": len(ids)}


def reviews_per_year(path):
    rv = pd.read_csv(path, usecols=["date"], parse_dates=["date"])
    return rv["date"].dt.year.value_counts().sort_index(), len(rv), rv["date"].min(), rv["date"].max()
