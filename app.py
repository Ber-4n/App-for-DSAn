"""
Bergamo · High-Value Accommodation Segment Prediction — Streamlit dashboard
Group 2 · ITFE3 Data Scalability and Analytics · City College of San Fernando Pampanga

Run:  streamlit run app.py
Login: admin / admin1234
"""
import hmac
import io
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

import pipeline as P

st.set_page_config(page_title="Bergamo, Italy · Segment Prediction", layout="wide")

APP_DIR = Path(__file__).resolve().parent
SEARCH_DIRS = [APP_DIR / "data", APP_DIR]

# --------------------------------------------------------------------------- credentials
# Demo credentials requested for the course project (hard-coded; not production-grade security).
VALID_USER = "admin"
VALID_PASS = "admin1234"

# --------------------------------------------------------------------------- project brief
# The two unnamed numeric fields in the brief (11 and 0) are labelled "Ref. A" / "Ref. B":
# rename them here once you know what they stand for.
BRIEF = {
    "City": "Bergamo",
    "Country": "Italy",
    "Task": "High-Value Accommodation Segment Prediction",
    "Group": "2",
    "Business question": "Classify each property as a competitive price-per-guest listing versus other local "
                         "comparable listings.",
    "Label rule": "Compute price_per_guest = valid nightly price / accommodates (accommodates >= 1). "
                  "Competitive = at/below TRAINING-set median price-per-guest within room type; Other = above.",
    "Application": "Host enters the room type, capacity, bedrooms, amenities and location; app predicts whether "
                   "the listing resembles a competitive price-per-guest segment.",
}


# =========================================================================== login
def login_page():
    st.markdown("<h1 style='text-align:center;margin-top:3rem'>Bergamo, Italy · Accommodation Analytics</h1>",
                unsafe_allow_html=True)
    st.markdown("<p style='text-align:center;color:gray'>High-Value Accommodation Segment Prediction · "
                "Group 2 · Please sign in to continue</p>", unsafe_allow_html=True)
    _, mid, _ = st.columns([1, 1.2, 1])
    with mid:
        with st.form("login_form"):
            user = st.text_input("Username")
            pw = st.text_input("Password", type="password")
            go = st.form_submit_button("Log in", type="primary")
        if go:
            ok_u = hmac.compare_digest(user.encode(), VALID_USER.encode())
            ok_p = hmac.compare_digest(pw.encode(), VALID_PASS.encode())
            if ok_u and ok_p:
                st.session_state["auth"] = True
                st.rerun()
            else:
                st.error("Incorrect username or password.")


if not st.session_state.get("auth"):
    login_page()
    st.stop()


# =========================================================================== cached data / models
@st.cache_data(show_spinner="Reading files and building the model matrix…")
def load_everything(det_bytes, det_name):
    summary = P.find_file(SEARCH_DIRS, "listings_summary")
    detailed_disk = P.find_file(SEARCH_DIRS, "listings_detailed")
    cal_path = P.find_file(SEARCH_DIRS, "calendar")
    rev_path = P.find_file(SEARCH_DIRS, "reviews")
    nb_path = P.find_file(SEARCH_DIRS, "neighbourhoods")
    missing = [k for k, v in {"listings.csv": summary or detailed_disk, "calendar": cal_path,
                              "reviews": rev_path, "neighbourhoods.csv": nb_path}.items() if v is None]
    if missing:
        return {"error": f"Missing file(s): {', '.join(missing)}. Put them in a `data/` folder next to app.py."}

    det_src = None
    if det_bytes is not None:
        det_src = io.BytesIO(det_bytes)
        det_src.name = det_name
    elif detailed_disk is not None:
        det_src = detailed_disk
    lst, mode = P.load_listings(summary_path=summary, detailed_src=det_src)
    summary_df = P.read_csv_any(summary, low_memory=False) if summary else None

    cal_feat, ref = P.calendar_features(cal_path)
    rev_feat = P.review_features(rev_path, ref)
    base = P.build_matrix(lst, mode, cal_feat, rev_feat)
    mm, grp, overall = P.split_and_label(base)
    monthly, cal_info = P.calendar_monthly(cal_path)
    rev_year, rev_n, rev_min, rev_max = P.reviews_per_year(rev_path)
    nb = pd.read_csv(nb_path)
    return dict(lst=lst, mode=mode, summary_df=summary_df, mm=mm, grp=grp, overall=overall, monthly=monthly,
                cal_info=cal_info, rev_year=rev_year, rev_n=rev_n, rev_min=rev_min, rev_max=rev_max, nb=nb,
                ref=ref, sizes={
                    "listings": Path(summary).stat().st_size if summary else 0,
                    "calendar": Path(cal_path).stat().st_size, "reviews": Path(rev_path).stat().st_size,
                    "neighbourhoods": Path(nb_path).stat().st_size})


@st.cache_resource(show_spinner="Training models (default parameters, 5-fold threshold tuning)…")
def get_models(det_bytes, det_name):
    d = load_everything(det_bytes, det_name)
    return P.train_and_evaluate(d["mm"], d["mode"])


# =========================================================================== sidebar
NAV = {  # label -> Material icon
    "Overview": ":material/home:",
    "Data files": ":material/database:",
    "Models & segments": ":material/analytics:",
    "Predict a listing": ":material/query_stats:",
}
if "page" not in st.session_state:
    st.session_state["page"] = "Overview"


def go_to(name):
    st.session_state["page"] = name


SIDEBAR_CSS = """
<style>
[data-testid="stSidebar"], [data-testid="stSidebar"] > div:first-child { background: #f9fafb; }
[data-testid="stSidebar"] { border-right: 1px solid #e6e8ee; }
[data-testid="stSidebar"] * { color: #31333f; }
[data-testid="stSidebar"] .sb-title {
    font-family: Georgia, 'Times New Roman', serif; font-weight: 700; font-size: 1.7rem;
    line-height: 1.2; margin: 0.2rem 0 0.1rem 0.2rem; color: #262730; }
[data-testid="stSidebar"] .sb-sub { font-size: 0.78rem; opacity: 0.75; margin: 0 0 0.6rem 0.2rem; }
[data-testid="stSidebar"] .sb-hr { border: none; border-top: 1px solid rgba(49,51,63,0.18); margin: 0.4rem 0 1rem 0; }
/* navigation buttons */
[data-testid="stSidebar"] .stButton > button {
    width: 100%; justify-content: flex-start; gap: 0.6rem; text-align: left;
    background: transparent; border: none; border-radius: 10px; padding: 0.55rem 0.9rem;
    box-shadow: none; font-weight: 500; color: #31333f; }
[data-testid="stSidebar"] .stButton > button p { color: inherit; font-size: 0.98rem; margin: 0; }
[data-testid="stSidebar"] .stButton > button:hover { background: rgba(49,51,63,0.08); color: #31333f; }
/* active page = soft grey pill with dark text */
[data-testid="stSidebar"] .stButton > button[kind="primary"],
[data-testid="stSidebar"] .stButton > button[data-testid="stBaseButton-primary"] {
    background: #e8ebf1; color: #262730; font-weight: 700; }
[data-testid="stSidebar"] .stButton > button[kind="primary"] *,
[data-testid="stSidebar"] .stButton > button[data-testid="stBaseButton-primary"] * { color: #262730; }
</style>
"""
st.markdown(SIDEBAR_CSS, unsafe_allow_html=True)

with st.sidebar:
    st.markdown('<div class="sb-title">Bergamo, Italy</div>'
                '<div class="sb-sub">Group 2 · ITFE3 · Segment Prediction</div>'
                '<hr class="sb-hr">', unsafe_allow_html=True)
    for name, icon in NAV.items():
        st.button(name, icon=icon, key=f"nav_{name}", on_click=go_to, args=(name,),
                  type="primary" if st.session_state["page"] == name else "secondary")
    st.markdown('<hr class="sb-hr">', unsafe_allow_html=True)
    if st.button("Log out", icon=":material/logout:", key="logout"):
        st.session_state["auth"] = False
        st.rerun()
page = st.session_state["page"]
det_bytes, det_name = None, None  # detailed listings come from the data/ folder only

D = load_everything(det_bytes, det_name)
if "error" in D:
    st.error(D["error"])
    st.stop()
MODE = D["mode"]
mm = D["mm"]

if MODE == "proxy":
    st.warning(
        "**Proxy mode.** The listings file loaded here is the Inside Airbnb *summary* file: it has no "
        "`accommodates` column, so `price_per_guest = price / accommodates` cannot be computed. Until the "
        "detailed `listings.csv.gz` is added (in the `data/` folder), the label uses the "
        "**nightly price per listing** (accommodates treated as 1). Results are therefore a stand-in, not the "
        "official label.", icon="⚠️")


# =========================================================================== pages
def page_overview():
    st.title("Project overview")
    st.caption("Bergamo, Italy · Inside Airbnb")
    c = st.columns(3)
    c[0].metric("City", f"{BRIEF['City']}, {BRIEF['Country']}")
    c[1].metric("Group", BRIEF["Group"])
    c[2].metric("Listings in model", f"{len(mm):,}")

    st.subheader("Brief")
    st.table(pd.DataFrame({"Field": list(BRIEF), "Value": list(BRIEF.values())}).set_index("Field"))


def page_data():
    st.title("Data files")
    lst, nb, S = D["lst"], D["nb"], D["sizes"]
    ci = D["cal_info"]
    c = st.columns(4)
    c[0].metric("listings", f"{len(lst):,} rows", f"{lst.shape[1]} columns")
    c[1].metric("calendar", f"{ci['rows']:,} rows", f"{ci['n_listings']:,} listings")
    c[2].metric("reviews", f"{D['rev_n']:,} rows")
    c[3].metric("neighbourhoods", f"{len(nb):,} rows")
    sizes = pd.DataFrame({"file": list(S), "size_MB": [round(v / 1e6, 2) for v in S.values()]}).set_index("file")
    st.caption("File sizes on disk: " + " · ".join(f"{k} {v} MB" for k, v in sizes["size_MB"].items()))

    t1, t2, t3, t4 = st.tabs(["Listings", "Calendar", "Reviews", "Neighbourhoods"])
    with t1:
        st.caption("Host names, profile IDs and listing names are removed at ingest (privacy by design).")
        shown = lst.drop(columns=["id"], errors="ignore")
        st.dataframe(shown.head(20))
        a, b = st.columns(2)
        with a:
            st.markdown("**Missing values**")
            miss = lst.isna().sum()
            miss = miss[miss > 0].rename("missing").to_frame()
            miss["% of rows"] = (miss["missing"] / len(lst) * 100).round(1)
            st.dataframe(miss)
        with b:
            st.markdown("**Listings by room type**")
            st.bar_chart(lst["room_type"].value_counts())
        price = P.parse_price(lst["price"]).dropna()
        price = price[price <= price.quantile(0.99)]
        counts, edges = np.histogram(price, bins=30)
        st.markdown("**Nightly price distribution** (up to the 99th percentile)")
        st.bar_chart(pd.Series(counts, index=edges[:-1].round(0).astype(int), name="listings"))
        st.markdown("**Largest neighbourhoods**")
        st.bar_chart(lst["neighbourhood"].value_counts().head(10))
        with st.expander("Column types"):
            st.dataframe(lst.dtypes.astype(str).rename("dtype").to_frame())
    with t2:
        st.write(f"**{ci['rows']:,}** listing-days from {ci['date_min']:%Y-%m-%d} to {ci['date_max']:%Y-%m-%d}. "
                 "Columns: listing_id, date, available, minimum_nights, maximum_nights. Contains no price column, "
                 "so calendar features describe availability patterns only.")
        mo = D["monthly"].set_index("month")
        st.markdown("**Availability rate by calendar month**")
        st.bar_chart(mo["avail_rate"])
        st.dataframe(mo.round(3))
    with t3:
        st.write(f"**{D['rev_n']:,}** reviews from {D['rev_min']:%Y-%m-%d} to {D['rev_max']:%Y-%m-%d}. "
                 "Only listing_id and date are used; review text and reviewer names are never loaded.")
        st.markdown("**Reviews per year**")
        st.bar_chart(D["rev_year"])
    with t4:
        st.write(f"**{len(nb)}** neighbourhoods in the reference file.")
        st.dataframe(nb)


def page_models():
    st.title("Models & segments")
    R = get_models(det_bytes, det_name)
    t1, t2 = st.tabs(["Model comparison", "Segment summary"])
    with t1:
        tbl = R["table"].copy()
        st.markdown(f"**Classification: held-out test set ({R['n_test']:,} listings), tuned threshold**")
        show = tbl[["threshold", "precision", "recall", "f1", "accuracy", "f1_vs_baseline",
                    "beats_baseline", "train_acc"]].copy()
        for c in ["precision", "recall", "f1", "accuracy", "f1_vs_baseline", "train_acc"]:
            show[c] = show[c].round(3)
        st.dataframe(show.rename(columns={"train_acc": "train accuracy"}))
        st.bar_chart(tbl["f1"].rename("F1 (test)"))
        gap = (tbl["train_acc"] - tbl["accuracy"]).max()
        if gap > 0.15:
            st.caption("Large train-vs-test gaps (e.g. the decision tree and random forests) indicate overfitting.")

        rm = R["reg_metrics"]
        st.markdown("**Price benchmark (app-ready random forest regressor)**")
        c = st.columns(3)
        c[0].metric("R² (test)", f"{rm['R2']:.2f}")
        c[1].metric("MAE (EUR)", f"{rm['MAE']:.1f}")
        c[2].metric("Test median (EUR)", f"{rm['median_test_ppg']:.1f}")
    with t2:
        st.caption(f"Aggregate only. Groups with fewer than {P.MIN_N} listings are suppressed; no individual host "
                   "or listing is shown.")
        st.markdown("**By room type**")
        st.dataframe(P.aggregate_only(mm, "room_type"))
        if MODE == "full":
            seg = mm.copy()
            seg["capacity_band"] = pd.cut(seg["accommodates"], bins=[0, 2, 4, 6, 100],
                                          labels=["1-2", "3-4", "5-6", "7+"])
            st.markdown("**By capacity band**")
            cap = P.aggregate_only(seg, "capacity_band")
            st.dataframe(cap)
            st.bar_chart(cap["competitive_rate"])
            st.caption("Price per guest falls as capacity rises, so larger listings are 'competitive' more often.")
        top = mm["neighbourhood"].value_counts().head(6).index
        st.markdown("**By the 6 largest neighbourhoods**")
        st.dataframe(P.aggregate_only(mm[mm["neighbourhood"].isin(top)], "neighbourhood"))


def page_predict():
    st.title("Predict a listing")
    st.caption("Enter what a host knows. The app-ready model uses only these inputs.")
    R = get_models(det_bytes, det_name)
    rooms = sorted(mm["room_type"].dropna().unique())
    nbs = sorted(mm["neighbourhood"].dropna().unique())
    cent = mm.groupby("neighbourhood")[["lat", "lon"]].mean()

    with st.form("predict_form"):
        c1, c2 = st.columns(2)
        room = c1.selectbox("Room type", rooms)
        nbh = c2.selectbox("Neighbourhood", nbs, index=nbs.index("Bergamo") if "Bergamo" in nbs else 0)
        extra = {}
        if MODE == "full":
            c3, c4, c5 = st.columns(3)
            acc = c3.number_input("Capacity (guests it accommodates)", 1, 20, 4)
            bed = c4.number_input("Bedrooms", 0, 10, 1)
            n_am = c5.number_input("Total number of amenities", 0, 120, 15)
            st.markdown("**Key amenities**")
            cols = st.columns(5)
            labels = {"am_wifi": "Wifi", "am_kitchen": "Kitchen", "am_aircon": "Air conditioning",
                      "am_parking": "Parking", "am_washer": "Washer", "am_dishwasher": "Dishwasher",
                      "am_pool": "Pool", "am_view": "View", "am_balcony": "Balcony/patio",
                      "am_elevator": "Elevator"}
            for i, (k, lab) in enumerate(labels.items()):
                extra[k] = int(cols[i % 5].checkbox(lab, value=k in ("am_wifi", "am_kitchen")))
            extra.update(accommodates=acc, bedrooms=bed, n_amenities=n_am)
        else:
            extra["min_nights_listing"] = st.number_input("Minimum nights", 1, 365, 2)
            st.info("Capacity, bedrooms and amenities become inputs once the detailed listings file is loaded.")
        la, lo = st.columns(2)
        lat0, lon0 = (float(cent.loc[nbh, "lat"]), float(cent.loc[nbh, "lon"]))
        lat = la.number_input("Latitude", value=lat0, format="%.4f")
        lon = lo.number_input("Longitude", value=lon0, format="%.4f")
        go = st.form_submit_button("Predict", type="primary")

    if go:
        out = P.predict_listing(R, MODE, room, nbh, lat, lon, **extra)
        c = st.columns(3)
        c[0].metric("Predicted segment", out["label"])
        c[1].metric("Probability competitive", f"{out['prob']:.0%}", help=f"Decision threshold {out['thr']:.2f}")
        unit = "per guest-night" if MODE == "full" else "per night (proxy)"
        c[2].metric("Benchmark price (EUR)", f"{out['benchmark']:.0f}", help=f"Comparable listings charge about this {unit}")
        mae = R["reg_metrics"]["MAE"]
        st.info(f"Read the benchmark as a range: about EUR {max(out['benchmark'] - mae, 0):.0f} to "
                f"{out['benchmark'] + mae:.0f} {unit} (±1 test MAE). 'Competitive' is relative to listings of the "
                "same room type and is not adjusted for capacity.")


{"Overview": page_overview, "Data files": page_data,
 "Models & segments": page_models, "Predict a listing": page_predict}[page]()