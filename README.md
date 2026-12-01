# Bergamo · High-Value Accommodation Segment Prediction (Streamlit)

## Run
1. Put your Inside Airbnb files in the `data/` folder (or next to `app.py`):
   `listings.csv`, `neighbourhoods.csv`, `reviews.csv`, `calendar_csv.gz` (or `calendar.csv.gz`).
2. **Recommended:** also add the *detailed* `listings.csv.gz`. It has `accommodates`, bedrooms and
   amenities, which the label rule needs. (You can upload it from the sidebar instead.)
3. `pip install -r requirements.txt`
4. `streamlit run app.py`
5. Log in with `admin` / `admin1234`.

## Pages
Overview (project brief) · Data files · Models & segments · Predict a listing

## Notes
- Summary `listings.csv` has no `accommodates`, so without the detailed file the app runs in a clearly
  flagged **proxy mode** (label on nightly price, not price per guest).
- Credentials are hard-coded for the course demo. Not production-grade security.
- Host names, IDs and listing names are dropped at load; summaries hide groups under 10 listings.
