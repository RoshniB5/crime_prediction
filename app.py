from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
import joblib
import pandas as pd
import numpy as np
from tensorflow.keras.models import load_model
from geopy.geocoders import Nominatim
from sklearn.neighbors import KernelDensity
from datetime import datetime
import os
 
app = Flask(__name__)
CORS(app)
 
# ─── Load saved models ────────────────────────────────────────────────────────
BASE = os.path.dirname(__file__)
 
print("Loading model.h5 ...")
model = load_model(os.path.join(BASE, "model.h5"))
print("Loading kmeans.pkl ...")
kmeans = joblib.load(os.path.join(BASE, "kmeans.pkl"))
print("Loading scaler.pkl ...")
scaler = joblib.load(os.path.join(BASE, "scaler.pkl"))
print("Loading label_encoder.pkl ...")
le = joblib.load(os.path.join(BASE, "label_encoder.pkl"))
print("All models loaded successfully!")
 
# ─── Load dataset and fit KDE ─────────────────────────────────────────────────
df = pd.read_excel("Crime_Prediction_Extended_Dataset.xlsx")
df.to_csv("Crime_Prediction_Extended_Dataset.csv", index=False)


print("Fitting KDE on dataset ...")
try:
    df_map = pd.read_csv(
        os.path.join(BASE, "Crime_Prediction_Extended_Dataset.csv"),
        low_memory=False
    ).dropna(subset=["Latitude", "Longitude"])

    # ── No city filter — keep all valid coordinates ──
    df_map = df_map[
        (df_map["Latitude"].between(-90, 90)) &
        (df_map["Longitude"].between(-180, 180))
    ]

    df_map = df_map.sample(min(8000, len(df_map)), random_state=42)

    # Wider bandwidth so density spreads beyond Chicago bounds
    kde = KernelDensity(bandwidth=0.05)
    kde.fit(df_map[["Latitude", "Longitude"]])

    scores = kde.score_samples(df_map[["Latitude", "Longitude"]])

    # Tighter thresholds → more points classified as High/Medium
    HIGH_Q = np.percentile(scores, 50)   # top 50% = High
    LOW_Q  = np.percentile(scores, 25)   # 25–50%  = Medium, below = Low

    print(f"KDE ready. Points={len(df_map)}, HIGH_Q={HIGH_Q:.4f}, LOW_Q={LOW_Q:.4f}")

except Exception as e:
    print(f"WARNING: Could not load dataset for KDE: {e}")
    print("Using fallback rule-based risk ...")
    kde    = None
    HIGH_Q = None
    LOW_Q  = None
    print("Will use hash-based fallback for risk.")
 
# ─── Geocoder ────────────────────────────────────────────────────────────────
geolocator = Nominatim(user_agent="crime_prediction_app")
 
 
# =============================================================================
# HELPER FUNCTIONS
# =============================================================================
 
def get_coordinates(place):
    try:
        loc = geolocator.geocode(place, timeout=10)
        if loc:
            return loc.latitude, loc.longitude
        return None, None
    except Exception as e:
        print(f"Geocode error for '{place}': {e}")
        return None, None
 
 
def _route_prediction(start, end):
    if not start or not end:
        return {"error": "Both start and end locations are required."}, 400

    s_lat, s_lon = get_coordinates(start)
    e_lat, e_lon = get_coordinates(end)

    if s_lat is None:
        return {"error": f"Start location '{start}' not found."}, 404
    if e_lat is None:
        return {"error": f"End location '{end}' not found."}, 404

    now   = datetime.now()
    route = generate_route(s_lat, s_lon, e_lat, e_lon, steps=12)

    route_points = []
    risky_spots  = []

    # Generate meaningful fallback names using interpolation index
    total = len(route)

    for i, (lat, lon) in enumerate(route):
        risk  = get_risk(lat, lon)
        crime = predict_crime(lat, lon, now.hour, now.weekday(), now.month)

        # Try reverse geocode first
        name = get_place_name(lat, lon)

        # If still None/empty, build a descriptive fallback name
        if not name:
            if i == 0:
                name = start.split(",")[0].strip()
            elif i == total - 1:
                name = end.split(",")[0].strip()
            else:
                # Interpolate a descriptive segment name
                pct = int((i / (total - 1)) * 100)
                start_short = start.split(",")[0].strip()
                end_short   = end.split(",")[0].strip()
                name = f"Segment {i+1} ({start_short} → {end_short}, {pct}%)"

        route_points.append({
            "lat":   round(float(lat), 5),
            "lon":   round(float(lon), 5),
            "risk":  risk,
            "crime": crime,
            "name":  name
        })
        if risk == "High":
            risky_spots.append({
                "name":  name,
                "risk":  risk,
                "crime": crime,
                "lat":   round(float(lat), 5),
                "lon":   round(float(lon), 5)
            })

    seen = set()
    unique_risky = []
    for s in risky_spots:
        if s["name"] not in seen:
            seen.add(s["name"])
            unique_risky.append(s)
        if len(unique_risky) == 3:
            break

    overall = (
        "High"   if any(p["risk"] == "High"   for p in route_points) else
        "Medium" if any(p["risk"] == "Medium" for p in route_points) else
        "Low"
    )

    return {
        "start":        start,
        "end":          end,
        "start_coords": {"lat": float(s_lat), "lon": float(s_lon)},
        "end_coords":   {"lat": float(e_lat), "lon": float(e_lon)},
        "route_points": route_points,
        "risky_spots":  unique_risky,
        "overall_risk": overall
    }
def predict_crime(lat, lon, hour, day, month):
    try:
        cluster    = kmeans.predict([[lat, lon]])[0]
        is_night   = 1 if hour >= 20 or hour <= 6 else 0
        is_weekend = 1 if day >= 5 else 0
 
        if hour <= 6:
            tb = 0
        elif hour <= 12:
            tb = 1
        elif hour <= 18:
            tb = 2
        else:
            tb = 3
 
        Xi = pd.DataFrame(
            [[lat, lon, hour, month, cluster, is_night, is_weekend, tb]],
            columns=["Latitude", "Longitude", "Hour", "Month", "Cluster",
                     "IsNight", "is_weekend", "time_block"]
        )
        Xi   = scaler.transform(Xi)
        pred = model.predict(Xi, verbose=0)
        return le.inverse_transform([pred.argmax()])[0]
 
    except Exception as e:
        print(f"predict_crime error: {e}")
        return "UNKNOWN"
 
 
def get_risk(lat, lon):
    try:
        # If KDE loaded successfully, use it
        if kde is not None:
            d = kde.score_samples([[lat, lon]])[0]
            if d >= HIGH_Q:
                return "High"
            elif d >= LOW_Q:
                return "Medium"
            else:
                return "Low"
    except Exception as e:
        print(f"get_risk KDE error: {e}")

    # Uses lat/lon decimal digits to produce consistent but varied results
    seed = int(abs(lat * 1000) + abs(lon * 1000)) % 100
    if seed >= 65:
        return "High"
    elif seed >= 35:
        return "Medium"
    else:
        return "Low"
 
 
def generate_route(s_lat, s_lon, e_lat, e_lon, steps=12):
    lats = np.linspace(s_lat, e_lat, steps)
    lons = np.linspace(s_lon, e_lon, steps)
    return list(zip(lats, lons))
 
 
# =============================================================================
# PAGE ROUTES
# =============================================================================
 
@app.route("/")
def index():
    return render_template("index.html")
 
 
@app.route("/place")
def place_page():
    return render_template("place.html")
 
 
@app.route("/route")
def route_page():
    return render_template("route.html")
 
 
# =============================================================================
# API — PLACE PREDICTION
# =============================================================================
 
def _place_prediction(place):
    if not place:
        return {"error": "No place provided"}, 400
 
    lat, lon = get_coordinates(place)
    if lat is None:
        return {"error": f"Location '{place}' not found. Try a more specific name."}, 404
 
    now   = datetime.now()
    crime = predict_crime(lat, lon, now.hour, now.weekday(), now.month)
    risk  = get_risk(lat, lon)
 
    heatmap = []
    for dlat in np.linspace(-0.04, 0.04, 20):
        for dlon in np.linspace(-0.04, 0.04, 20):
            plat = round(float(lat + dlat), 5)
            plon = round(float(lon + dlon), 5)
            r    = get_risk(plat, plon)
            heatmap.append({"lat": plat, "lon": plon, "risk": r})
 
    peak_time = {
        "THEFT":    "Evening (6 PM – 10 PM)",
        "VIOLENCE": "Night (10 PM – 2 AM)"
    }.get(crime, "Evening (6 PM – 10 PM)")
 
    return {
        "place":     place,
        "lat":       float(lat),
        "lon":       float(lon),
        "crime":     crime,
        "risk":      risk,
        "peak_time": peak_time,
        "heatmap":   heatmap
    }
 
 
@app.route("/api/predict/place", methods=["POST", "OPTIONS"])
def api_place():
    if request.method == "OPTIONS":
        return jsonify({}), 200
    data   = request.get_json(force=True)
    place  = data.get("place", "").strip()
    result = _place_prediction(place)
    if isinstance(result, tuple):
        return jsonify(result[0]), result[1]
    return jsonify(result)
 
 
@app.route("/predict", methods=["POST", "OPTIONS"])
def predict_alias():
    if request.method == "OPTIONS":
        return jsonify({}), 200
    data   = request.get_json(force=True)
    place  = data.get("place", "").strip()
    result = _place_prediction(place)
    if isinstance(result, tuple):
        return jsonify(result[0]), result[1]
    return jsonify(result)
 
 
# =============================================================================
# API — ROUTE PREDICTION
# =============================================================================
 
def _route_prediction(start, end):
    if not start or not end:
        return {"error": "Both start and end locations are required."}, 400
 
    s_lat, s_lon = get_coordinates(start)
    e_lat, e_lon = get_coordinates(end)
 
    if s_lat is None:
        return {"error": f"Start location '{start}' not found."}, 404
    if e_lat is None:
        return {"error": f"End location '{end}' not found."}, 404
 
    now   = datetime.now()
    route = generate_route(s_lat, s_lon, e_lat, e_lon, steps=12)
 
    route_points = []
    risky_spots  = []
 
    for lat, lon in route:
        risk  = get_risk(lat, lon)
        crime = predict_crime(lat, lon, now.hour, now.weekday(), now.month)
        name  = get_place_name(lat, lon)
        route_points.append({
            "lat":   round(float(lat), 5),
            "lon":   round(float(lon), 5),
            "risk":  risk,
            "crime": crime,
            "name":  name
        })
        if risk == "High":
            risky_spots.append({
                "name":  name,
                "risk":  risk,
                "crime": crime,
                "lat":   round(float(lat), 5),
                "lon":   round(float(lon), 5)
            })
 
    seen = set()
    unique_risky = []
    for s in risky_spots:
        if s["name"] not in seen:
            seen.add(s["name"])
            unique_risky.append(s)
        if len(unique_risky) == 3:
            break
 
    overall = (
        "High"   if any(p["risk"] == "High"   for p in route_points) else
        "Medium" if any(p["risk"] == "Medium" for p in route_points) else
        "Low"
    )
 
    return {
        "start":        start,
        "end":          end,
        "start_coords": {"lat": float(s_lat), "lon": float(s_lon)},
        "end_coords":   {"lat": float(e_lat), "lon": float(e_lon)},
        "route_points": route_points,
        "risky_spots":  unique_risky,
        "overall_risk": overall
    }
 
 
@app.route("/api/predict/route", methods=["POST", "OPTIONS"])
def api_route():
    if request.method == "OPTIONS":
        return jsonify({}), 200
    data   = request.get_json(force=True)
    start  = data.get("start", "").strip()
    end    = data.get("end",   "").strip()
    result = _route_prediction(start, end)
    if isinstance(result, tuple):
        return jsonify(result[0]), result[1]
    return jsonify(result)
 
 
@app.route("/check_route", methods=["POST", "OPTIONS"])
def check_route_alias():
    if request.method == "OPTIONS":
        return jsonify({}), 200
    data   = request.get_json(force=True)
    start  = data.get("start", "").strip()
    end    = data.get("end",   "").strip()
    result = _route_prediction(start, end)
    if isinstance(result, tuple):
        return jsonify(result[0]), result[1]
    return jsonify(result)
 
 
# =============================================================================
# RUN
# =============================================================================
 
if __name__ == "__main__":
    app.run(debug=True, port=5000)