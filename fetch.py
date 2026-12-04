"""Day 14 data: Dublin Bikes history (Smart Dublin CKAN) → hourly trips per station; Open-Meteo hourly weather;
matches at the Aviva and Croke Park from ESPN's public scoreboards. (The full script with column handling is fetch_rest3.py
in the advent folder; this is the same logic.)"""
import gzip, io, json
from pathlib import Path
import pandas as pd, requests
OUT = Path(__file__).parent / "data"; OUT.mkdir(exist_ok=True)
meta = requests.get("https://data.smartdublin.ie/api/3/action/package_search", params={"q": "dublinbikes historical", "rows": 20}, timeout=60).json()
frames, stations = [], {}
for p in meta["result"]["results"]:
    for rs in p.get("resources", []):
        if (rs.get("format") or "").lower() != "csv" or not any(str(y) in (rs.get("name") or "") for y in (2023, 2024, 2025)):
            continue
        df = pd.read_csv(io.BytesIO(requests.get(rs["url"], timeout=300).content), low_memory=False)
        cols = {c.lower().strip(): c for c in df.columns}
        t = next(cols[c] for c in ("last_reported", "time", "last update") if c in cols)
        s = next(cols[c] for c in ("station_id", "station id", "number") if c in cols)
        b = next(cols[c] for c in ("num_bikes_available", "available_bikes", "available bikes") if c in cols)
        for _, r in df.drop_duplicates(s).iterrows():
            stations[str(r[s])] = {"name": r.get(cols.get("name"), ""), "lat": r.get(cols.get("lat")), "lon": r.get(cols.get("lon"))}
        df = df[[t, s, b]].rename(columns={t: "t", s: "station", b: "bikes"})
        df["t"] = pd.to_datetime(df.t, errors="coerce", utc=True); df = df.dropna().drop_duplicates(["station", "t"]).sort_values(["station", "t"])
        df["taken"] = (-df.groupby("station").bikes.diff()).clip(lower=0); df["returned"] = df.groupby("station").bikes.diff().clip(lower=0)
        df["hour"] = df.t.dt.floor("h"); frames.append(df.groupby(["hour", "station"])[["taken", "returned"]].sum().reset_index())
pd.concat(frames).to_csv(OUT / "bikes_hourly.csv.gz", index=False, compression="gzip")
json.dump(stations, gzip.open(OUT / "bikes_stations.json.gz", "wt"), default=str)
w = requests.get("https://archive-api.open-meteo.com/v1/archive", params={"latitude": 53.35, "longitude": -6.26, "start_date": "2023-01-01",
                 "end_date": "2025-12-31", "hourly": "temperature_2m,precipitation,wind_speed_10m", "timezone": "UTC"}, timeout=120).json()
json.dump(w, gzip.open(OUT / "dublin_weather.json.gz", "wt"))
for sport, lg in (("rugby", "180659"), ("rugby", "270557"), ("rugby", "271937"), ("soccer", "uefa.nations"), ("soccer", "fifa.worldq.uefa"),
                  ("soccer", "fifa.friendly"), ("soccer", "uefa.euroq")):
    for yr in (2023, 2024, 2025):
        j = requests.get(f"https://site.api.espn.com/apis/site/v2/sports/{sport}/{lg}/scoreboard", params={"dates": yr, "limit": 1000}, timeout=60).json()
        ev = [{"date": e["date"], "name": e["name"], "venue": (e["competitions"][0].get("venue") or {}).get("fullName")} for e in j.get("events", [])]
        json.dump(ev, gzip.open(OUT / f"espn_{sport}_{lg}_{yr}.json.gz", "wt"))
