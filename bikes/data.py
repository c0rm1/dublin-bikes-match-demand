"""Dublin Bikes snapshots → hourly trips around the Aviva Stadium and Croke Park, joined to weather and match times."""
from __future__ import annotations

import glob
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data"
VENUES = {"Aviva Stadium": (53.3352, -6.2285), "Croke Park": (53.3607, -6.2512)}
RADIUS_KM = 1.2
WINDOW = range(-3, 5)          # hours relative to kick-off


def km(a, b, c, d):
    return 6371 * np.hypot(np.radians(d - b) * np.cos(np.radians(a)), np.radians(c - a))


def stations_near():
    s = json.load(gzip.open(DATA / "bikes_stations.json.gz"))
    return {v: [int(k) for k, x in s.items() if x["lat"] and km(la, lo, x["lat"], x["lon"]) <= RADIUS_KM] for v, (la, lo) in VENUES.items()}


def events():
    rows = []
    for f in glob.glob(str(DATA / "espn_*.json.gz")):
        sport = Path(f).name.split("_")[1]
        for e in json.load(gzip.open(f)):
            v = e.get("venue") or ""
            venue = next((k for k in VENUES if k.split()[0] in v), None)
            if venue:
                kind = "Leinster" if "Leinster" in e["name"] else ("Ireland rugby" if sport == "rugby" else "Ireland football")
                rows.append({"kickoff": pd.Timestamp(e["date"]).tz_convert("UTC").floor("h"), "name": e["name"], "venue": venue, "kind": kind})
    return pd.DataFrame(rows).drop_duplicates(["kickoff", "venue"]).sort_values("kickoff").reset_index(drop=True)


def hourly():
    b = pd.read_csv(DATA / "bikes_hourly.csv.gz", parse_dates=["hour"])
    near = stations_near()
    w = json.load(gzip.open(DATA / "dublin_weather.json.gz"))["hourly"]
    W = pd.DataFrame(w).assign(hour=lambda x: pd.to_datetime(x.time).dt.tz_localize("UTC")).drop(columns="time")
    ev = events()
    frames = []
    for venue, st in near.items():
        s = b[b.station.isin(st)].groupby("hour")[["taken", "returned"]].sum()
        idx = pd.date_range(b.hour.min(), b.hour.max(), freq="h")
        s = s.reindex(idx, fill_value=0); s.index.name = "hour"
        d = s.reset_index().assign(venue=venue, trips=lambda x: x.taken + x.returned)
        local = d.hour.dt.tz_convert("Europe/Dublin")
        d["hod"] = local.dt.hour; d["dow"] = local.dt.dayofweek; d["month"] = local.dt.month; d["weekend"] = (d.dow >= 5).astype(int)
        d["lag24"] = d.trips.shift(24); d["lag168"] = d.trips.shift(168)
        d["roll168"] = d.trips.shift(1).rolling(168).mean()
        for k in WINDOW:
            d[f"ko{k:+d}"] = 0
        d["match_kind"] = ""
        for r in ev[ev.venue == venue].itertuples():
            for k in WINDOW:
                m = d.hour == r.kickoff + pd.Timedelta(hours=k)
                d.loc[m, f"ko{k:+d}"] = 1; d.loc[m, "match_kind"] = r.kind
        d["is_aviva"] = int(venue == "Aviva Stadium")
        frames.append(d.merge(W, on="hour", how="left"))
    d = pd.concat(frames, ignore_index=True).dropna(subset=["lag168", "roll168"])
    return d, ev, near


FEATURES = ["hod", "dow", "month", "weekend", "lag24", "lag168", "roll168", "temperature_2m", "precipitation", "wind_speed_10m",
            "is_aviva"] + [f"ko{k:+d}" for k in WINDOW]
