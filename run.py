"""Rebuild everything: python run.py   (data/ from fetch.py)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import (BaggingRegressor, GradientBoostingRegressor, RandomForestRegressor, VotingRegressor)
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.tree import DecisionTreeRegressor

from bikes.data import FEATURES, WINDOW, hourly

ROOT = Path(__file__).parent
FIG = ROOT / "figures"; FIG.mkdir(exist_ok=True)
NAVY, PANEL, ORANGE, BLUE, GREY, INK, GREEN = "#0c1522", "#10223a", "#ff5a1f", "#5aa9ff", "#9aa8bd", "#e8edf5", "#3ecf8e"
plt.rcParams.update({"font.family": "DejaVu Sans"})


def main():
    d, ev, near = hourly()
    tr, te = d[d.hour < "2025-01-01"], d[d.hour >= "2025-01-01"]
    X, Xt, y, yt = tr[FEATURES], te[FEATURES], tr.trips, te.trips
    models = {
        "Single deep tree": DecisionTreeRegressor(min_samples_leaf=5, random_state=0),
        "Bagging (100 trees, bootstrap)": BaggingRegressor(DecisionTreeRegressor(min_samples_leaf=5), n_estimators=100, oob_score=True, n_jobs=-1, random_state=0),
        "Random subspace (half the features, no bootstrap)": BaggingRegressor(DecisionTreeRegressor(min_samples_leaf=5), n_estimators=100, bootstrap=False,
                                                                               max_features=.5, n_jobs=-1, random_state=0),
        "Random forest (300 trees)": RandomForestRegressor(300, min_samples_leaf=3, max_features=.5, oob_score=True, n_jobs=-1, random_state=0),
        "Gradient boosting": GradientBoostingRegressor(n_estimators=400, max_depth=4, learning_rate=.05, random_state=0),
        "Ridge (linear)": Ridge(1.0),
    }
    res = {"hours": len(d), "train_hours": len(tr), "test_hours": len(te), "stations": {k: len(v) for k, v in near.items()},
           "events": ev.groupby(["venue", "kind"]).size().rename("n").reset_index().to_dict("records"), "models": {}}
    preds = {}
    for n, m in models.items():
        m.fit(X, y); p = np.clip(m.predict(Xt), 0, None); preds[n] = p
        res["models"][n] = {"mae": float(mean_absolute_error(yt, p))}
        if hasattr(m, "oob_score_"):
            res["models"][n]["oob_r2"] = float(m.oob_score_)
    vote = VotingRegressor([("rf", models["Random forest (300 trees)"]), ("gb", models["Gradient boosting"]), ("ridge", models["Ridge (linear)"])],
                           weights=[2, 2, 1]).fit(X, y)
    preds["Voting (RF + GB + ridge, weighted 2:2:1)"] = p = np.clip(vote.predict(Xt), 0, None)
    res["models"]["Voting (RF + GB + ridge, weighted 2:2:1)"] = {"mae": float(mean_absolute_error(yt, p))}
    res["models"]["Seasonal naive (same hour last week)"] = {"mae": float(mean_absolute_error(yt, te.lag168))}
    best = min(res["models"], key=lambda k: res["models"][k]["mae"])
    res["best"] = {"model": best, **res["models"][best]}

    # the match effect: refit the forest WITHOUT the match flags, predict every match window, compare with what happened
    nomatch = [f for f in FEATURES if not f.startswith("ko")]
    cf = RandomForestRegressor(300, min_samples_leaf=3, max_features=.5, n_jobs=-1, random_state=0)
    quiet = d[d[[f"ko{k:+d}" for k in WINDOW]].sum(1) == 0]
    cf.fit(quiet[nomatch], quiet.trips)                                   # learnt only on hours with no match
    mw = d[d[[f"ko{k:+d}" for k in WINDOW]].sum(1) > 0].copy()
    mw["expected"] = cf.predict(mw[nomatch])
    mw["rel"] = sum(k * mw[f"ko{k:+d}"] for k in WINDOW)
    eff = mw.groupby(["venue", "rel"]).apply(lambda g: pd.Series({"actual": g.trips.mean(), "expected": g.expected.mean(), "n": len(g)}),
                                             include_groups=False).reset_index()
    eff["effect_pct"] = (eff.actual / eff.expected - 1) * 100
    res["match_effect"] = eff.round(2).to_dict("records")
    byk = mw.groupby(["venue", "match_kind"]).apply(lambda g: pd.Series({"actual": g.trips.sum(), "expected": g.expected.sum(),
                                                                          "matches": int(g["ko+0"].sum())}), include_groups=False).reset_index()
    byk["effect_pct"] = (byk.actual / byk.expected - 1) * 100
    res["match_effect_by_kind"] = byk.round(2).to_dict("records")
    (ROOT / "results.json").write_text(json.dumps(res, indent=2, default=float))
    figure(eff, res)
    print(json.dumps({k: res[k] for k in ("models", "best", "match_effect_by_kind")}, indent=1, default=float))
    print(eff.to_string())


def figure(eff, res):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), facecolor=NAVY)
    for ax, (v, g) in zip(axes, eff.groupby("venue")):
        ax.set_facecolor(NAVY)
        ax.bar(g.rel - .2, g.expected, .4, color=GREY, label="Expected without a match (forest trained on quiet hours)")
        ax.bar(g.rel + .2, g.actual, .4, color=ORANGE, label="What actually happened")
        ax.set_xticks(list(WINDOW), [f"{k:+d}h" if k else "KO" for k in WINDOW])
        ax.set_title(f"{v}: bike trips within 1.2 km, around kick-off", color=INK, loc="left", fontsize=12)
        ax.tick_params(colors=GREY); [s.set_color(GREY) for s in ax.spines.values()]
        ax.set_ylabel("trips per hour (mean over matches)", color=GREY)
    axes[0].legend(facecolor=PANEL, edgecolor=GREY, labelcolor=INK, fontsize=8.5, loc="upper left")
    fig.tight_layout(); fig.savefig(FIG / "match_effect.png", dpi=150, facecolor=NAVY); plt.close(fig)


if __name__ == "__main__":
    main()
