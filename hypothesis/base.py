import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

import catboost as cb
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
sys.path.insert(0, str(DATA_DIR))

from common import read, relevance

CAT_COLS = [
    "game_id", "mechanic", "family", "theme",
    "art_style", "pace", "has_leaderboard", "platform",
]
FEATURE_COLS = CAT_COLS + [
    "difficulty", "typical_session_sec", "editorial_stars",
    "g_age_days", "u_age_days", "g_shown", "g_play_rate",
]

def load_static():
    games = {r["game_id"]: r for r in read("games.csv", str(DATA_DIR / "games.csv"))}
    users = {r["user_id"]: r for r in read("users.csv", str(DATA_DIR / "users.csv"))}
    return games, users

def make_row(u, g, day, games, users, g_shown, g_good, global_rate):
    gi = games[g]
    ui = users.get(u, {"signup_day": str(day), "platform": "unknown"})

    shown = g_shown[g]
    g_play_rate = (g_good[g] + 10.0 * global_rate) / (shown + 10.0) # same equation as provided in the baseline

    return {
        "game_id": g,
        "mechanic": gi["mechanic"] or "missing",
        "family": gi["family"] or "missing",
        "theme": gi["theme"] or "missing",
        "art_style": gi["art_style"] or "missing",
        "pace": gi["pace"] or "missing",
        "has_leaderboard": gi["has_leaderboard"] or "0",
        "platform": ui["platform"] or "missing",
        "difficulty": float(gi["difficulty"]) if gi["difficulty"] else float("nan"),
        "typical_session_sec": float(gi["typical_session_sec"]) if gi["typical_session_sec"] else
        float("nan"),
        "editorial_stars": float(gi["editorial_stars"]) if gi["editorial_stars"] else float("nan"),
        "g_age_days": day - int(gi["added_day"] or 0),
        "u_age_days": day - int(ui["signup_day"] or 0),
        "g_shown": shown,
        "g_play_rate": g_play_rate,
    }

def main():
    games, users = load_static()
    train_rows = read("train_impressions.csv", str(DATA_DIR / "train_impressions.csv"))
    
    by_day = defaultdict(list)
    for r in train_rows:
        by_day[int(r["day"])].append(r)

    g_shown, g_good = Counter(), Counter()
    t_shown, t_good = 0, 0
    records = []

    for day in sorted(by_day):
        global_rate = t_good / max(1, t_shown)

        if day >= 2:
            by_sess = defaultdict(list)
            for r in by_day[day]:
                by_sess[r["session_id"]].append(r)
            for srows in by_sess.values():
                srows.sort(key=lambda x: int(x["position"]))
                if len(srows) < 7:
                    continue
                for r in srows[3:]:
                    row = make_row(r["user_id"], r["game_id"], day, games, users,
                    g_shown, g_good, global_rate)
                    row["day"] = day
                    row["target"] = int(relevance(r) >= 1)
                    records.append(row)

        for r in by_day[day]:
            g = r["game_id"]
            ok = int(relevance(r) >= 1)
            g_shown[g] += 1
            g_good[g] += ok
            t_shown += 1
            total_good_inc = ok
            t_good += total_good_inc

    df = pd.DataFrame(records)
    fit_df = df[df["day"] <= 20]
    dev_df = df[df["day"] >= 21]

    model = cb.CatBoostClassifier(
        iterations = 600,
        learning_rate=0.05,
        depth=5,
        random_seed=42,
        verbose=100
    )
    model.fit(cb.Pool(fit_df[FEATURE_COLS], fit_df["target"], cat_features=CAT_COLS),
              eval_set=cb.Pool(dev_df[FEATURE_COLS], dev_df["target"], cat_features=CAT_COLS),
              early_stopping_rounds=50 #stops overfitting by early stopping since dataset size is small
              )

    best_it = max(50, model.get_best_iteration() or 100)
    final_model = cb.CatBoostClassifier(
        iterations=best_it, learning_rate=0.05, depth=5, random_seed=42, verbose=0
    )
    final_model.fit(cb.Pool(df[FEATURE_COLS], df["target"], cat_features=CAT_COLS))

    global_rate = t_good / max(1, t_shown)
    val_slates = read("val_slates.csv", str(DATA_DIR / "val_slates.csv"))
    val_feats = [
        make_row(r["user_id"], r["game_id"], int(r["ts"]) // 86400, games, users,
        g_shown, g_good, global_rate)
        for r in val_slates
    ]
    val_df = pd.DataFrame(val_feats)
    scores = final_model.predict_proba(cb.Pool(val_df[FEATURE_COLS],
    cat_features=CAT_COLS))[:, 1]

    out_path = Path(__file__).resolve().parent / "val_rankings.csv"
    with open(out_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["session_id", "game_id", "score"])
        for r, s in zip(val_slates, scores):
            w.writerow([r["session_id"], r["game_id"], round(float(s), 6)])
    print(f"best_it={best_it}, wrote {out_path}")
if __name__ == "__main__":
    main()
