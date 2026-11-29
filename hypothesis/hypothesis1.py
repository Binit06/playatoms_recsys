import csv
import math
import sys
from collections import Counter, defaultdict, deque
from pathlib import Path

import catboost as cb
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
sys.path.insert(0, str(DATA_DIR))

from common import read, relevance

ATTRS = ("mechanic", "family", "theme", "art_style", "pace", "difficulty")
RECENT_DAYS = 7

CAT_COLS = [
    "game_id", "mechanic", "family", "theme",
    "art_style", "pace", "has_leaderboard", "platform",
]
FEATURE_COLS = CAT_COLS + [
    "difficulty", "typical_session_sec", "editorial_stars",
    "g_age_days", "u_age_days",
    "g_shown", "g_recent_shown", "g_play_rate", "g_recent_rate", "g_dev_season", "g_dev_recent",
    "u_shown", "u_recent_shown", "u_play_rate", "u_recent_rate", "u_dev_season", "u_dev_recent",
    "attr_season_mean", "attr_recent_mean", "attr_shift"
]

def load_static():
    games = {r["game_id"]: r for r in read("games.csv", str(DATA_DIR / "games.csv"))}
    users = {r["user_id"]: r for r in read("users.csv", str(DATA_DIR / "users.csv"))}
    return games, users

class DualWindowState:
    def __init__(self, games, users):
        self.games = games
        self.users = users
        self.t_shown = 0
        self.t_good = 0

        self.g_shown, self.g_good = Counter(), Counter()
        self.u_shown, self.u_good = Counter(), Counter()
        self.u_attr_res, self.u_attr_cnt = defaultdict(float), Counter()

        self.recent_q = deque()
        self.g_rec_shown, self.g_rec_good = Counter(), Counter()
        self.u_rec_shown, self.u_rec_good = Counter(), Counter()
        self.u_rec_attr_res, self.u_rec_attr_cnt = defaultdict(float), Counter()

    def evict_before(self, cutoff_day):
        while self.recent_q and self.recent_q[0][0] < cutoff_day:
            _, u, g, ok, res = self.recent_q.popleft()
            self.g_rec_shown[g] -= 1
            self.g_rec_good[g] -= ok
            self.u_rec_shown[u] -= 1
            self.u_rec_good[u] -= ok
            gi = self.games.get(g)
            if gi:
                for a in ATTRS:
                    val = gi[a]
                    if val:
                        self.u_rec_attr_res[(u, a, val)] -= res
                        self.u_rec_attr_cnt[(u, a, val)] -= 1
    def update(self, rows):
        for r in rows:
            day = int(r["day"])
            u, g = r["user_id"], r["game_id"]
            ok = int(relevance(r) >= 1)

            global_rate = self.t_good / max(1, self.t_shown)
            g_rate = (self.g_good[g] + 10.0*global_rate)/(self.g_shown[g] + 10.0)
            res = ok - g_rate #residual tasks above game baselin

            self.t_shown += 1
            self.t_good += ok
            self.g_shown[g] += 1
            self.g_good[g] += ok
            self.u_shown[u] += 1
            self.u_good[u] += ok

            self.g_rec_shown[g] += 1
            self.g_rec_good[g] += ok
            self.u_rec_shown[u] += 1
            self.u_rec_good[u] += ok
            self.recent_q.append((day, u, g, ok, res))
            
            gi = self.games.get(g)
            if gi:
                for a in ATTRS:
                    val = gi[a]
                    if val:
                        self.u_attr_res[(u, a, val)] += res
                        self.u_attr_cnt[(u, a, val)] += 1
                        self.u_rec_attr_res[(u, a, val)] += res
                        self.u_rec_attr_cnt[(u, a, val)] += 1

    def make_row(self, u, g, day):
        gi = self.games[g]
        ui = self.users.get(u, {"signup_day": str(day), "platform": "unknown"})

        global_rate = self.t_good / max(1, self.t_shown)
        global_std = math.sqrt(max(1e-4, global_rate * (1.0 - global_rate)))

        gs = self.g_shown[g]
        g_play_rate = (self.g_good[g] + 10.0 * global_rate) / (gs + 10.0)
        g_dev_season = (g_play_rate - global_rate) / global_std

        grs = max(0, self.g_rec_shown[g])
        g_recent_rate = (max(0, self.g_rec_good[g]) + 8.0 * g_play_rate) / (grs + 8.0)
        g_std = max(0.05, math.sqrt(g_play_rate * (1.0 - g_play_rate)))
        g_dev_recent = (g_recent_rate - g_play_rate)/g_std


        us = self.u_shown[u]
        u_play_rate = (self.u_good[u] + 10.0 * global_rate) / (us + 10.0)
        u_dev_season = (u_play_rate - global_rate) / global_std

        urs = max(0, self.u_rec_shown[u])
        u_recent_rate = (max(0, self.u_rec_good[u]) + 8.0 * u_play_rate) / (urs + 8.0)
        u_std = max(0.05, math.sqrt(u_play_rate * (1.0 - u_play_rate)))
        u_dev_recent = (u_recent_rate - u_play_rate)/u_std

        s_vals, r_vals = [], []
        for a in ATTRS:
            val = gi[a]
            k = (u, a, val)
            s_vals.append(self.u_attr_res[k] / (self.u_attr_cnt[k] + 5.0))
            r_vals.append(self.u_rec_attr_res[k] / (max(0, self.u_rec_attr_cnt[k]) + 4.0))
        attr_season_mean = sum(s_vals) / len(s_vals)
        attr_recent_mean = sum(r_vals) / len(r_vals)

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
            "typical_session_sec": float(gi["typical_session_sec"]) if
            gi["typical_session_sec"] else float("nan"),
            "editorial_stars": float(gi["editorial_stars"]) if gi["editorial_stars"]
            else float("nan"),
            "g_age_days": day - int(gi["added_day"] or 0),
            "u_age_days": day - int(ui["signup_day"] or 0),
            "g_shown": gs,
            "g_recent_shown": grs,
            "g_play_rate": g_play_rate,
            "g_recent_rate": g_recent_rate,
            "g_dev_season": g_dev_season,
            "g_dev_recent": g_dev_recent,
            "u_shown": us,
            "u_recent_shown": urs,
            "u_play_rate": u_play_rate,
            "u_recent_rate": u_recent_rate,
            "u_dev_season": u_dev_season,
            "u_dev_recent": u_dev_recent,
            "attr_season_mean": attr_season_mean,
            "attr_recent_mean": attr_recent_mean,
            "attr_shift": attr_recent_mean - attr_season_mean,
        }

def main():
    games, users = load_static()
    train_rows = read("train_impressions.csv", str(DATA_DIR / "train_impressions.csv"))
    
    by_day = defaultdict(list)
    for r in train_rows:
        by_day[int(r["day"])].append(r)
    
    state = DualWindowState(games, users)
    records = []

    for day in sorted(by_day):
        state.evict_before(day - RECENT_DAYS)
        if day >= 2:
            by_sess = defaultdict(list)
            for r in by_day[day]:
                by_sess[r["session_id"]].append(r)
            for srows in by_sess.values():
                srows.sort(key=lambda x: int(x["position"]))
                if len(srows) < 7:
                    continue
                for r in srows[3:]:
                    row = state.make_row(r["user_id"], r["game_id"], day)
                    row["day"] = day
                    row["target"] = int(relevance(r) >= 1)
                    records.append(row)
        state.update(by_day[day])
    df = pd.DataFrame(records)
    fit_df = df[df["day"] <= 20]
    dev_df = df[df["day"] >= 21]

    model = cb.CatBoostClassifier(
        iterations = 800,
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

    state.evict_before(24 - RECENT_DAYS)
    val_slates = read("val_slates.csv", str(DATA_DIR / "val_slates.csv"))
    val_feats = [
        state.make_row(r["user_id"], r["game_id"], int(r["ts"]) // 86400)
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
