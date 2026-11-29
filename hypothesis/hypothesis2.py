import csv
import math
import sys
from collections import Counter, defaultdict, deque
from pathlib import Path

import catboost as cb
import numpy as np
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
    "g_shown", "g_recent_shown", "g_play_rate", "g_recent_rate", "g_dev_season", "g_dev_recent", "g_mean_gain", "g_gain_dev_season",
    "u_shown", "u_recent_shown", "u_play_rate", "u_recent_rate", "u_dev_season", "u_dev_recent",
    "attr_season_mean", "attr_recent_mean", "attr_shift"
]

def load_static():
    games = {r["game_id"]: r for r in read("games.csv", str(DATA_DIR / "games.csv"))}
    users = {r["user_id"]: r for r in read("users.csv", str(DATA_DIR / "users.csv"))}
    return games, users

def z_norm(arr):
    return (arr - np.mean(arr)) / (np.std(arr) + 1e-8)

class DualWindowState:
    def __init__(self, games, users):
        self.games = games
        self.users = users
        self.t_shown = 0
        self.t_good = 0
        self.t_gain = 0.0
        self.t_gain_sq = 0.0

        self.g_shown, self.g_good = Counter(), Counter()
        self.g_gain = defaultdict(float)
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
            rel = relevance(r)
            ok = int(rel >= 1)
            gain = 2 ** rel - 1

            global_rate = self.t_good / max(1, self.t_shown)
            g_rate = (self.g_good[g] + 10.0*global_rate)/(self.g_shown[g] + 10.0)
            res = ok - g_rate #residual tasks above game baselin

            self.t_shown += 1
            self.t_good += ok
            self.t_gain += gain
            self.t_gain_sq += gain * gain
            self.g_shown[g] += 1
            self.g_good[g] += ok
            self.g_gain[g] += gain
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

        n_tot = max(1, self.t_shown)
        global_rate = self.t_good / n_tot
        global_std = math.sqrt(max(1e-4, global_rate * (1.0 - global_rate)))

        global_gain = self.t_gain / n_tot
        global_gain_std = math.sqrt(max(1e-4, (self.t_gain_sq / n_tot) - global_gain * global_gain))

        gs = self.g_shown[g]
        g_play_rate = (self.g_good[g] + 10.0 * global_rate) / (gs + 10.0)
        g_dev_season = (g_play_rate - global_rate) / global_std

        g_mean_gain = (self.g_gain[g] + 15.0 * global_gain) / (gs + 15.0)
        g_gain_dev_season = (g_mean_gain - global_gain) / global_gain_std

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
            "g_mean_gain": g_mean_gain,
            "g_gain_dev_season": g_gain_dev_season,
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
def fit_with_es(model_cls, params, fit_df, dev_df, full_df, target_col):
    es = model_cls(**params)
    es.fit(
        cb.Pool(fit_df[FEATURE_COLS], fit_df[target_col], cat_features=CAT_COLS),
        eval_set=cb.Pool(dev_df[FEATURE_COLS], dev_df[target_col],
        cat_features=CAT_COLS),
        early_stopping_rounds=60,
    )
    best_it = max(50, es.get_best_iteration() or 100)
    final = model_cls(**{**params, "iterations": best_it, "verbose": 0})
    final.fit(cb.Pool(full_df[FEATURE_COLS], full_df[target_col],
    cat_features=CAT_COLS))
    return final, best_it

def write_rankings(out_path, slates, scores):  # H2
    with open(out_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["session_id", "game_id", "score"])
        for r, s in zip(slates, scores):
            w.writerow([r["session_id"], r["game_id"], round(float(s), 6)])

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
                    rel = relevance(r)
                    row = state.make_row(r["user_id"], r["game_id"], day)
                    row["day"] = day
                    # trying out other types of gain as well (binary, log smoothed)
                    row["rel1"] = int(rel >= 1)
                    row["log_gain"] = float(np.log1p(2**rel - 1))
                    records.append(row)
        state.update(by_day[day])
    df = pd.DataFrame(records)
    fit_df = df[df["day"] <= 20]
    dev_df = df[df["day"] >= 21]

    base_params = {"iterations": 1000, "learning_rate": 0.04, "depth": 5, "l2_leaf_reg": 10.0, "random_seed": 42, "verbose": 0}

    m_p1, it_p1 = fit_with_es(cb.CatBoostClassifier, {**base_params, "loss_function":
        "Logloss"}, fit_df, dev_df, df, "rel1")
    m_log, it_log = fit_with_es(cb.CatBoostRegressor, {**base_params, "loss_function":
    "RMSE"}, fit_df, dev_df, df, "log_gain")
    m_q90, it_q90 = fit_with_es(cb.CatBoostRegressor, {**base_params, "loss_function":
    "Quantile:alpha=0.90"}, fit_df, dev_df, df, "log_gain")
    print(f"best_iters -> p1:{it_p1}, log:{it_log}, q90:{it_q90}")

    state.evict_before(24 - RECENT_DAYS)
    val_slates = read("val_slates.csv", str(DATA_DIR / "val_slates.csv"))
    val_feats = [
        state.make_row(r["user_id"], r["game_id"], int(r["ts"]) // 86400)
        for r in val_slates
    ]
    val_df = pd.DataFrame(val_feats)
    val_pool = cb.Pool(val_df[FEATURE_COLS], cat_features=CAT_COLS)

    pred_p1 = m_p1.predict_proba(val_pool)[:, 1]
    pred_log = np.expm1(m_log.predict(val_pool))
    pred_q90 = np.expm1(m_q90.predict(val_pool))
    scores = 0.60 * z_norm(pred_p1) + 0.25 * z_norm(pred_log) + 0.15 * z_norm(pred_q90)

    out_dir = Path(__file__).resolve().parent
    write_rankings(out_dir / "val_p1.csv", val_slates, pred_p1)
    write_rankings(out_dir / "val_log.csv", val_slates, pred_log)
    write_rankings(out_dir / "val_q90.csv", val_slates, pred_q90)
    write_rankings(out_dir / "val_rankings.csv", val_slates, scores)
    print("wrote val_p1.csv, val_log.csv, val_q90.csv, and val_rankings.csv")
if __name__ == "__main__":
    main()
