"""Final self-contained submission runner for Atoms (Hypothesis 4 CatBoost ensemble)."""
import argparse
import csv
import math
import os
import sys
from collections import Counter, defaultdict, deque
from pathlib import Path

import catboost as cb
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def resolve_data_dir(here: Path = HERE, cli_data_dir: str | None = None) -> Path:
    """Resolve `data/` from --data-dir, ATOMS_DATA_DIR, `./data`, or `../data`."""
    if cli_data_dir:
        return Path(cli_data_dir).expanduser().resolve()
    if os.environ.get("ATOMS_DATA_DIR"):
        return Path(os.environ["ATOMS_DATA_DIR"]).expanduser().resolve()
    if (here / "data").is_dir():
        return here / "data"
    return here.parent / "data"


# Pre-parse --data-dir before importing common from DATA_DIR.
_pre = argparse.ArgumentParser(add_help=False)
_pre.add_argument("--data-dir", default=None)
_pre_args, _ = _pre.parse_known_args()
DATA_DIR = resolve_data_dir(HERE, _pre_args.data_dir)
sys.path.insert(0, str(DATA_DIR))

from common import num, read, relevance

ATTRS = ("mechanic", "family", "theme", "art_style", "pace", "difficulty")
RECENT_DAYS = 7
GAIN = (0.0, 1.0, 3.0, 7.0)

CAT_COLS = [
    "game_id", "mechanic", "family", "theme",
    "art_style", "pace", "has_leaderboard", "platform",
    "pref_last_family", "pref_last_outcome",
]
FEATURE_COLS = CAT_COLS + [
    "difficulty", "typical_session_sec", "editorial_stars", "g_age_days", "u_age_days",
    # Game (dual-window + clickbait/post-tap + attribute priors)
    "g_shown", "g_recent_shown", "g_play_rate", "g_recent_rate", "g_dev_season", "g_dev_recent",
    "g_mean_gain", "g_gain_dev_season",
    "g_tap_rate", "g_post_gain", "g_qq_rate", "g_watch", "g_watch_dev", "g_fam_dev", "g_mech_dev",
    # User + Skill
    "u_shown", "u_recent_shown", "u_play_rate", "u_recent_rate", "u_dev_season", "u_dev_recent",
    "u_tap_rate", "u_qq_rate", "u_score_dev", "len_diff",
    # Granular per-attribute taste (all 6 + summary)
    *(f"u_attr_{a}" for a in ATTRS), "attr_season_mean", "attr_recent_mean", "attr_shift",
    # Skill x Difficulty
    "u_gain_at_diff", "u_qq_at_diff", "skill_diff_gap",
    # Exact (user, game)
    "ug_shown", "ug_taps", "ug_notap", "ug_max_rel", "ug_last_rel", "ug_mean_gain", "ug_days_since",
    # Friends (social)
    "u_friends", "f_seen", "f_loved", "f_seen_frac", "f_loved_frac", "f_mean_gain", "f_fam_aff",
    # Prefix + Session deviation
    "pref_taps", "pref_mean_gain", "pref_mean_watch", "pref_max_rel", "pref_tap_dev",
    "pos_attr_sim", "neg_attr_sim", "pos_fam_match", "pos_mech_match", "neg_fam_match",
    "last_sim", "slate_size",
    # Slate-relative centering
    "g_mean_gain_rel_slate", "attr_season_mean_rel_slate", "pos_attr_sim_rel_slate", "f_loved_frac_rel_slate",
]


def deduplicate(rows):
    seen, clean = set(), []
    for r in rows:
        k = tuple(r.values())
        if k not in seen:
            seen.add(k)
            clean.append(r)
    return clean


def load_static():
    games = {r["game_id"]: r for r in read("games.csv", str(DATA_DIR / "games.csv"))}
    users = {r["user_id"]: r for r in read("users.csv", str(DATA_DIR / "users.csv"))}
    friends = defaultdict(set)
    for r in read("friends.csv", str(DATA_DIR / "friends.csv")):
        u, f = r["user_id"], r["friend_id"]
        friends[u].add(f)
        friends[f].add(u)
    return games, users, friends


def z_norm(arr):
    return (arr - np.mean(arr)) / (np.std(arr) + 1e-8)


class DualWindowState:
    def __init__(self, games, users, friends):
        self.games, self.users, self.friends = games, users, friends
        self.t_shown = self.t_good = 0
        self.t_gain = self.t_gain_sq = 0.0
        self.t_watch = self.t_watch_sq = 0.0
        self.t_watch_cnt = 0

        self.g_shown, self.g_good, self.g_taps, self.g_qq = Counter(), Counter(), Counter(), Counter()
        self.g_gain, self.g_post_gain = defaultdict(float), defaultdict(float)
        self.g_watch_sum, self.g_watch_cnt = defaultdict(float), Counter()
        self.attr_global_shown, self.attr_global_gain = Counter(), defaultdict(float)

        self.u_shown, self.u_good, self.u_taps, self.u_qq = Counter(), Counter(), Counter(), Counter()
        self.u_score_sum, self.u_score_cnt = defaultdict(float), Counter()
        self.u_len_sum, self.u_len_cnt = defaultdict(float), Counter()
        self.u_attr_res, self.u_attr_cnt = defaultdict(float), Counter()

        self.u_diff_shown, self.u_diff_taps, self.u_diff_qq = Counter(), Counter(), Counter()
        self.u_diff_gain = defaultdict(float)

        self.ug_shown, self.ug_taps = Counter(), Counter()
        self.ug_gain_sum = defaultdict(float)
        self.ug_max_rel, self.ug_last_rel, self.ug_last_day = {}, {}, {}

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
            gain = GAIN[rel]
            tap = 1 if num(r["play_now"]) >= 1 else 0
            psec = num(r["play_seconds"]) if r["play_seconds"] != "" else None
            qq = 1 if (tap and psec is not None and psec < 20.0) else 0

            global_gain = self.t_gain / max(1, self.t_shown)
            g_mean = (self.g_gain[g] + 15.0 * global_gain) / (self.g_shown[g] + 15.0)
            res = gain - g_mean

            self.t_shown += 1
            self.t_good += ok
            self.t_gain += gain
            self.t_gain_sq += gain * gain

            self.g_shown[g] += 1
            self.g_good[g] += ok
            self.g_taps[g] += tap
            self.g_qq[g] += qq
            self.g_gain[g] += gain
            if tap:
                self.g_post_gain[g] += gain
            if r["watch_ms"] != "":
                wms = float(r["watch_ms"])
                self.g_watch_sum[g] += wms
                self.g_watch_cnt[g] += 1
                self.t_watch += wms
                self.t_watch_sq += wms * wms
                self.t_watch_cnt += 1

            self.u_shown[u] += 1
            self.u_good[u] += ok
            self.u_taps[u] += tap
            self.u_qq[u] += qq
            if r["score_percentile"] != "":
                self.u_score_sum[u] += float(r["score_percentile"])
                self.u_score_cnt[u] += 1

            ug = (u, g)
            self.ug_shown[ug] += 1
            self.ug_taps[ug] += tap
            self.ug_gain_sum[ug] += gain
            self.ug_max_rel[ug] = max(self.ug_max_rel.get(ug, -1), rel)
            self.ug_last_rel[ug] = rel
            self.ug_last_day[ug] = day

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
                        self.attr_global_shown[(a, val)] += 1
                        self.attr_global_gain[(a, val)] += gain
                        self.u_attr_res[(u, a, val)] += res
                        self.u_attr_cnt[(u, a, val)] += 1
                        self.u_rec_attr_res[(u, a, val)] += res
                        self.u_rec_attr_cnt[(u, a, val)] += 1
                if gi["difficulty"]:
                    d = int(gi["difficulty"])
                    self.u_diff_shown[(u, d)] += 1
                    self.u_diff_taps[(u, d)] += tap
                    self.u_diff_qq[(u, d)] += qq
                    self.u_diff_gain[(u, d)] += gain
                if tap and rel >= 1 and gi["typical_session_sec"]:
                    self.u_len_sum[u] += float(gi["typical_session_sec"])
                    self.u_len_cnt[u] += 1

    def featurize_slate(self, u, slate_games, day, prefix_rows):
        ui = self.users.get(u, {"signup_day": str(day), "platform": "unknown"})
        n_tot = max(1, self.t_shown)
        global_rate = self.t_good / n_tot
        global_std = math.sqrt(max(1e-4, global_rate * (1.0 - global_rate)))
        global_gain = self.t_gain / n_tot
        global_gain_std = math.sqrt(max(1e-4, (self.t_gain_sq / n_tot) - global_gain * global_gain))
        nw = max(1, self.t_watch_cnt)
        gw_mean = self.t_watch / nw
        gw_std = math.sqrt(max(1.0, (self.t_watch_sq / nw) - gw_mean * gw_mean))

        us = self.u_shown[u]
        ut = self.u_taps[u]
        u_play_rate = (self.u_good[u] + 10.0 * global_rate) / (us + 10.0)
        u_dev_season = (u_play_rate - global_rate) / global_std
        urs = max(0, self.u_rec_shown[u])
        u_recent_rate = (max(0, self.u_rec_good[u]) + 8.0 * u_play_rate) / (urs + 8.0)
        u_dev_recent = (u_recent_rate - u_play_rate) / max(0.05, math.sqrt(u_play_rate * (1.0 - u_play_rate)))
        u_tap_rate = (ut + 2.0) / (us + 10.0)
        u_qq_rate = (self.u_qq[u] + 0.5) / (ut + 5.0)
        u_score = self.u_score_sum[u] / self.u_score_cnt[u] if self.u_score_cnt[u] else float("nan")
        u_score_dev = (u_score - 50.0) / 28.8 if not math.isnan(u_score) else 0.0
        u_pref_len = self.u_len_sum[u] / self.u_len_cnt[u] if self.u_len_cnt[u] else float("nan")
        u_friends = self.friends.get(u, ())
        nf = len(u_friends)

        pref_taps, pref_gain_sum, pref_max_rel = 0, 0.0, 0
        pref_watch_vals = []
        pref_last_family, pref_last_outcome = "none", "none"
        for idx, p in enumerate(prefix_rows):
            prel = relevance(p)
            ptap = 1 if num(p["play_now"]) >= 1 else 0
            pref_taps += ptap
            pref_gain_sum += GAIN[prel]
            pref_max_rel = max(pref_max_rel, prel)
            if p["watch_ms"] != "":
                pref_watch_vals.append(float(p["watch_ms"]))
            if idx == len(prefix_rows) - 1:
                pgi = self.games.get(p["game_id"])
                pref_last_family = (pgi["family"] or "missing") if pgi else "missing"
                pref_last_outcome = "liked" if prel >= 1 else "skipped"
        n_pref = max(1, len(prefix_rows))
        pref_mean_watch = float(np.mean(pref_watch_vals)) if pref_watch_vals else float("nan")
        pref_tap_dev = (pref_taps / n_pref) - u_tap_rate

        rows = []
        slate_size = len(slate_games)
        for g in slate_games:
            gi = self.games[g]
            gs, gt = self.g_shown[g], self.g_taps[g]
            g_play_rate = (self.g_good[g] + 10.0 * global_rate) / (gs + 10.0)
            g_dev_season = (g_play_rate - global_rate) / global_std
            g_mean_gain = (self.g_gain[g] + 15.0 * global_gain) / (gs + 15.0)
            g_gain_dev_season = (g_mean_gain - global_gain) / global_gain_std
            grs = max(0, self.g_rec_shown[g])
            g_recent_rate = (max(0, self.g_rec_good[g]) + 8.0 * g_play_rate) / (grs + 8.0)
            g_dev_recent = (g_recent_rate - g_play_rate) / max(0.05, math.sqrt(g_play_rate * (1.0 - g_play_rate)))

            g_tap_rate = (gt + 2.0) / (gs + 10.0)
            g_post_gain = (self.g_post_gain[g] + 5.0 * 1.5) / (gt + 5.0)
            g_qq_rate = (self.g_qq[g] + 1.0) / (gt + 5.0)
            g_watch = self.g_watch_sum[g] / self.g_watch_cnt[g] if self.g_watch_cnt[g] else float("nan")
            g_watch_dev = (g_watch - gw_mean) / gw_std if not math.isnan(g_watch) else 0.0
            g_fam_g = self.attr_global_gain[("family", gi["family"])] / max(1, self.attr_global_shown[("family", gi["family"])])
            g_mech_g = self.attr_global_gain[("mechanic", gi["mechanic"])] / max(1, self.attr_global_shown[("mechanic", gi["mechanic"])])

            s_vals, r_vals = [], []
            for a in ATTRS:
                k = (u, a, gi[a])
                s_vals.append(self.u_attr_res[k] / (self.u_attr_cnt[k] + 5.0))
                r_vals.append(self.u_rec_attr_res[k] / (max(0, self.u_rec_attr_cnt[k]) + 4.0))
            attr_season_mean = sum(s_vals) / len(s_vals)
            attr_recent_mean = sum(r_vals) / len(r_vals)

            gd = float(gi["difficulty"]) if gi["difficulty"] else float("nan")
            if not math.isnan(gd):
                d_int = int(gd)
                u_gain_at_diff = (self.u_diff_gain[(u, d_int)] + 4.0 * global_gain) / (self.u_diff_shown[(u, d_int)] + 4.0)
                u_qq_at_diff = (self.u_diff_qq[(u, d_int)] + 0.5) / (self.u_diff_taps[(u, d_int)] + 3.0)
                skill_diff_gap = u_score_dev * (gd - 3.0) if not math.isnan(u_score) else float("nan")
            else:
                u_gain_at_diff = u_qq_at_diff = skill_diff_gap = float("nan")

            tsec = float(gi["typical_session_sec"]) if gi["typical_session_sec"] else float("nan")
            len_diff = abs(u_pref_len - tsec) if not (math.isnan(u_pref_len) or math.isnan(tsec)) else float("nan")

            ug = (u, g)
            ug_s, ug_t = self.ug_shown[ug], self.ug_taps[ug]

            f_seen = f_loved = f_fam_cnt = 0
            f_gain_sum = f_fam_res_sum = 0.0
            for fr in u_friends:
                fg = (fr, g)
                if self.ug_shown[fg] > 0:
                    f_seen += 1
                    f_gain_sum += self.ug_gain_sum[fg] / self.ug_shown[fg]
                    if self.ug_max_rel.get(fg, 0) >= 2:
                        f_loved += 1
                fc = self.u_attr_cnt[(fr, "family", gi["family"])]
                if fc > 0:
                    f_fam_res_sum += self.u_attr_res[(fr, "family", gi["family"])] / (fc + 5.0)
                    f_fam_cnt += 1

            pos_attr_sim = neg_attr_sim = pos_fam_match = pos_mech_match = neg_fam_match = last_sim = 0.0
            for idx, p in enumerate(prefix_rows):
                prel = relevance(p)
                pgain = GAIN[prel]
                pw = float(p["watch_ms"]) if p["watch_ms"] != "" else 0.0
                pgi = self.games.get(p["game_id"])
                if pgi:
                    overlap = sum(1 for a in ATTRS if pgi[a] == gi[a]) / len(ATTRS)
                    if prel >= 1:
                        w = pgain + 0.5
                        pos_attr_sim += w * overlap
                        if pgi["family"] == gi["family"]:
                            pos_fam_match += w
                        if pgi["mechanic"] == gi["mechanic"]:
                            pos_mech_match += w
                    else:
                        neg_w = max(0.2, 1.0 - min(pw, 12000.0) / 12000.0)
                        neg_attr_sim += neg_w * overlap
                        if pgi["family"] == gi["family"]:
                            neg_fam_match += neg_w
                    if idx == len(prefix_rows) - 1:
                        last_sim = overlap * (pgain if prel >= 1 else -0.5)

            rows.append({
                "game_id": g, "mechanic": gi["mechanic"] or "missing", "family": gi["family"] or "missing",
                "theme": gi["theme"] or "missing", "art_style": gi["art_style"] or "missing",
                "pace": gi["pace"] or "missing", "has_leaderboard": gi["has_leaderboard"] or "0",
                "platform": ui["platform"] or "missing",
                "pref_last_family": pref_last_family, "pref_last_outcome": pref_last_outcome,
                "difficulty": gd, "typical_session_sec": tsec,
                "editorial_stars": float(gi["editorial_stars"]) if gi["editorial_stars"] else float("nan"),
                "g_age_days": day - int(gi["added_day"] or 0),
                "u_age_days": day - int(ui["signup_day"] or 0),
                "g_shown": gs, "g_recent_shown": grs,
                "g_play_rate": g_play_rate, "g_recent_rate": g_recent_rate,
                "g_dev_season": g_dev_season, "g_dev_recent": g_dev_recent,
                "g_mean_gain": g_mean_gain, "g_gain_dev_season": g_gain_dev_season,
                "g_tap_rate": g_tap_rate, "g_post_gain": g_post_gain, "g_qq_rate": g_qq_rate,
                "g_watch": g_watch, "g_watch_dev": g_watch_dev,
                "g_fam_dev": (g_fam_g - global_gain) / global_gain_std,
                "g_mech_dev": (g_mech_g - global_gain) / global_gain_std,
                "u_shown": us, "u_recent_shown": urs,
                "u_play_rate": u_play_rate, "u_recent_rate": u_recent_rate,
                "u_dev_season": u_dev_season, "u_dev_recent": u_dev_recent,
                "u_tap_rate": u_tap_rate, "u_qq_rate": u_qq_rate,
                "u_score_dev": u_score_dev, "len_diff": len_diff,
                **{f"u_attr_{a}": v for a, v in zip(ATTRS, s_vals)},
                "attr_season_mean": attr_season_mean, "attr_recent_mean": attr_recent_mean,
                "attr_shift": attr_recent_mean - attr_season_mean,
                "u_gain_at_diff": u_gain_at_diff, "u_qq_at_diff": u_qq_at_diff, "skill_diff_gap": skill_diff_gap,
                "ug_shown": ug_s, "ug_taps": ug_t, "ug_notap": ug_s - ug_t,
                "ug_max_rel": self.ug_max_rel.get(ug, -1), "ug_last_rel": self.ug_last_rel.get(ug, -1),
                "ug_mean_gain": self.ug_gain_sum[ug] / ug_s if ug_s > 0 else float("nan"),
                "ug_days_since": day - self.ug_last_day[ug] if ug in self.ug_last_day else float("nan"),
                "u_friends": nf, "f_seen": f_seen, "f_loved": f_loved,
                "f_seen_frac": f_seen / max(1, nf), "f_loved_frac": f_loved / max(1, nf),
                "f_mean_gain": f_gain_sum / f_seen if f_seen > 0 else float("nan"),
                "f_fam_aff": f_fam_res_sum / f_fam_cnt if f_fam_cnt > 0 else 0.0,
                "pref_taps": pref_taps, "pref_mean_gain": pref_gain_sum / n_pref,
                "pref_mean_watch": pref_mean_watch, "pref_max_rel": pref_max_rel,
                "pref_tap_dev": pref_tap_dev,
                "pos_attr_sim": pos_attr_sim, "neg_attr_sim": neg_attr_sim,
                "pos_fam_match": pos_fam_match, "pos_mech_match": pos_mech_match,
                "neg_fam_match": neg_fam_match, "last_sim": last_sim, "slate_size": slate_size,
            })

        for col in ("g_mean_gain", "attr_season_mean", "pos_attr_sim", "f_loved_frac"):
            vals = [r[col] for r in rows if not math.isnan(r[col])]
            m = sum(vals) / len(vals) if vals else 0.0
            for r in rows:
                r[f"{col}_rel_slate"] = r[col] - m if not math.isnan(r[col]) else 0.0
        return rows


def fit_with_es(model_cls, params, fit_df, dev_df, full_df, target_col):
    es = model_cls(**params)
    es.fit(
        cb.Pool(fit_df[FEATURE_COLS], fit_df[target_col], cat_features=CAT_COLS),
        eval_set=cb.Pool(dev_df[FEATURE_COLS], dev_df[target_col], cat_features=CAT_COLS),
        early_stopping_rounds=80,
    )
    best_it = max(50, es.get_best_iteration() or 150)
    final = model_cls(**{**params, "iterations": best_it, "verbose": 0})
    final.fit(cb.Pool(full_df[FEATURE_COLS], full_df[target_col], cat_features=CAT_COLS))
    return final, best_it


def write_rankings(out_path, slates, scores):
    with open(out_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["session_id", "game_id", "score"])
        for r, s in zip(slates, scores):
            w.writerow([r["session_id"], r["game_id"], round(float(s), 6)])


def run_split(split: str) -> Path:
    games, users, friends = load_static()
    history_rows = read("train_impressions.csv", str(DATA_DIR / "train_impressions.csv"))
    if split == "test":
        history_rows = history_rows + read("val_events.csv", str(DATA_DIR / "val_events.csv"))
    history_rows = deduplicate(history_rows)

    by_day = defaultdict(list)
    for r in history_rows:
        by_day[int(r["day"])].append(r)

    state = DualWindowState(games, users, friends)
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
                prefix, slate = srows[:3], srows[3:]
                labels = [relevance(r) for r in slate]
                if max(labels) == 0:
                    continue
                feats = state.featurize_slate(srows[0]["user_id"], [r["game_id"] for r in slate], day, prefix)
                for row, rel in zip(feats, labels):
                    row["day"] = day
                    row["rel1"] = int(rel >= 1)
                    row["log_gain"] = float(np.log1p(GAIN[rel]))
                    records.append(row)
        state.update(by_day[day])

    df = pd.DataFrame(records)
    es_cutoff = max(r["day"] for r in records) - 3
    fit_df, dev_df = df[df["day"] <= es_cutoff], df[df["day"] > es_cutoff]

    base_params = {"iterations": 1200, "learning_rate": 0.03, "depth": 5, "l2_leaf_reg": 10.0, "random_seed": 42, "verbose": 0}
    m_p1, it_p1 = fit_with_es(cb.CatBoostClassifier, {**base_params, "loss_function": "Logloss"}, fit_df, dev_df, df, "rel1")
    m_log, it_log = fit_with_es(cb.CatBoostRegressor, {**base_params, "loss_function": "RMSE"}, fit_df, dev_df, df, "log_gain")
    m_q90, it_q90 = fit_with_es(cb.CatBoostRegressor, {**base_params, "loss_function": "Quantile:alpha=0.90"}, fit_df, dev_df, df, "log_gain")
    print(f"[{split}] best_iters -> p1:{it_p1}, log:{it_log}, q90:{it_q90}")

    pref_by_sess = defaultdict(list)
    for r in read(f"{split}_prefix.csv", str(DATA_DIR / f"{split}_prefix.csv")):
        pref_by_sess[r["session_id"]].append(r)
    for sid in pref_by_sess:
        pref_by_sess[sid].sort(key=lambda x: int(x["position"]))

    eval_start_day = 24 if split == "val" else 27
    state.evict_before(eval_start_day - RECENT_DAYS)
    eval_slates = read(f"{split}_slates.csv", str(DATA_DIR / f"{split}_slates.csv"))
    slate_by_sess = defaultdict(list)
    for r in eval_slates:
        slate_by_sess[r["session_id"]].append(r)

    eval_rows, eval_meta = [], []
    for sid, srows in slate_by_sess.items():
        day = int(srows[0]["ts"]) // 86400
        feats = state.featurize_slate(srows[0]["user_id"], [r["game_id"] for r in srows], day, pref_by_sess[sid])
        eval_rows.extend(feats)
        eval_meta.extend((sid, r["game_id"]) for r in srows)

    eval_pool = cb.Pool(pd.DataFrame(eval_rows)[FEATURE_COLS], cat_features=CAT_COLS)
    pred_p1 = m_p1.predict_proba(eval_pool)[:, 1]
    pred_log = np.expm1(m_log.predict(eval_pool))
    pred_q90 = np.expm1(m_q90.predict(eval_pool))
    scores = 0.60 * z_norm(pred_p1) + 0.25 * z_norm(pred_log) + 0.15 * z_norm(pred_q90)

    out_name = "val_rankings.csv" if split == "val" else "rankings_test.csv"
    out_path = HERE / out_name
    write_rankings(out_path, [{"session_id": sid, "game_id": gid} for sid, gid in eval_meta], scores)
    print(f"wrote {out_path} ({len(eval_meta)} rows)")
    return out_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["val", "test"], default="test")
    ap.add_argument("--data-dir", default=None, help="Path to dataset directory (default: ./data or ../data)")
    args = ap.parse_args()
    run_split(args.split)


if __name__ == "__main__":
    main()
