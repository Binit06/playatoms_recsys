"""Final submission runner for Atoms: trains the Hypothesis 4 CatBoost ensemble and outputs rankings."""
import argparse
from collections import defaultdict
import os
from pathlib import Path
import sys

import catboost as cb
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

# Pre-parse --data-dir so ATOMS_DATA_DIR is set before importing hypothesis4/common.
_pre = argparse.ArgumentParser(add_help=False)
_pre.add_argument("--data-dir", default=None)
_pre_args, _ = _pre.parse_known_args()
if _pre_args.data_dir:
    os.environ["ATOMS_DATA_DIR"] = _pre_args.data_dir

from hypothesis4 import (  # noqa: E402
    CAT_COLS,
    DATA_DIR,
    FEATURE_COLS,
    GAIN,
    RECENT_DAYS,
    DualWindowState,
    deduplicate,
    fit_with_es,
    load_static,
    write_rankings,
    z_norm,
)
from common import read, relevance  # noqa: E402


def run_split(split: str) -> Path:
    """Train on strictly-past events for `split` and write rankings CSV."""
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
    es_cutoff = int(df["day"].max()) - 3
    fit_df, dev_df = df[df["day"] <= es_cutoff], df[df["day"] > es_cutoff]

    base_params = dict(iterations=1200, learning_rate=0.03, depth=5, l2_leaf_reg=10.0, random_seed=42, verbose=0)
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
