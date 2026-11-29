# Atoms Recommender Prototype (`submission`)

Incremental CatBoost recommendation pipeline adapted from the DrivenData Water Supply Forecast Rodeo (`wsfr`) 1st-place `submission_src` pattern (dual-window z-score deviations + multi-regime targets + native categorical interactions).

See [`README.md`](README.md) for the full design write-up, architecture diagram, research adaptations, and evaluation analysis.

## Files

* `base.py` — Step 0: basic `CatBoostClassifier` (`relevance >= 1`) using static game/user metadata and smoothed game play rate.
* `hypothesis1.py` — Hypothesis 1: adds WSFR-style dual-window z-score deviations (`season` vs. `7-day recent`) and user-attribute residuals.
* `hypothesis2.py` — Hypothesis 2: adapts WSFR multi-quantile prediction to zero-inflated clicks (`86.8%` zeros) via 3 regimes (`P(rel >= 1)`, `RMSE` on `log1p(gain)`, `Quantile:alpha=0.90` on `log1p(gain)`).
* `hypothesis3.py` — Hypothesis 3: adds live 3-impression session prefix context and exact `(user, game)` repeat memory.
* `hypothesis4.py` — Hypothesis 4: adds social (`friends.csv`), clickbait separation (`g_post_gain`, `g_qq_rate`), `Skill x Difficulty`, per-attribute residuals, slate-relative centering, and log deduplication / zero-slate filtering.
* `main.py` — Final runner supporting `--split val`, `--split test` (default: `test`, training on `train_impressions.csv` + `val_events.csv` and writing `rankings_test.csv`), and `--data-dir`.

## Setup & Dataset Placement (Option B: Standalone Repo)

`main.py` and `hypothesis4.py` automatically look for the assignment's `data/` folder in three places (in order):
1. `ATOMS_DATA_DIR` environment variable (or `--data-dir /path/to/data` on `main.py`)
2. `./data/` inside the cloned repository root
3. `../data/` alongside the cloned repository root

Place or symlink the assignment's `data/` directory into `./data/` (or alongside `../data/`), then run:

Using `uv`:
```bash
uv sync
uv run main.py --split val
uv run data/evaluate.py --split val --rankings val_rankings.csv
uv run main.py --split test
```

Using `pip`:
```bash
pip install -r requirements.txt
python main.py --split val
python data/evaluate.py --split val --rankings val_rankings.csv
python main.py --split test
```

*(If your `data/` directory is in the parent folder or custom path, pass `--data-dir /path/to/data` to `main.py` and adjust `data/evaluate.py` accordingly.)*

## Validation Progression (`evaluate.py --split val`)

604 scored validation sessions (`110` cold-user sessions):

| Step | Script | `ndcg@5` | `cold_users_ndcg@5` | `new_game_share@5` | `unranked_pairs` |
|---|---|---:|---:|---:|---:|
| Popularity Baseline | `data/baseline_popularity.py` | `0.4032` | `0.3800` | `0.0197` | `0` |
| Step 0 (Basic CatBoost) | `base.py` | `0.4051` | `0.3737` | `0.0170` | `0` |
| Hypothesis 1 (Dual-Window) | `hypothesis1.py` | `0.4758` | `0.3971` | `0.0225` | `0` |
| Hypothesis 2 (`val_log` / 3-Regime) | `hypothesis2.py` | `0.4770` / `0.4749` | `0.3763` / `0.3816` | `0.0197` / `0.0220` | `0` |
| Hypothesis 3 (+ Prefix & `(u,g)`) | `hypothesis3.py` | `0.4856` | `0.4038` | `0.0190` | `0` |
| **Hypothesis 4 (+ Domain & Hygiene)** | **`hypothesis4.py` / `main.py`** | **`0.5218`** | **`0.4397`** | **`0.0200`** | **`0`** |

## Held-Out Test Output

`rankings_test.csv` (`9,725` lines: header + `9,724` rows matching `data/test_slates.csv`, `0` missing pairs, `0` NaNs).
