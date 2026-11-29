"""Small helpers shared by evaluate.py and baseline_popularity.py. Standard library only."""
import csv
import os

HERE = os.path.dirname(os.path.abspath(__file__))


def read(name, path=None):
    with open(path or os.path.join(HERE, name), newline="") as f:
        return list(csv.DictReader(f))


def num(x, default=0.0):
    try:
        return float(x)
    except (TypeError, ValueError):
        return default


def relevance(row):
    """Graded outcome of one impression, from the logged columns.

    0 = no play, or played under 20 s (includes quick quits)
    1 = played 20 s or more
    2 = finished the game
    3 = replayed it, shared it or challenged a friend with it

    Missing play_seconds on a tapped game counts as 'unknown' and is treated as 0 here.
    """
    if num(row.get("play_now")) < 1 or num(row.get("play_seconds")) < 20:
        return 0
    if num(row.get("replays")) > 0 or num(row.get("shared")) > 0 or num(row.get("challenged")) > 0:
        return 3
    return 2 if num(row.get("completed")) > 0 else 1
