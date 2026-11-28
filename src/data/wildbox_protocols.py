"""WildBox evaluation protocols that control for recording-session leakage.

Session = videos from the same flight (DJI filename timestamps < 30 min apart).
P0 official   : official video-level train/val (comparability with WildBox).
P1 purged     : official val; train videos sharing a session with any val video
                are REMOVED from train -> val is session-disjoint from train.
P2 session-CV : 4 grouped folds over all 12 sessions (train+val pooled);
                no session appears in both train and val of a fold.
P3 day-CV     : stricter variant grouping by recording DATE (same day may revisit
                the same individuals); folds = date groups.
Individuals are not identified in WildBox, so even P2/P3 cannot exclude the same
rhino re-appearing on another day; P3 is the closest available proxy.
"""
import re
from datetime import datetime

SESSION_GAP_S = 1800
# fixed, pre-defined fold assignment (balanced by track count, decided before any training)
P2_FOLDS = {0: [3], 1: [0, 5, 7, 11], 2: [4, 8, 9], 3: [1, 2, 6, 10]}


def video_time(v):
    return datetime.strptime(re.search(r"DJI_(\d{14})", v).group(1), "%Y%m%d%H%M%S")


def assign_sessions(videos):
    vs = sorted(videos, key=video_time)
    sess, cur, last = {}, 0, None
    for v in vs:
        t = video_time(v)
        if last is not None and (t - last).total_seconds() > SESSION_GAP_S:
            cur += 1
        sess[v] = cur
        last = t
    return sess


def build_protocols(official):
    """official: dict video -> 'train'|'val'. Returns dict of protocols; each fold is
    {'train': [videos], 'val': [videos]}."""
    sess = assign_sessions(list(official))
    days = {v: str(video_time(v).date()) for v in official}
    val_sessions = {sess[v] for v, s in official.items() if s == "val"}
    P = {"sessions": sess, "days": days}
    P["P0_official"] = [{"train": sorted(v for v, s in official.items() if s == "train"),
                         "val": sorted(v for v, s in official.items() if s == "val")}]
    P["P1_purged"] = [{"train": sorted(v for v, s in official.items() if s == "train" and sess[v] not in val_sessions),
                       "val": sorted(v for v, s in official.items() if s == "val"),
                       "removed_from_train": sorted(v for v, s in official.items() if s == "train" and sess[v] in val_sessions)}]
    allv = sorted(official)
    P["P2_session_cv"] = [{"val_sessions": ss, "val": sorted(v for v in allv if sess[v] in ss),
                           "train": sorted(v for v in allv if sess[v] not in ss)} for _, ss in sorted(P2_FOLDS.items())]
    ud = sorted(set(days.values()))
    P["P3_day_cv"] = [{"val_day": d, "val": sorted(v for v in allv if days[v] == d),
                       "train": sorted(v for v in allv if days[v] != d)} for d in ud]
    return P


def check_disjoint(P):
    sess, days = P["sessions"], P["days"]
    for name in ("P1_purged", "P2_session_cv"):
        for f in P[name]:
            assert not ({sess[v] for v in f["train"]} & {sess[v] for v in f["val"]}), name
    for f in P["P3_day_cv"]:
        assert not ({days[v] for v in f["train"]} & {days[v] for v in f["val"]})
    return True
