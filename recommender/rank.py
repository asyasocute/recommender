"""ranking of the candidate pool: fit (artist / tags / stature), explore and niche knobs, fit floor,
gumbel sampling, mmr diversity, one album per artist. cheap, runs on every page view."""
import math
import random

import numpy as np
from scipy.stats import rankdata
from sklearn.feature_extraction import DictVectorizer
from sklearn.preprocessing import normalize

from recommender.heard import HEARD_MIN_TRACKS


def _pct(x: np.ndarray) -> np.ndarray:
    """percentile rank in [0, 1]; ties share a rank (argsort would order them by list position)"""
    if len(x) < 2:
        return np.full(len(x), 0.5)
    return (rankdata(x, method="average") - 1) / (len(x) - 1)


# album eval grid 2026-11-29 (split folds 0-2 / 3-4): flat optimum; mode affinity adds nothing
FIT_WEIGHTS = {"artist": 0.5, "tag": 0.2, "stature": 0.3, "mode": 0.0}


DIVERSITY = 0.25   # mmr penalty: score − DIVERSITY · max tag-cosine to albums already picked


MMR_WINDOW = 200


def features(pool: list[dict], explore=0.5, niche=0.5, w=FIT_WEIGHTS) -> dict[str, np.ndarray]:
    """per-album ranking features and the final score (no sampling noise); evaluate.py scores these directly"""
    artist = _pct(np.array([p["artist_score"] for p in pool]))
    tf = np.array([p["tag_fit"] if p["tag_fit"] is not None else np.nan for p in pool])
    tag = np.where(np.isnan(tf), 0.5, _pct(np.nan_to_num(tf, nan=np.nanmedian(tf) if np.isfinite(tf).any() else 0)))
    big = np.array([p.get("stature") if p.get("stature") is not None else 0.5 for p in pool])
    ma = np.array([p.get("mode_affinity") if p.get("mode_affinity") is not None else np.nan for p in pool])
    mode = np.where(np.isnan(ma), 0.5, _pct(np.nan_to_num(ma, nan=0.0)))
    fit = w["artist"] * artist + w["tag"] * tag + w["stature"] * big + w.get("mode", 0.0) * mode
    novelty = 0.5 * np.array([not p["known_artist"] for p in pool]) + 0.5 * (1 - _pct(np.array([p["closest_liked"] for p in pool])))
    fans = np.array([p["fans"] if p.get("fans") is not None else np.nan for p in pool], dtype=float)
    # unknown fan count (albums deezer doesn't list) = middle, not "most obscure"
    obscurity = np.where(np.isnan(fans), 0.5, 1 - _pct(np.log1p(np.nan_to_num(fans, nan=0.0))))
    score = fit + 1.2 * (explore - 0.5) * novelty + 0.8 * (niche - 0.5) * obscurity
    # explore lowers the fit floor but never removes it
    keep = fit >= np.quantile(fit, 0.6 - 0.5 * explore)
    return {"fit": fit, "novelty": novelty, "obscurity": obscurity, "stature": big, "score": score, "keep": keep}


def _mmr(order: list[int], score: np.ndarray, pool: list[dict]) -> list[int]:
    """re-order the head of the list so near-identical albums (by tags) don't stack up; the tail keeps its order"""
    head, tail = order[:MMR_WINDOW], order[MMR_WINDOW:]
    if len(head) < 2 or DIVERSITY == 0:
        return order
    V = normalize(DictVectorizer().fit_transform([pool[i]["tags"] or {"_": 1.0} for i in head]))
    sim = (V @ V.T).toarray()
    has_tags = np.array([bool(pool[i]["tags"]) for i in head])
    sim[~has_tags, :] = 0
    sim[:, ~has_tags] = 0
    left, picked, max_sim = list(range(len(head))), [], np.zeros(len(head))
    while left:
        j = max(left, key=lambda j: score[head[j]] - DIVERSITY * max_sim[j])
        left.remove(j)
        picked.append(head[j])
        max_sim = np.maximum(max_sim, sim[j])
    return picked + tail


def _finished(p) -> bool:
    """pools built before heard_state existed fall back to the old track-count rule"""
    return p.get("heard_state") == "finished" if "heard_state" in p else p.get("heard", 0) >= HEARD_MIN_TRACKS


def rank(pool: list[dict], explore=0.5, niche=0.5, n=30, rng_seed=None, hide_heard=True, min_tau=0.0,
         exempt_wishlist=True) -> list[dict]:
    """exempt_wishlist: wishlist albums skip the fit floor and the one-album-per-artist rule (so they stay in the
    general recs); off when ranking the wishlist alone, where the floor and the per-artist rule pick the best of it"""
    if not pool:
        return []
    f = features(pool, explore, niche)
    score = f["score"]
    keep = f["keep"] | np.array([bool(p["wishlist"]) and exempt_wishlist for p in pool])
    rng = random.Random(rng_seed)
    tau = max(0.15 * explore, min_tau)
    noisy = score + np.array([-tau * math.log(-math.log(rng.random() or 1e-12)) for _ in pool])  # gumbel-top-k
    order = _mmr([i for i in np.argsort(-noisy) if keep[i]], noisy, pool)
    out, seen_artists = [], set()
    for i in order:
        p = pool[i]
        if hide_heard and _finished(p) and not p["wishlist"]:
            continue
        if p["artist_key"] in seen_artists and not (p["wishlist"] and exempt_wishlist):
            continue
        seen_artists.add(p["artist_key"])
        out.append(p | {k: round(float(f[k][i]), 3) for k in ("fit", "novelty", "obscurity", "stature", "score")})
        if len(out) == n:
            break
    return out


assert list(_pct(np.array([3.0, 1.0, 2.0]))) == [1.0, 0.0, 0.5] and list(_pct(np.array([0.0, 0.0, 5.0]))) == [0.25, 0.25, 1.0]
