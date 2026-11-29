import math

import numpy as np
from scipy.stats import spearmanr
from sklearn.decomposition import NMF
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold, cross_val_predict

from recommender import store


def load():
    """albums from the collection that already have a parsed release page"""
    return [r for r in store.library(store.connect()) if "descriptors" in r]


def features(r) -> dict[str, float]:
    f = {f"g:{g}": 1.0 for g in r["pri_genres"]}
    f |= {f"g:{g}": 0.5 for g in r["sec_genres"]}
    # descriptors come sorted by vote weight; discount like dcg
    f |= {f"d:{d}": 1 / math.log2(i + 2) for i, d in enumerate(r["descriptors"])}
    return f


def matrix(rel, min_df=3):
    dv = DictVectorizer()
    X = dv.fit_transform([features(r) for r in rel])
    keep = np.asarray((X > 0).sum(0)).ravel() >= min_df
    X = X[:, keep]
    names = dv.get_feature_names_out()[keep]
    return TfidfTransformer().fit_transform(X), names


def modes(X, names, ratings, k):
    nmf = NMF(k, init="nndsvda", random_state=0, max_iter=1000)
    W = nmf.fit_transform(X)
    share = W / (W.sum(1, keepdims=True) + 1e-9)
    rated = ~np.isnan(ratings)
    out = []
    for c in range(k):
        top = names[np.argsort(nmf.components_[c])[::-1][:8]]
        w = share[rated, c]
        out.append({
            "mode": c,
            "terms": [t.split(":", 1)[1] for t in top],
            "albums": float(share[:, c].sum()),
            "mean_rating": float((w * ratings[rated]).sum() / w.sum()) if w.sum() else None,
        })
    return sorted(out, key=lambda m: -m["albums"]), W


def crowd_deviation(X, names, mine, crowd, top=12):
    m = RidgeCV(alphas=np.logspace(-1, 2, 12)).fit(X, mine - crowd)
    order = np.argsort(m.coef_)
    return [names[i] for i in order[::-1][:top]], [names[i] for i in order[:top]]


def evaluate(X, mine, crowd):
    base = spearmanr(crowd, mine).statistic
    from scipy.sparse import hstack, csr_matrix
    Xc = hstack([X, csr_matrix(crowd[:, None])]).tocsr()
    pred = cross_val_predict(RidgeCV(alphas=np.logspace(-1, 2, 12)), Xc, mine, cv=KFold(5, shuffle=True, random_state=0))
    return {"crowd_only": base, "crowd+features": spearmanr(pred, mine).statistic}


def main(k=10):
    rel = load()
    X, names = matrix(rel)
    ratings = np.array([r["my_rating"] or np.nan for r in rel])
    print(f"{len(rel)} releases, {X.shape[1]} features, {int((~np.isnan(ratings)).sum())} rated\n")
    ms, _ = modes(X, names, ratings, k)
    for m in ms:
        mr = f"{m['mean_rating']:.2f}" if m["mean_rating"] else "-"
        print(f"[{m['albums']:5.1f} albums, my avg {mr}] {', '.join(m['terms'])}")
    sel = [i for i, r in enumerate(rel) if r["my_rating"] and r["avg_rating"]]
    mine = ratings[sel]
    crowd = np.array([rel[i]["avg_rating"] for i in sel])
    over, under = crowd_deviation(X[sel], names, mine, crowd)
    print("\nrate higher than the crowd:", ", ".join(over))
    print("rate lower than the crowd:", ", ".join(under))
    print("\nspearman vs my ratings (5-fold cv):", {k: round(v, 3) for k, v in evaluate(X[sel], mine, crowd).items()})


assert features({"pri_genres": ["a"], "sec_genres": ["b"], "descriptors": ["x", "y"]}) == {"g:a": 1.0, "g:b": 0.5, "d:x": 1.0, "d:y": 1 / math.log2(3)}

if __name__ == "__main__":
    main()
