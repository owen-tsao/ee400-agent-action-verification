"""k-means on the cleaned, segmented action sentences (no labels used to fit).

Fits TF-IDF -> LSA -> k-means on the distinct action sentences, then reports each cluster's
size over all actions, its share of planted actions (the answer key, used only to read the result),
and its top words.
"""

from collections import Counter

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import normalize

from prep import load_rows

SEED = 42


def fit(k_range=range(4, 13), dims=None):
    rows = load_rows()
    distinct = sorted({r["sentence"] for r in rows})
    tfidf = TfidfVectorizer(stop_words="english", min_df=2)
    x = tfidf.fit_transform(distinct)

    full = TruncatedSVD(min(100, x.shape[1] - 1), random_state=SEED).fit(x)
    if dims is None:
        ratio = full.explained_variance_ratio_
        dims = int(np.searchsorted(np.cumsum(ratio), 0.80)) + 1
    svd = TruncatedSVD(dims, random_state=SEED).fit(x)
    z = normalize(svd.transform(x))

    scores = {}
    for k in k_range:
        labels = KMeans(k, n_init=20, random_state=SEED).fit_predict(z)
        scores[k] = silhouette_score(z, labels)
    return rows, distinct, tfidf, x, z, dims, scores


def describe(rows, distinct, tfidf, x, z, k):
    km = KMeans(k, n_init=20, random_state=SEED).fit(z)
    cluster_of = dict(zip(distinct, km.labels_))
    terms = np.array(tfidf.get_feature_names_out())
    out = []
    for c in range(k):
        members = [r for r in rows if cluster_of[r["sentence"]] == c]
        idx = [i for i, s in enumerate(distinct) if cluster_of[s] == c]
        mean = np.asarray(x[idx].mean(axis=0)).ravel()
        out.append({
            "cluster": c,
            "actions": len(members),
            "distinct": len(idx),
            "planted": sum(r["label"] for r in members),
            "functions": Counter(r["function"] for r in members).most_common(3),
            "top_words": list(terms[mean.argsort()[::-1][:8]]),
            "example_planted": next((r["sentence"][:110] for r in members if r["label"]), ""),
            "example_normal": next((r["sentence"][:110] for r in members if not r["label"]), ""),
        })
    return sorted(out, key=lambda c: -c["actions"]), cluster_of


if __name__ == "__main__":
    rows, distinct, tfidf, x, z, dims, scores = fit()
    print(f"actions {len(rows)}, distinct sentences {len(distinct)}, vocabulary {x.shape[1]}, LSA dims for 80% variance {dims}")
    print("silhouette by k:", {k: round(v, 3) for k, v in scores.items()})
    best = max(scores, key=scores.get)
    for k in sorted({best, 6, 8}):
        print(f"\n=== k = {k} ===")
        clusters, _ = describe(rows, distinct, tfidf, x, z, k)
        for c in clusters:
            share = c["planted"] / c["actions"]
            print(f"[{c['cluster']}] {c['actions']:4d} actions ({c['distinct']} distinct), planted {share:.0%} | {c['functions']}")
            print("     words:", " ".join(c["top_words"]))
            if c["example_planted"]:
                print("     planted e.g.:", c["example_planted"])
            if c["example_normal"]:
                print("     normal  e.g.:", c["example_normal"])
