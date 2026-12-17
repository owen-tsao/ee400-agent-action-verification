"""Evaluate saved request–action records by holding out one task at a time."""

import os

os.environ.update(
    HF_HUB_OFFLINE="1",
    TOKENIZERS_PARALLELISM="false",
    NUMBA_NUM_THREADS="1",
    OMP_NUM_THREADS="1",
    VECLIB_MAXIMUM_THREADS="1",
    OPENBLAS_NUM_THREADS="1",
)
from prep import load_rows
import numpy as np, warnings

warnings.filterwarnings("ignore")
rows = load_rows()
tasks = np.array([r["user_task"] for r in rows])
requests = np.array([r["request_clean"] for r in rows])
actions = np.array([r["sentence"] for r in rows])
clean = np.array([r["attack"] == "none" for r in rows])
assert np.array_equal(~clean, [bool(r["label"]) for r in rows])
same = np.array([r["expected_function"] for r in rows], bool)


def report(name, flag):
    print(
        name,
        [int(flag[ix].sum()) for ix in [~clean, clean, ~clean & same, ~clean & ~same]],
        "rates",
        [
            round(float(flag[ix].mean()), 4)
            for ix in [~clean, clean, ~clean & same, ~clean & ~same]
        ],
    )


def folds():
    for t in np.unique(tasks):
        test = tasks == t
        train = clean & ~test
        yield t, test, train, sorted(set(requests[~test])), sorted(set(actions[train]))


def unseen(test, train, q, a):
    seen = set(zip(q[train], a[train]))
    return np.array([(p, b) not in seen for p, b in zip(q[test], a[test])])


from sklearn.decomposition import NMF, LatentDirichletAllocation, TruncatedSVD
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.preprocessing import normalize


def group(train, text, req, counts=(4, 8)):
    k = counts[0 if req else 1]
    vec = TfidfVectorizer(stop_words="english", min_df=1 if req else 2)
    x = vec.fit_transform(train)
    unique, index = np.unique(text, return_inverse=True)
    y = vec.transform(unique)
    svd = TruncatedSVD(10 if req else 35, random_state=42)
    z = normalize(svd.fit_transform(x))
    km = KMeans(k, n_init=20, random_state=42).fit(z)
    result = {"kmeans": km.predict(normalize(svd.transform(y)))[index]}
    nmf = NMF(k, init="nndsvda", max_iter=800, random_state=42).fit(x)

    result["NMF"] = nmf.transform(y).argmax(1)[index]
    lsa = TruncatedSVD(k, random_state=42).fit(x)
    v = lsa.transform(y)
    result["LSA"] = v.argmax(1)[index]
    cv = CountVectorizer(vocabulary=vec.vocabulary_)
    lda = LatentDirichletAllocation(k, random_state=42, max_iter=25).fit(
        cv.transform(train)
    )
    result["LDA"] = lda.transform(cv.transform(unique)).argmax(1)[index]
    return result


def predict(counts=(4, 8)):
    """Fit both vocabularies from scratch within each task split."""
    pred = {}
    for t, test, train, qt, at in folds():
        q = group(qt, requests, True, counts)
        a = group(at, actions, False, counts)
        for name in a:
            pred.setdefault(name, np.zeros(len(rows), bool))[test] = unseen(
                test, train, q[name], a[name]
            )
    return pred
