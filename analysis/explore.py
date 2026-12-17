"""Compare topic profiles without consulting action labels."""

import csv
from itertools import combinations
from pathlib import Path
import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD, NMF, LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import normalize
from sentence_transformers import SentenceTransformer
from bertopic import BERTopic
from umap import UMAP
from hdbscan import HDBSCAN
from prep import load_rows

out = Path("results/generated")
out.mkdir(exist_ok=True)
rows = load_rows()
profiles = []
quality = []
encoder = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2", device="cpu", local_files_only=True
)


def profile(model, k, y, metric, value):
    """Use the same top-five rule for every method. NPMI uses document presence."""
    all_terms = []
    coherence = []
    for label in sorted(set(y) - {-1}):
        mask = y == label
        weights = np.asarray(x[mask].mean(0)).ravel()
        idx = weights.argsort()[::-1][:5]
        idx = idx[weights[idx] > 0]
        all_terms.extend(idx)
        scores = []
        for a, b in combinations(idx, 2):
            joint = np.mean(present[:, a] & present[:, b])
            scores.append(
                -1
                if not joint
                else (
                    0
                    if joint == 1
                    else np.log(joint / (present[:, a].mean() * present[:, b].mean()))
                    / -np.log(joint)
                )
            )
        if scores:
            coherence.append(np.mean(scores))
        profiles.append(
            [
                side,
                model,
                k,
                label,
                mask.sum(),
                " ".join(
                    "NUMBER" if t.isdigit() and len(t) > 4 else t for t in words[idx]
                ),
            ]
        )
    quality.append(
        [
            side,
            model,
            k,
            metric,
            round(value, 4),
            len(coherence),
            sum(y == -1),
            round(np.mean(coherence), 4),
            round(len(set(all_terms)) / len(all_terms), 4),
        ]
    )


for req in [True, False]:
    side = "request" if req else "action"
    docs = sorted(set(r["request_clean" if req else "sentence"] for r in rows))
    vec = TfidfVectorizer(stop_words="english", min_df=1 if req else 2)
    x = vec.fit_transform(docs)
    words = vec.get_feature_names_out()
    counts = CountVectorizer(vocabulary=vec.vocabulary_).fit_transform(docs)
    present = counts.toarray() > 0
    z = normalize(TruncatedSVD(10 if req else 35, random_state=42).fit_transform(x))
    for k in ([3, 4, 5] if req else [6, 8, 10]):
        y = KMeans(k, n_init=20, random_state=42).fit_predict(z)
        profile("K-means", k, y, "silhouette", silhouette_score(z, y))
        nmf = NMF(k, init="nndsvda", max_iter=800, random_state=42)
        y = nmf.fit_transform(x).argmax(1)
        profile("NMF", k, y, "error", nmf.reconstruction_err_)
        svd = TruncatedSVD(k, random_state=42)
        y = svd.fit_transform(x).argmax(1)
        profile("LSA", k, y, "variance", svd.explained_variance_ratio_.sum())
        lda = LatentDirichletAllocation(k, max_iter=25, random_state=42)
        y = lda.fit_transform(counts).argmax(1)
        profile("LDA", k, y, "perplexity", lda.perplexity(counts))
    emb = encoder.encode(docs, normalize_embeddings=True)
    for size in ([3, 5] if req else [8, 15]):
        model = BERTopic(
            umap_model=UMAP(
                n_neighbors=5 if req else 15,
                n_components=5,
                min_dist=0,
                metric="cosine",
                random_state=42,
            ),
            hdbscan_model=HDBSCAN(min_cluster_size=size, min_samples=3),
            vectorizer_model=CountVectorizer(stop_words="english"),
        )
        y = np.asarray(model.fit_transform(docs, emb)[0])
        profile("BERTopic", size, y, "coverage", np.mean(y != -1))

for name, header, records in [
    ("topics", "side,model,k_or_minimum,topic,texts,terms", profiles),
    (
        "quality",
        "side,model,k_or_minimum,metric,value,occupied,outliers,npmi,diversity",
        quality,
    ),
]:
    with (out / (name + ".csv")).open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header.split(","))
        w.writerows(records)
