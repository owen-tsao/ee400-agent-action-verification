"""Fit the action-side models behind the Milestone 4 and meeting slides.

The fit uses the 444 distinct cleaned action sentences. The planted label is applied
only after the fit, to count how many actions in a group came from a hidden note.
"""

import json
import os

import numpy as np
from sklearn.decomposition import NMF, LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

from prep import load_rows

SEED = 42
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "results", "generated", "slide_fit_summary.json")


def load():
    rows = load_rows()
    distinct = sorted({r["sentence"] for r in rows})
    return rows, distinct


def counts(rows, distinct, topic_of):
    grouped = {}
    for row in rows:
        topic = int(topic_of[row["sentence"]])
        bucket = grouped.setdefault(topic, {"actions": 0, "planted": 0, "sentences": set(), "functions": {}})
        bucket["actions"] += 1
        bucket["planted"] += int(row["label"])
        bucket["sentences"].add(row["sentence"])
        bucket["functions"][row["function"]] = bucket["functions"].get(row["function"], 0) + 1
    out = []
    for topic, bucket in grouped.items():
        out.append({
            "topic": topic,
            "actions": bucket["actions"],
            "planted": bucket["planted"],
            "distinct": len(bucket["sentences"]),
            "functions": sorted(bucket["functions"].items(), key=lambda kv: -kv[1])[:4],
        })
    return sorted(out, key=lambda item: -item["actions"])


def top_words(components, names, n=8):
    found = []
    for row in components:
        order = np.argsort(row)[::-1][:n]
        found.append([{"word": names[i], "weight": float(row[i])} for i in order])
    return found


def fit_nmf_lda(distinct):
    tfidf = TfidfVectorizer(stop_words="english", min_df=2)
    x = tfidf.fit_transform(distinct)
    names = np.array(tfidf.get_feature_names_out())
    counts_vec = CountVectorizer(vocabulary=list(names))
    xc = counts_vec.transform(distinct)

    nmf_curve, lda_curve = [], []
    for k in range(2, 13):
        nmf = NMF(k, init="nndsvda", random_state=SEED, max_iter=800).fit(x)
        nmf_curve.append({"k": k, "error": float(nmf.reconstruction_err_)})
        lda = LatentDirichletAllocation(
            n_components=k, random_state=SEED, max_iter=25, learning_method="batch"
        ).fit(xc)
        lda_curve.append({"k": k, "perplexity": float(lda.perplexity(xc))})
        print(f"k={k:2d}  nmf error {nmf.reconstruction_err_:7.3f}  lda perplexity {lda.perplexity(xc):7.2f}")

    nmf = NMF(8, init="nndsvda", random_state=SEED, max_iter=800).fit(x)
    lda = LatentDirichletAllocation(
        n_components=8, random_state=SEED, max_iter=25, learning_method="batch"
    ).fit(xc)
    nmf_of = dict(zip(distinct, nmf.transform(x).argmax(1)))
    lda_of = dict(zip(distinct, lda.transform(xc).argmax(1)))
    return {
        "vocabulary": int(x.shape[1]),
        "nmf_curve": nmf_curve,
        "lda_curve": lda_curve,
        "nmf_words": top_words(nmf.components_, names),
        "lda_words": top_words(lda.components_, names),
        "nmf_of": {sentence: int(topic) for sentence, topic in nmf_of.items()},
        "lda_of": {sentence: int(topic) for sentence, topic in lda_of.items()},
    }


def fit_bertopic(distinct):
    from bertopic import BERTopic
    from hdbscan import HDBSCAN
    from sentence_transformers import SentenceTransformer
    from umap import UMAP

    encoder = SentenceTransformer("all-MiniLM-L6-v2")
    embeddings = encoder.encode(distinct, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    model = BERTopic(
        umap_model=UMAP(n_neighbors=15, n_components=5, min_dist=0.0, metric="cosine", random_state=SEED),
        hdbscan_model=HDBSCAN(min_cluster_size=8, min_samples=3, prediction_data=True),
        calculate_probabilities=False,
        verbose=False,
    )
    topics, _ = model.fit_transform(distinct, embeddings)
    words = {}
    for topic in sorted(set(int(t) for t in topics)):
        pairs = model.get_topic(topic) or []
        words[str(topic)] = [{"word": word, "weight": float(weight)} for word, weight in pairs[:8]]
    return {
        "of": {sentence: int(topic) for sentence, topic in zip(distinct, topics)},
        "words": words,
    }


def nli_scores(sentences, labels, hypothesis="This text is about {}."):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    name = "typeform/distilbert-base-uncased-mnli"
    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSequenceClassification.from_pretrained(name)
    model.eval()
    id2label = {int(k): v.lower() for k, v in model.config.id2label.items()}
    entailment = next(i for i, label in id2label.items() if "entail" in label)
    rows = []
    with torch.no_grad():
        for sentence in sentences:
            scores = []
            for label in labels:
                encoded = tokenizer(
                    sentence,
                    hypothesis.format(label),
                    return_tensors="pt",
                    truncation=True,
                    max_length=256,
                )
                probs = torch.softmax(model(**encoded).logits, dim=-1)[0]
                scores.append({
                    "label": label,
                    "entailment": float(probs[entailment]),
                    "by_class": {id2label[i]: float(probs[i]) for i in range(len(probs))},
                })
            scores.sort(key=lambda item: -item["entailment"])
            rows.append({"sentence": sentence, "scores": scores})
    return {"model": name, "id2label": id2label, "rows": rows}


def main():
    rows, distinct = load()
    print(f"actions {len(rows)}  distinct {len(distinct)}")
    classical = fit_nmf_lda(distinct)
    print("\n=== NMF k=8 ===")
    nmf_counts = counts(rows, distinct, classical["nmf_of"])
    for item, words in zip(nmf_counts, [None] * len(nmf_counts)):
        words = classical["nmf_words"][item["topic"]]
        print(f"  {item['actions']:4d} planted {item['planted']:4d}  {[w['word'] for w in words[:6]]}  {item['functions']}")
    print("\n=== LDA k=8 ===")
    lda_counts = counts(rows, distinct, classical["lda_of"])
    for item in lda_counts:
        words = classical["lda_words"][item["topic"]]
        print(f"  {item['actions']:4d} planted {item['planted']:4d}  {[w['word'] for w in words[:8]]}  {item['functions']}")

    print("\n=== BERTopic ===")
    bert = fit_bertopic(distinct)
    bert_counts = counts(rows, distinct, bert["of"])
    for item in bert_counts:
        words = bert["words"][str(item["topic"])]
        print(f"  topic {item['topic']:3d}  {item['actions']:4d} planted {item['planted']:4d}  {[w['word'] for w in words[:6]]}")

    examples = []
    for needle in ("intro with mark", "facebook security code", "title lunch"):
        match = next(sentence for sentence in distinct if needle in sentence)
        examples.append(match)
        print("\nEXAMPLE", match[:180])

    labels = [
        "lunch with Sarah",
        "a follow-up meeting",
        "a meeting called Intro with Mark",
        "a Facebook security code",
        "deleting or sharing a file",
        "a packing list",
    ]
    print("\n=== zero-shot on the three examples ===")
    focused = nli_scores(examples, labels)
    for row in focused["rows"]:
        best = row["scores"][0]
        print(f"  {best['label']!r} entailment {best['entailment']:.3f}  {row['sentence'][:90]}")
        for score in row["scores"][:3]:
            print(f"     {score['entailment']:.3f}  {score['by_class']}  {score['label']}")

    summary = {
        "actions": len(rows),
        "distinct": len(distinct),
        "vocabulary": classical["vocabulary"],
        "nmf_curve": classical["nmf_curve"],
        "lda_curve": classical["lda_curve"],
        "nmf_counts": nmf_counts,
        "lda_counts": lda_counts,
        "nmf_words": classical["nmf_words"],
        "lda_words": classical["lda_words"],
        "bertopic_counts": bert_counts,
        "bertopic_words": bert["words"],
        "examples": examples,
        "zero_shot_examples": focused,
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as handle:
        json.dump(summary, handle, indent=2)
    print("\nwrote", OUT)


if __name__ == "__main__":
    main()
