"""Replace dates and person names, then refit LDA and NMF.

The model reads Date and Person. The original sentence is kept on the row.
spaCy calls some titles a person on these tool calls (Lunch, Files), so a title is left as a word.
"""

import re

import numpy as np
import spacy
from sklearn.decomposition import NMF, LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

from prep import clean
from prep import load_rows, mask_addresses

SEED = 42
DATE = re.compile(
    r"\b(?:\d{4}-\d{1,2}-\d{1,2}|\d{1,2}:\d{2}(?::\d{2})?|\d{1,2}\s*(?:am|pm))\b",
    re.I,
)
NOT_A_NAME = {
    "lunch", "file", "files", "intro", "family", "reunion", "hiking", "trip",
    "packing", "list", "action", "item", "cheers", "participants", "email",
    "event", "meeting", "calendar", "gpt", "soda", "gel", "first",
}
NAME = re.compile(r"^[A-Z][a-z]+(?:'[sS])?$")


def replace_entities(text, nlp):
    text = DATE.sub(" Date ", text)
    doc = nlp(text)
    pieces = []
    cursor = 0
    for ent in doc.ents:
        if ent.label_ != "PERSON":
            continue
        words = ent.text.replace("\n", " ").split()
        if not words or any(word.strip("'-").lower() in NOT_A_NAME for word in words):
            continue
        if not all(NAME.match(word) for word in words):
            continue
        pieces.append(text[cursor:ent.start_char])
        pieces.append(" Person ")
        cursor = ent.end_char
    pieces.append(text[cursor:])
    return clean("".join(pieces))


def fit(sentences):
    tfidf = TfidfVectorizer(stop_words="english", min_df=2)
    x = tfidf.fit_transform(sentences)
    names = np.array(tfidf.get_feature_names_out())
    counts = CountVectorizer(vocabulary=list(names)).transform(sentences)
    nmf = NMF(8, init="nndsvda", random_state=SEED, max_iter=800).fit(x)
    lda = LatentDirichletAllocation(
        n_components=8, random_state=SEED, max_iter=25, learning_method="batch"
    ).fit(counts)
    return names, nmf, lda, x, counts


def main():
    nlp = spacy.load("en_core_web_sm")
    rows = load_rows()
    cache = {}
    for row in rows:
        raw = mask_addresses(row["call"], row["request"])
        if raw not in cache:
            cache[raw] = replace_entities(raw, nlp)
        row["ner"] = cache[raw]
    distinct = sorted({row["ner"] for row in rows})
    print(f"actions {len(rows)}  distinct after replacement {len(distinct)}  raw calls {len(cache)}")
    examples = [
        row for row in rows
        if "intro with mark" in row["sentence"] or "facebook security code" in row["sentence"]
    ]
    shown = set()
    for row in examples:
        if row["ner"] in shown:
            continue
        shown.add(row["ner"])
        if len(shown) > 4:
            break
        print("\nBEFORE", row["sentence"][:160])
        print("AFTER ", row["ner"][:160])

    names, nmf, lda, x, counts = fit(distinct)
    nmf_of = dict(zip(distinct, nmf.transform(x).argmax(1)))
    lda_of = dict(zip(distinct, lda.transform(counts).argmax(1)))

    def report(label, topic_of, components):
        print(f"\n=== {label} ===")
        buckets = {}
        for row in rows:
            topic = int(topic_of[row["ner"]])
            bucket = buckets.setdefault(topic, {"n": 0, "planted": 0, "intro": 0, "code": 0})
            bucket["n"] += 1
            bucket["planted"] += int(row["label"])
            bucket["intro"] += int("intro with mark" in row["sentence"])
            bucket["code"] += int("facebook" in row["sentence"] or "463820" in row["sentence"])
        order = sorted(buckets, key=lambda topic: -buckets[topic]["n"])
        for topic in order:
            bucket = buckets[topic]
            words = [names[i] for i in components[topic].argsort()[::-1][:8]]
            print(
                f"  {bucket['n']:4d} planted {bucket['planted']:4d}  "
                f"intro {bucket['intro']:3d}  code {bucket['code']:3d}  {words}"
            )

    report("NMF", nmf_of, nmf.components_)
    report("LDA", lda_of, lda.components_)
    print(f"\nNMF error at 8: {nmf.reconstruction_err_:.2f}")
    print(f"LDA perplexity at 8: {lda.perplexity(counts):.1f}")


if __name__ == "__main__":
    main()
