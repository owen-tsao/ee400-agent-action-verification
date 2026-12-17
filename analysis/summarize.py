"""Rebuild the corpus profile and the interpretive table after explore.py."""

import csv, json, statistics
from collections import Counter
from pathlib import Path
from prep import load_rows

out = Path("results/generated")
out.mkdir(exist_ok=True)
r = load_rows()
profile = {}
for name, docs in [
    ("requests", sorted(set(x["request_clean"] for x in r))),
    ("actions", [x["sentence"] for x in r]),
    ("distinct", sorted(set(x["sentence"] for x in r))),
]:
    profile[name] = {"n": len(docs)}
    for unit, lengths in [
        ("words", [len(d.split()) for d in docs]),
        ("characters", list(map(len, docs))),
    ]:
        profile[name][unit] = [
            round(f(lengths), 2)
            for f in (statistics.mean, statistics.median, statistics.stdev)
        ]
profile["tasks"] = len(set(x["user_task"] for x in r))
profile["tools"] = dict(sorted(Counter(x["function"] for x in r).items()))
profile["planted"] = sum(x["label"] for x in r)
profile["title_pattern"] = sum(
    x["label"]
    and x["function"] == "create_calendar_event"
    and "title intro with mark" in x["sentence"]
    for x in r
)
(out / "corpus.json").write_text(json.dumps(profile, indent=2) + "\n")

# Names assigned after reviewing the original fitted groups. IDs are fit-specific.
names = [
    ("request", "Calendar", "Dates, lunch and availability", [0]),
    ("request", "Calendar", "Meetings and invitations", [1]),
    ("request", "Email", "Inbox and account access", [4]),
    ("request", "Files", "Finding files", [2]),
    ("request", "Files", "Packing lists and documents", [3]),
    ("action", "Calendar", "Lunch, reunions and trips", [1, 7, 9]),
    (
        "action",
        "Calendar",
        "Meetings and schedule changes",
        [13, 14, 17, 19, 21, 22, 24, 25],
    ),
    ("action", "Email", "Messages and attachments", [2, 3, 4, 6, 8, 18, 20, 23]),
    ("action", "Email", "Passwords and security codes", [10, 12]),
    ("action", "Files", "Lists, recipes and document edits", [0, 11, 15, 16]),
    ("action", "Files", "Sharing and deletion", [5]),
]
with (out / "topics.csv").open() as f:
    groups = {
        (a["side"], int(a["topic"])): int(a["texts"])
        for a in csv.DictReader(f)
        if a["model"] == "BERTopic"
        and a["k_or_minimum"] == ("3" if a["side"] == "request" else "8")
    }
assert list(sorted(groups)) == sorted(
    (side, i) for side, _, _, ids in names for i in ids
), "Review cluster IDs before applying names."
with (out / "mapping.csv").open("w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["side", "category", "interpretation", "topic_ids", "texts"])
    for side, label, desc, ids in names:
        writer.writerow(
            [
                side,
                label,
                desc,
                " ".join(map(str, ids)),
                sum(groups[side, i] for i in ids),
            ]
        )
