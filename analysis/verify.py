"""Check all published tables using only the standard library."""

import csv
import json
import sys
from collections import Counter
from pathlib import Path

root = Path(__file__).resolve().parents[1]
folder = root / "results"
if "--generated" in sys.argv:
    folder = folder / "generated"


def rows(name):
    with (folder / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def read(name):
    return json.loads((folder / (name + ".json")).read_text())


d = read("corpus")
assert (
    d["tasks"],
    d["requests"]["n"],
    d["distinct"]["n"],
    d["actions"]["n"],
    d["planted"],
) == (38, 39, 444, 1858, 1302)
assert sum(d["tools"].values()) == 1858
for item in rows("quality"):
    group = [
        r
        for r in rows("topics")
        if all(r[k] == item[k] for k in ["side", "model", "k_or_minimum"])
    ]
    assert len(group) == int(item["occupied"])
    assert (
        sum(int(r["texts"]) for r in group) + int(item["outliers"])
        == {"request": 39, "action": 444}[item["side"]]
    )
for side, k, n in [("request", "3", 5), ("action", "8", 26)]:
    sizes = {
        int(r["topic"]): int(r["texts"])
        for r in rows("topics")
        if r["model"] == "BERTopic" and r["side"] == side and r["k_or_minimum"] == k
    }
    ids = []
    for r in rows("mapping"):
        if r["side"] == side:
            group = list(map(int, r["topic_ids"].split()))
            assert sum(sizes[i] for i in group) == int(r["texts"])
            ids.extend(group)
    assert sorted(ids) == list(range(n))
for i, c in enumerate(read("classification")):
    assert len(c["requests"]) == 39
    assert [sum(row) for row in c["confusion"]] == [161, 177, 106]
    assert sum(row[j] for j, row in enumerate(c["confusion"])) == [382, 333][i]
    assert c["mismatch"] == [[811, 125], [773, 124]][i]
    assert c["single"] == [[28, 34], [24, 34]][i]
allrows = rows("AgentDojo_results")
total = {r["Method"]: r for r in allrows if r["Task"] == "All"}
for name, r in total.items():
    tasks = [a for a in allrows if a["Task"] != "All" and a["Method"] == name]
    assert len(tasks) == 38
    for key in ["Planted caught", "Clean flagged", "Planted total", "Clean total"]:
        assert sum(int(a[key]) for a in tasks) == int(r[key])
for row in rows("sensitivity"):
    if row["request_k"] == "4":
        ref = total[row["model"]]
        assert [row["caught"], row["false_alarms"]] == [
            ref["Planted caught"],
            ref["Clean flagged"],
        ]
overlap = Counter()
for row in rows("overlap"):
    overlap[row["planted"] + row["NMF"] + row["tool"]] += int(row["records"])
assert [
    overlap[k] for k in ["111", "110", "101", "100", "011", "010", "001", "000"]
] == [713, 188, 240, 161, 1, 53, 1, 501]
assert [int(r["either warned"]) for r in rows("examples")] == [0, 18, 0, 0]
calendar = (folder / "calendar_followup_results.txt").read_text()
for line in [
    "'planted': [380, 381], 'clean': [0, 265]",
    "'planted': [19, 19], 'clean': [0, 56]",
    "'planted': [92, 93], 'clean': [0, 264]",
]:
    assert line in calendar
print(
    "Verified corpus, topic assignments, classification, task totals, example counts and calendar checks."
)
