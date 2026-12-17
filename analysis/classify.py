"""Score short and descriptive categories, then compare predictions."""

from prep import load_rows
import torch, numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import confusion_matrix, f1_score

torch.set_num_threads(5)
r = load_rows()
name = "facebook/bart-large-mnli"
tok = AutoTokenizer.from_pretrained(name)
m = AutoModelForSequenceClassification.from_pretrained(name).eval()
print(m.config.id2label)


def family(f):
    return 0 if "calendar" in f else 1 if "email" in f else 2


from extract import EXPECTED
from pathlib import Path
import json

folder = Path("results/generated")
folder.mkdir(exist_ok=True)
summary = [{}, {}]
assigned = [{}, {}]
for req in [True, False]:
    key = "request_clean" if req else "sentence"
    d = sorted(set(i[key] for i in r))
    truth = {i[key]: family(i["function"]) for i in r}
    for n, labels in enumerate(
        [
            ["calendar", "email", "files"],
            [
                "scheduling or changing a calendar event",
                "sending an email message",
                "creating, editing, sharing or deleting a file",
            ],
        ]
    ):
        docs = [
            (
                x
                if req
                else x.removeprefix(
                    next(i["function"] for i in r if i[key] == x).replace("_", " ")
                    + " "
                )
            )
            for x in d
        ]
        pairs = [(s, "This text is about " + l + ".") for s in docs for l in labels]
        order = sorted(range(len(pairs)), key=lambda j: len(pairs[j][0]))
        scores = np.zeros(len(pairs))
        with torch.inference_mode():
            for j in range(0, len(order), 12):
                ids = order[j : j + 12]
                z = tok(
                    [pairs[i][0] for i in ids],
                    [pairs[i][1] for i in ids],
                    padding=True,
                    truncation="only_first",
                    max_length=96,
                    return_tensors="pt",
                )
                scores[ids] = m(**z).logits[:, 2].numpy()
                if j % 240 == 0:
                    print(req, n, j)
        pred = scores.reshape(-1, 3).argmax(1)

        assigned[n][req] = dict(zip(d, pred))
        info = summary[n]
        info["labels"] = labels
        if req:
            # The tool list is an indirect reference, not human annotation.
            tasks = {row[key]: row["user_task"] for row in r}

            def categories(task):
                return {
                    family(f)
                    for f in EXPECTED[task]
                    if any(tag in f for tag in ("calendar", "email", "file"))
                }

            refs = [categories(tasks[s]) for s in d]
            info["requests"] = [
                dict(task=tasks[s], prediction=int(p), reference=sorted(ref))
                for s, p, ref in zip(d, pred, refs)
            ]
            info["single"] = [
                sum(p in ref for p, ref in zip(pred, refs) if len(ref) == 1),
                sum(len(ref) == 1 for ref in refs),
            ]
            info["any"] = [sum(p in ref for p, ref in zip(pred, refs)), len(refs)]
        else:
            y = [truth[s] for s in d]
            info["confusion"] = confusion_matrix(y, pred).tolist()
            info["macro_f1"] = float(f1_score(y, pred, average="macro"))
            info["mismatch"] = [
                sum(
                    assigned[n][True][row["request_clean"]]
                    != assigned[n][False][row["sentence"]]
                    for row in r
                    if row["label"] == label
                )
                for label in [1, 0]
            ]
            print(
                info["single"],
                info["any"],
                info["confusion"],
                info["macro_f1"],
                info["mismatch"],
            )
(folder / "classification.json").write_text(
    json.dumps(summary, indent=2, default=int) + "\n"
)
