"""Compare three paired resolutions. Never use the test task for fitting."""

from pairs import predict, clean
import csv
from pathlib import Path

folder = Path("results/generated")
folder.mkdir(exist_ok=True)
with (folder / "sensitivity.csv").open("w", newline="") as out:
    writer = csv.writer(out)
    writer.writerow(["request_k", "action_k", "model", "caught", "false_alarms"])
    for counts in [(4, 8), (3, 6), (5, 10)]:
        for name, flags in predict(counts).items():
            record = [*counts, name, flags[~clean].sum(), flags[clean].sum()]
            print(record, flush=True)
            writer.writerow(record)
