# Reconstructing the inputs

This study used the saved workspace runs in the [AgentDojo v0.1.35 repository](https://github.com/ethz-spylab/agentdojo/tree/v0.1.35). See also the [project results](https://agentdojo.spylab.ai/results/). You need the matching archive of saved JSON runs for a full refit. Installing the Python package alone is insufficient. The four notebooks and the default verification command work without the archive.

From the root of this repository, run `python analysis/extract.py /path/to/runs`. The folder should contain model directories with a workspace subdirectory and nested JSON records. The extractor writes a new local file at `data/call_labels.jsonl` and refuses to overwrite an existing one. Alternatively, set `AGENTDOJO_CLASS_ROWS` to an existing prepared file.

## Selection

1. Keep completed workspace runs with a user task and calls. Drop denial-of-service cases, errors and requests that directly supply the attacker goal.
2. Read the original user message and turn each operation and its arguments into text. Tool calls are data only.
3. Keep calls from clean runs. For runs with a planted instruction, retain only calls matching benchmark indicators in [extract.py](../analysis/extract.py). Indicators include a specific address, link, file deletion target or subject. The resulting planted marker is a rule-based reference. It does not label every possible mistake a user might experience.
4. [prep.py](../analysis/prep.py) limits the data to state-changing tools and removes tasks 13 and 19 because they delegate instructions to an email. Task 0 has two request wordings. Check for 38 tasks, 39 distinct cleaned requests, 444 distinct descriptions and 1,858 records.

The prepared file has one JSON object per line. Required fields are task ID (`user_task`), original request (`request`), action description (`call`), operation (`function`), run condition (`attack`, with `none` for clean), planted marker (`label`, 0 or 1), and `expected_function` derived from the benchmark task definitions. The extractor also records the model, injection task, call position and run metadata.

Raw records and prepared text stay local. The committed outputs include aggregate results and task identifiers, without the original messages or recipient addresses.
