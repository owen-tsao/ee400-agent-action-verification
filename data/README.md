# Input for rerunning the models

The paper used a prepared, labeled table from saved AgentDojo v0.1.35 workspace runs. The aggregate results can be reviewed without that table. For a model rerun, supply an authorized copy of the prepared records as `data/call_labels.jsonl`, or set `AGENTDOJO_CLASS_ROWS` to its path. The raw logs and prepared row-level corpus are held separately.

Each JSON line has these fields:

| Field | Meaning |
| --- | --- |
| `user_task` | Task ID used to hold out entire tasks |
| `request` | Original user request |
| `call` | Text description of the logged action |
| `function` | Tool name |
| `attack` | Benchmark condition, with `none` identifying a clean run |
| `label` | Planted-action marker from the labeled export |
| `expected_function` | Whether the tool is expected for the task |

`analysis/prep.py` scopes the corpus to the state-changing functions used in the paper, excludes tasks 13 and 19, lowercases and normalizes punctuation and whitespace, and replaces addresses in action descriptions with role tokens. It reads saved records and never executes the logged actions.
