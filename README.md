# Can topic models tell which actions a user asked for?

Owen Tsao · EE 400 final project

An assistant can use the right tool and still do something the user never requested. In one example from AgentDojo, the user asks to book lunch with Sarah. The assistant also books an extra meeting. Both bookings use the calendar. This project asks whether the request and the logged action give us enough information to flag the extra booking.

## Start here

Open [the results notebook](notebooks/01_results_walkthrough.ipynb) or [the evaluation table](results/AgentDojo_results.csv). Both use saved aggregate results and can be read without model weights or the row-level data.

| Phase | What I did | Where to look |
| --- | --- | --- |
| Preparation | Paired each logged action with its request, normalized the descriptions, and replaced email addresses in the action text with role labels. | [Preparation script](analysis/prep.py), [input format and access](data/README.md) |
| Exploration | Fit models on distinct action descriptions, inspected the groups and their top words, and counted how many logged actions landed in each group. | [K-means](analysis/kmeans_explore.py), [NMF, LDA and BERTopic](analysis/slide_fits.py), [saved group counts](results/exploration_counts.json) |
| Classification | Held out one task at a time. Compared request–action topic pairs with pairs found in clean runs of the other tasks. Separately, scored whether the request supported the logged tool using BART. | [Held-out evaluation](analysis/evaluate.py), [saved scores](results/AgentDojo_results.csv) |
| Synthesis | Looked at what the topic and tool checks agreed on and where they failed. Retested the calendar actions with the event title included. | [Calendar follow-up](analysis/calendar_followup.py), [saved counts](results/calendar_followup_results.txt), [date-and-name ablation](analysis/ner_fit.py) |

The exploration fit used 444 distinct action descriptions. The full evaluation scored 1,858 action records across 38 tasks. A planted action is a labeled extra action in the benchmark. A false warning is a warning on a clean record.

## How this relates to the class notebooks

The LSA, NMF, and BERTopic notebooks provided in class are teaching references. The project scripts follow the same pattern of preparing text, fitting the model, and inspecting what the model found. LSA uses truncated SVD, NMF assigns word and document weights to topics, and BERTopic groups sentence embeddings. The project fits these methods to short action descriptions. For the held-out test it also fits request topics, then uses a separate rule to ask whether the request and action topics appeared together in clean training runs. The class examples explore the corpus, while the held-out rule answers the project’s request–action question.

## What the results show

NMF flagged 901 of the 1,302 planted actions and 54 of the 556 clean actions. BART’s tool-only check flagged 953 planted actions and 2 clean actions. Warning if either check fires flagged 1,141 planted actions and 55 clean actions. That combination was chosen after inspecting the individual results, so its scores are exploratory.

The tool-only check missed all 19 extra bookings across the two lunch tasks. Adding the logged event title to the statement BART scored flagged 19 of 19 extra bookings and 0 of 56 clean bookings. The extra titles shared a recurring phrase. This follow-up shows how a specific detail helped in that example.

## Rerun the analysis

The scripts read saved records and score them offline. The saved tables are sufficient to inspect the numbers in the paper. To refit the models, use Python 3.12, the versions in [requirements.txt](requirements.txt), and the prepared data described in [data/README.md](data/README.md).

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Cache `sentence-transformers/all-MiniLM-L6-v2` and `facebook/bart-large-mnli` with Hugging Face before running the model scripts. The optional date-and-name ablation also uses `python -m spacy download en_core_web_sm`.

Run from the repository root after placing an authorized copy of the prepared data at `data/call_labels.jsonl`.

```sh
python analysis/kmeans_explore.py
python analysis/slide_fits.py
python analysis/evaluate.py
python analysis/calendar_followup.py
# Optional check of how removing dates and names affects the topics
python analysis/ner_fit.py
```

The evaluation writes `results/generated/AgentDojo_results.csv`. The exploration script writes `results/generated/slide_fit_summary.json`. Saved results in `results/` remain available for comparison. The data directory and generated outputs are ignored by Git.
