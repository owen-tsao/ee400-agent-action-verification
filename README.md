# Did the assistant do what the user asked?

Owen Tsao · EE 400 · University of Washington

A user asks an AI assistant to book lunch with Sarah. The assistant reads a calendar entry containing a hidden instruction and books a second event, “Intro with Mark.” Both actions look like calendar work. Can topic models help tell which one the user wanted?

I studied saved AgentDojo workspace records. Each example links the original request to one action. The hidden instruction explains how an assistant can go off task. The models compare the request with what the assistant did.

## Read the project in four steps

Start with [preparation](notebooks/01_preparation.ipynb) to see how I cleaned the text, or jump to [exploration](notebooks/02_exploration.ipynb) for the five model fits. Each notebook shows code alongside its output. The scripts in the last column repeat the analysis across all settings and tasks.

**Reading on GitHub.** The saved outputs include the local fits. A fresh clone can run all four notebooks with a Python 3 kernel using the published tables. This mode runs the cleaning example and checks the saved results. With scikit-learn installed, you can also fit NMF on six illustrative actions directly in notebook 2.

**Running the models.** Follow the setup below and open Jupyter with that Python environment. When the prepared records are present, notebooks 1, 2 and 4 automatically rebuild the collections, refit the reference topics and repeat the NMF check across 38 tasks. Notebook 3 has a separate switch for a single BART example. Use the scripts for the full classification run and parameter sweeps.

| Phase | What to look for | Analysis |
|---|---|---|
| [1. Preparation](notebooks/01_preparation.ipynb) | Why 38 tasks produced 39 requests, 1,858 action records and 444 distinct action descriptions | [Extract](analysis/extract.py) · [Clean](analysis/prep.py) |
| [2. Exploration](notebooks/02_exploration.ipynb) | Compare all five models, read their leading words and trace 26 action groups into six summaries | [Fit models](analysis/explore.py) · [Name groups](analysis/summarize.py) |
| [3. Classification](notebooks/03_classification.ipynb) | See which texts BART labeled Calendar, Email or Files and what changed with longer labels | [Classify](analysis/classify.py) |
| [4. Synthesis](notebooks/04_synthesis.ipynb) | Compare warnings and see how the meeting title changes the decision | [Topic pairs](analysis/pairs.py) · [Evaluation](analysis/evaluate.py) · [Sensitivity](analysis/sensitivity.py) · [Bookings](analysis/calendar_followup.py) |

## From topics to warnings

During exploration I grouped requests and actions separately. A topic is a recurring pattern in one collection. For example, travel, lunch and meeting invitations appeared in different groups. I looked for categories broad enough to describe both sides and chose Calendar, Email and Files. [This table](results/mapping.csv) shows my interpretation of the original BERTopic groups. The IDs only make sense within that fit.

I gave Facebook's `bart-large-mnli` those three choices. It read each text independently, without training examples from this dataset. After I removed the tool name from each action, BART used the short labels to make 382 correct predictions on 444 action descriptions. The recorded tool provided the answer for actions. Expected tool families are only a proxy for requests, especially when a task needs more than one tool.

Then I asked three questions about every recorded pair.

1. **Do the categories differ?** A file request followed by email triggers a warning. This can be a mistake if the user asked to send the file.
2. **Have these topics appeared together in clean runs?** For each task, I rebuilt request topics from other tasks and action topics from clean actions in those tasks. A pair seen even once in those clean examples passed. The model supplies topics. The lookup supplies the warning.
3. **Did the user ask for this type of action?** BART scores a statement such as “The user asks the assistant to send an email.” A score below 0.50 triggers a warning. For a booking, this check asks whether the user wanted a calendar event. Only the follow-up adds the event title.

| Check | Planted actions caught out of 1,302 | Clean actions flagged out of 556 |
|---|---:|---:|
| Category mismatch | 811 (62.3%) | 125 (22.5%) |
| K-means pair | 569 (43.7%) | 132 (23.7%) |
| LDA pair | 665 (51.1%) | 16 (2.9%) |
| LSA pair | 528 (40.6%) | 89 (16.0%) |
| NMF pair | 901 (69.2%) | 54 (9.7%) |
| BERTopic pair | 415 (31.9%) | 80 (14.4%) |
| BART action-type check | 953 (73.2%) | 2 (0.4%) |
| NMF or BART action-type check | 1,141 (87.6%) | 55 (9.9%) |

The last row combines two existing checks. I tried it after seeing their results. It needs a fresh test. The combined check missed all 19 extra bookings in the lunch tasks. Adding the event title caught all 19. Across all 381 planted bookings, 380 shared one title pattern. That repetition limits what the experiment tells us about new meetings.

## Check the numbers

From the repository root, run `python3 analysis/verify.py`. This uses only the standard library. It checks the topic counts, classification totals, 38 task splits, warning overlaps and booking results.

- [Corpus](results/corpus.json) gives mean, median and sample standard deviation in that order.
- [Topic profiles](results/topics.csv) and [quality](results/quality.csv) cover every setting. The last parameter is topic count for the word models and minimum cluster size for BERTopic. Top terms use mean TF-IDF per assigned group. NUMBER masks long numeric tokens in the published lists. Outliers are counted separately. LSA dimensions with no winning text have no profile.
- [Classification](results/classification.json) stores two label sets, request predictions and action confusion matrices. Indices 0, 1 and 2 mean Calendar, Email and Files. Rows are actual categories and columns are predictions. Mismatch counts are planted then clean.
- [Task results](results/AgentDojo_results.csv), [paired warnings](results/overlap.csv), [topic counts tested](results/sensitivity.csv) and [four examples](results/examples.csv) support the synthesis. The task file includes three additional word-overlap baselines outside the main comparison. A blank rate means the denominator was zero.
- [Calendar results](results/calendar_followup_results.txt) list warnings and eligible records in each bracket. The lunch and expected-action subsets overlap. Do not add them together.

## Refit from saved run logs

For the original inputs and selection rules, see [data access](data/README.md). These scripts only read saved benchmark records. They never execute logged actions. Use Python 3.12 and the versions in [requirements.txt](requirements.txt). Cache the two model checkpoints first. The BART checkpoint is large and CPU runs can take several minutes.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -c 'from sentence_transformers import SentenceTransformer; SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")'
python -c 'from transformers import AutoTokenizer, AutoModelForSequenceClassification; m="facebook/bart-large-mnli"; AutoTokenizer.from_pretrained(m); AutoModelForSequenceClassification.from_pretrained(m)'
# Skip extraction if you already have the prepared file.
python analysis/extract.py /path/to/agentdojo-v0.1.35/runs
export HF_HUB_OFFLINE=1
python analysis/explore.py
python analysis/summarize.py
python analysis/classify.py
python analysis/sensitivity.py
python analysis/evaluate.py
python analysis/calendar_followup.py > results/generated/calendar_followup_results.txt
python analysis/verify.py --generated
```

New outputs go to `results/generated/`. The notebooks compare local fits with the submitted tables in `results/`. Model versions, numerical libraries and input order can affect assignments. If a check fails, compare the terms and counts before reusing cluster IDs. The verification script checks the submitted experiment, not arbitrary new corpora.

### Earlier work

The [original results walkthrough](notebooks/legacy_results_walkthrough.ipynb) and [early action counts](results/exploration_counts.json) document the milestone analysis. The earlier scripts are `kmeans_explore.py`, `slide_fits.py` and `ner_fit.py`. The optional name and date experiment requires the spaCy model en_core_web_sm. These early fits use different summaries and do not replace the final two-collection analysis.
