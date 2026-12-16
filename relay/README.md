# Sponsor Desk · reproducible grant allocation

[Executed notebook](sponsor-desk.ipynb) · [Browser demo](https://leowbrandon.github.io/PetFinder.my---AI-Fur-Good/) · [Peer register](PEERS.md) · [Submission materials](submission/) · [Full evaluation](../README.md)

## What the notebook does

A sponsor with RM 2,000 can cover 100 RM 20 grants. A strict maximum of two listings per rescuer distributes support. The notebook scores the applications, exports the shortlist and tests how often selected cases actually had longer waits. The **sponsor batch** model is an independent scoring option for richer shelter records. The **browser** model is the default for the lightweight donor app and the main grant policy. Neither model predicts a person's likelihood of paying.

![Sponsor experiment](evidence/sponsor.png)

### Run on Kaggle

1. Create a Python notebook from the [competition](https://www.kaggle.com/competitions/petfinder-ai-fur-good/code) and import [sponsor-desk.ipynb](sponsor-desk.ipynb). Add **PetFinder.my – AI Fur Good** data. Use CPU and turn off Internet. All code needed is inside the notebook.
2. Run all 13 code cells. The loader finds the adoption training CSV by its AdoptionSpeed column, avoiding the similarly named Pawpularity table. It also handles an archive containing the training CSV. It asserts 14,993 unique labeled profiles. In a clean Kaggle session no environment variables or GitHub clone are needed.
3. Check the rescuer intersection assertions, metrics, plots, budget invariants, exported model round trip and alternative split. Inspect files in /kaggle/working. The committed version ran locally on the supplied data using a fresh Jupyter kernel. A Kaggle-hosted run and publication remain necessary.
4. Save a public Run All version and attach it to the [Writeup](submission/README.md). This is a judged hackathon. A predictions CSV alone cannot be submitted to satisfy the requirements.

### Run locally

Follow the [root setup](../README.md#reproduce). Run commands from repository root. The training script accepts the path in ADOPTION_CSV or combines the six Git LFS volumes in order into a temporary file. Allow at least 3.2 GB of additional writable temporary space for the archive. It reads only CSV data. [study.py](study.py) is the source for the executable cells. [build_notebook.py](build_notebook.py) adds explanatory Markdown, runs a kernel, validates the file and compares the model bytes against the site export.

| Command | Result |
|---|---|
| `python relay/study.py` | Study and both grant lists under relay/run |
| `python -m relay.compare` | Same study plus frozen PawPulse comparison, app model, report and local parity vectors |
| `node relay/test.js` | JS numeric parity, a feature fixture, allocation checks and timing JSON |
| `python relay/build_notebook.py` | Executed notebook plus relay/run/notebook outputs |
| `python relay/capture.py` | App tests and screenshots against the running local preview |
| `python relay/proof.py` | Selected notebook output tables and charts rendered with test data in Chromium |
| `python relay/walkthrough.py` | Captioned 1080p walkthrough and cover from the evidence images |

Use OMP_NUM_THREADS=1 for repeatable timing. The local dependency pins reflect the tested stack. Scikit-learn's node representation is private. A change in package version can affect splits, predictions and exporter compatibility. A regenerated model should pass parity tests before release.

## Reading the analysis

| Experiment | Why it is included | Interpretation |
|---|---|---|
| Pilot calibration | Fit a sigmoid on separate rescuers | The pilot's discrimination stays fixed while ECE rises. Extra calibration did not earn its complexity here. |
| Ten-field ablation | Remove listing context and media counts | AUC drops from 0.6913 to 0.6730 on the primary development refit. This does not identify causal effects. |
| Rank and threshold tests | Evaluate which cases are seen first and what errors a cutoff makes | AUC, AP and precision in the top fifth address ordering. A 0.5 decision also yields accuracy, balanced accuracy, precision, recall and F1. |
| Confidence | Test the score attached to the more likely class | Browser mean confidence 64.00%, full accuracy 64.49%, most confident half 71.54%. Reliability bins expose errors hidden by averages. |
| Cluster bootstrap | Reweight entire rescuers rather than independent pets | 500 paired draws. The browser advantage over full-feature logistic regression is +0.0409 to +0.0825 AUC on the fixed split. |
| Offline text blend | Add breed categories and sparse text features | Primary accuracy 65.13%, mean confidence 64.17%, most confident half 72.35%. Top-fifth precision 74.07%. AUC improvement over the browser is uncertain. |
| Policy replay | Enforce the same grant cost and per-rescuer cap | Browser 88 extended stays versus batch 86, PawPulse 67 and lottery 48.71. These are retrospective counts. |
| Transfer checks | Repeat with another public split and two fold designs | Batch AUC 0.7034 for the Micro-Sponsor split, 0.6954 mean for stratified grouped folds and 0.6960 mean for grouped folds. See the [comparison register](PEERS.md) for limitations. |

![Confidence, ranking metrics and score distributions](evidence/confidence.png)

The offline route blends 60% histogram boosting with 40% regularized logistic probabilities. One-hot categories include breed codes and region. TF-IDF uses unigrams and bigrams with a vocabulary capped at 12,000. The vocabulary and category encoder are learned anew on each training partition. Common outcome terms and contact patterns are filtered, but free text may still contain later edits, demographic proxies and personal information. Avoid shipping the learned vocabulary. This model takes longer to fit and is kept out of the static site.

The browser model is trained on 30 numeric inputs. [engine.js](site/engine.js) converts form values in export order. Its name, story and region logic matches the notebook's high-level transformations. Validation of the exported scorer uses prepared feature vectors. The separate JS feature fixture is a spot check, not exhaustive raw-text equivalence. Description length can change if the input source normalizes whitespace differently.

## Reuse and outputs

* **grants.csv** contains PetID, browser score and whole RM amounts. **sponsor-alternative.csv** records the second shortlist. These are experimental planning files and confer no payment authorization.
* **model.json** is the browser scoring artifact. **report.json** contains splits, fold metrics, slices, bins, confusion matrix, confidence intervals, runtime and policy results. **sponsor.json** contains the offline metrics. **diagnostics.png** holds the calibration, overlap and confidence curves.
* To try new cases, call `new_round(batch, budget=2000)` after the export cell. Supply unique PetID, verified RescuerID and all 30 numeric fields in `bundle["fields"]` using the transformations in the features cell. Use the example table as a schema reference. Alternatively point RELAY_BATCH to a reviewed CSV. Use synthetic inputs for public runs. Missing identifiers, duplicate listings and nonfinite features cause validation failures. For different costs and caps call `grants(scored, budget=2000, unit=20, cap=2)`. Record unspent funds when the budget cannot buy a full grant or eligible cases run out.
* For the richer alternative, the notebook refits and scores the historical cohorts. A new raw-data cohort requires applying the same text cleanup, age buckets, fee buckets, photo buckets and training-fitted encoders. The browser model powers the ready-to-use new-round function.

![Measured export efficiency](evidence/performance.png)

## Deployment

The [Pages site](https://leowbrandon.github.io/PetFinder.my---AI-Fur-Good/) serves a dedicated gh-pages branch with only the static files. After reviewing and committing site changes, maintainers can publish a fast-forward snapshot with the following commands from the project root. Confirm the branch still contains just the demo assets before updating. No credentials belong in the static directory.

```bash
git fetch origin gh-pages
parent=$(git rev-parse FETCH_HEAD)
tree=$(git rev-parse HEAD:relay/site)
commit=$(git commit-tree "$tree" -p "$parent" -m "Refresh Care Relay demo")
git push origin "$commit":refs/heads/gh-pages
```

Verify the landing page, JSON model checksum, fresh intake and simulated confirmation after the build finishes. Keep the project and demo accessible through judging.
