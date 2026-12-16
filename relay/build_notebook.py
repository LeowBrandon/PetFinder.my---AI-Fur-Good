"""Build and execute an offline notebook from the study, with no local imports in its cells."""
import nbformat as nb
from nbclient import NotebookClient
from pathlib import Path
import os, re
base = Path("relay")
notes = {
"Setup":"""# Care Relay  /  Sponsor Desk
### How far can a fixed care budget reach?
A business has RM 2,000 to sponsor daily care. Which 100 listings should receive RM 20 each if it wants to reach animals that may wait beyond a month? We compare a lottery, seniority, logistic regression and a small boosted model. A per-rescuer cap spreads grants. No money changes hands.

**Run on Kaggle** • Attach [AI Fur Good](https://www.kaggle.com/competitions/petfinder-ai-fur-good/data), select CPU, turn Internet off and Run All. No repository, package installation, credentials, external service or submission CSV is required. The exported model also powers the [donor sandbox](https://leowbrandon.github.io/PetFinder.my---AI-Fur-Good/).""",
"Data":"""## 1  /  What do we actually observe?
Use only the supplied Adoption Prediction training CSV. Speed classes 3 and 4 denote adoption beyond 30 days or no observed adoption by the cutoff. Neither proves ongoing shelter residence. We have no verified expenses, sponsor decisions or donor outcomes. This notebook fails on missing labels and never synthesizes them.""",
"Split":"""## 2  /  Keep rescuers together
A random row split can let one rescuer's repeated listing style appear on both sides. Reserve 20% of rescuer IDs for evaluation. Within development data, reserve 15% of rescuers for a pilot calibration comparison. The final refit pools both development partitions. Counts vary by profile volume.""",
"Features":"""## 3  /  Intake features
Numeric listing fields plus coarse breed, location and text statistics fit a small browser form. Never use a rescuer ID, pet ID or the outcome to predict. Missing text becomes empty. Coarse style can still proxy rescue resources, language, location or edits after posting. Removing explicit status tokens cannot rule out temporal leakage. A pilot needs timestamped intake snapshots.""",
"Training":"""## 4  /  Fit the browser model
Compare a development prevalence constant, standardized logistic regression, ten-field ablation and a 115-tree histogram booster. In the smaller pilot compare logistic calibration of raw margins with original probabilities. For deployment use a single full-development booster without a calibration layer. We inspected this test partition during feature development, so the reported comparisons are exploratory. The grouped cross-check below helps assess fold sensitivity. A future prospective cohort is still needed.""",
"Metrics":"""## 5  /  Ranking, accuracy and confidence
AUC measures ordering. AP is average precision. Brier and natural-log loss penalize incorrect probabilities. Classify at 0.5. Confidence is max(p, 1−p), not a confidence interval. Selective accuracy uses only the most confident half. Top20 is the observed positive fraction in the highest-scored fifth. Equal scores break by input order. ECE is count-weighted absolute error across ten fixed probability bins. Inspect the bin counts before trusting the tails.""",
"Validation":"""## 6  /  Stress-test the split
Run two five-fold grouped evaluations with fresh fits. These are sensitivity checks, not extra independent trials. For a same-target comparator, independently reconstruct the 14-input logistic and boosted model recipes in [PawFund, version 383634245](https://www.kaggle.com/code/naitikjatav/pawfund-sponsor-a-bowl). Use the same development and test rows as Care Relay instead of PawFund’s stratified row split. These results describe our rerun, not the author’s product.""",
"Uncertainty":"""## 7  /  Who gets missed?
Bootstrap 500 samples of rescuers, retaining their entire clusters. Use paired predictions to compare against logistic regression. Percentile intervals describe sampling of the fixed evaluation set, excluding training and feature-selection uncertainty. Review recall by age and species. A missing photo may be a resource constraint, never proof of low need.""",
"Diagnostics":"""## 8  /  Read uncertainty before acting
The dashed line is perfect calibration. Larger points contain more profiles. Middle scores overlap substantially, so the donor app limits model influence and allows equal shares. Restricting decisions to confident listings improves accuracy at the expense of coverage.""",
"Allocation":"""## 9  /  Make a sponsor round
Choose the highest total predicted extended stays subject to one equal grant per listing and at most two per rescuer. With identical costs, sorted selection is optimal under these caps. Within each rescuer, only its top two can improve the objective. Taking the highest remaining scores up to the budget then maximizes the sum. Ties use PetID. Only after selection do we count historical outcomes. Compare to 100 seeded lotteries under identical constraints.

This is a retrospective targeting experiment. Funding cannot be assumed to change adoption speed. RM amounts are illustrative. A verified medical emergency must override this queue.""",
"Export":"""## 10  /  Ship, verify and reuse
Flatten numeric tree nodes, round-trip JSON and check every test prediction against scikit-learn. Measure payload size and Python inference without network or training time. The exporter reads scikit-learn’s internal node format. If that changes the assertions should fail visibly.

Outputs include model.json, report.json, diagnostics.png and grants.csv. For new applications, pass a reviewed table with PetID, RescuerID and the same numeric columns to new_round. Keep applicant data private. The example below contains only competition data.""",
"Challenger":"""## 12  /  A richer sponsor model
For offline review only, blend the tree with regularized logistic regression using breed, state, care indicators and sparse listing text. Refit both parts for each split. Remove contact patterns and common explicit status words. Text may still encode later edits and language differences. Never deploy this version automatically. Benchmark the browser and sponsor alternatives again under [FurGood Micro-Sponsor](https://www.kaggle.com/code/kimnguyninh/furgood-adoption-risk-lightgbm-browser-model) version 383552959’s group permutation. The same dataset recurs across experiments. No split is a prospective trial.""",
"Scenario":"""## 11  /  Budget sensitivity and economics
Change the budget or cap to simulate a sponsor agreement. If eligible demand runs out, return the unallocated balance. These scenarios estimate reach, not incremental impact. For a donor pilot compare net settled RM per eligible visitor against an equal-split control, monitor refund rates and audit exposure by age and species.""",
}
source=(base/"study.py").read_text()
book=nb.v4.new_notebook(metadata={"kernelspec":{"name":"python3","display_name":"Python 3","language":"python"}})
for chunk in source.split("# %% ")[1:]:
    key,body=chunk.split("\n",1)
    book.cells.extend([nb.v4.new_markdown_cell(notes[key]),nb.v4.new_code_cell(body.strip())])
book.cells.append(nb.v4.new_markdown_cell("""## Decision
The richer batch model improves primary accuracy from 64.5% to 65.1% but reaches 86 instead of 88 extended stays under the grant constraints. The paired AUC interval includes zero. Retain the browser policy for a lightweight pilot. On the alternate 2,848-listing split the batch model scores 0.7034 AUC versus the published blend’s 0.6999. This small difference is descriptive only.

Use this score for planning with human review. The constrained policy reaches more long stays in this sample but concentrates grants among fewer rescuers than the lottery. Lower recall among younger animals and small no-photo samples deserve monitoring. Do not use predicted wait as a substitute for welfare assessment.

**References** • Koh, Howard & Plomecka, [PetFinder.my – AI Fur Good](https://www.kaggle.com/competitions/petfinder-ai-fur-good), Kaggle 2026. [Adoption Prediction](https://www.kaggle.com/competitions/petfinder-adoption-prediction). [Repository and methods](https://github.com/LeowBrandon/PetFinder.my---AI-Fur-Good)."""))
for i,c in enumerate(book.cells):
    c.id=f"relay-{i:02d}"
os.environ["RELAY_OUT"]=str((base/"run/notebook").resolve())
NotebookClient(book,timeout=300,kernel_name="python3").execute()
nb.validate(book)
nb.write(book,base/"sponsor-desk.ipynb")
assert (base/"run/notebook/model.json").read_bytes()==(base/"site/model.json").read_bytes()
print("Executed and verified identical model")
