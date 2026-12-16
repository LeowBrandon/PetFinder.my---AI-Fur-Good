# Care Relay · PetFinder.my AI Fur Good

[**Try the fundraiser**](https://leowbrandon.github.io/PetFinder.my---AI-Fur-Good/) · [**Open Sponsor Desk**](relay/sponsor-desk.ipynb) · [Walkthrough video](relay/submission/walkthrough.mp4) · [Kaggle submission kit](relay/submission/) · [30-notebook comparison](relay/PEERS.md)

Care Relay lets a donor cover several pets’ daily expenses with one simulated gift. An independent sponsor can also fund a fixed number of care grants across multiple rescuers. Both tools use recorded adoption outcomes to estimate which listings may wait over 30 days. The decision concerns **how to share a limited budget**. The model cannot infer medical urgency, verified costs or willingness to donate.

![Care Relay gift planner with three rescue cases, an RM 60 gift and an RM 60 sponsor match](relay/evidence/gift.png)

## What improved

On 2,684 labeled profiles from 1,119 rescuers held out together, the browser model improved ROC AUC by **0.0690** and accuracy by **10.32 percentage points** over the prior repository model. With RM 2,000 in simulated equal grants, it reached **88 historical long stays** versus **67** for the prior model. This narrower priority also reduced the number of distinct rescuers reached from 93 to 83. None of these measurements establishes increased donations.

| Deliverable | Who uses it | Decision and evidence |
|---|---|---|
| [Care Relay web app](relay/site/) | Donor or rescuer | Score a fresh listing locally, compare weighted and equal splits, simulate a capped match, inspect per-rescue receipts and costs |
| [Sponsor Desk notebook](relay/sponsor-desk.ipynb) | Shelter analyst or sponsor | Train and validate the web model, compare a richer offline text ensemble, optimize an equal-grant round and export a shortlist |
| [Previous PawPulse project](PAWPULSE.md) | Maintainers | Original app, training pipeline, model and notebook remain available. Its original README is archived with a benchmark qualification. |

### Try a complete case

1. Open [Add a rescue](https://leowbrandon.github.io/PetFinder.my---AI-Fur-Good/#intake). Use a fictional name, rescue and expense, enter a goal and age, and check the defaults under **Listing details**. The form accepts a new story and exposes coat, care, location, photo and fee inputs. Click **Estimate & add to gift**.
2. Select the stay estimate on the new card. If the predicted probability is 40%, the more likely class is a shorter wait with 60% confidence. A near-50% estimate gives little basis for choosing between outcomes.
3. On **Give**, include or exclude cases, change the amount, and compare **Care weighted** with **Equal**. A purple bar shows existing coverage and green shows the proposed combined contribution. Review exact amounts before confirmation.
4. Confirm a simulated gift. Check the sponsor balance, care gaps and **Receipts**. Reset there or reload the page to clear the session. No account, real card, transfer or persistent balance exists.
5. In the [Impact lab](https://leowbrandon.github.io/PetFinder.my---AI-Fur-Good/#lab), change donor conversion to stress-test the operating assumptions.

| Fresh intake | Explanation on a new case |
|---|---|
| ![Intake](relay/evidence/intake.png) | ![Milo estimate](relay/evidence/estimate.png) |
| **Review** | **Receipt** |
| ![Review by recipient](relay/evidence/review.png) | ![Receipt](relay/evidence/receipt.png) |

[Full mobile capture at 390 px](relay/evidence/mobile.png)

## How the two decisions work

### Donor shares

The app assigns each selected, unfunded case weight 1 for equal sharing or 1 + predicted probability for care weighting. The ratio between any two weights is bounded by two. For each whole RM, [the allocator](relay/site/engine.js) chooses the smallest current contribution divided by weight, skips full goals and breaks ties by intake order. With enough ringgit each selected case receives at least one. Very small gifts can skip some cases. The review lists funded cases only.

The gift must be RM 1–500, a whole number and within combined outstanding needs. The simulated match is the minimum of gift, remaining sponsor pool and remaining care gaps after the gift. A session starts with RM 300 for matching. The planner runs at most 800 unit assignments over at most 12 cases. It rejects invalid or duplicate names, blocks overspending and guards against reconfirming the same review. All changes live in browser memory. Anyone can reset or modify them.

### Sponsor grants

[Sponsor Desk](relay/README.md) asks a different question. How many cases with recorded long waits can a sponsor reach under a fixed budget and a per-rescuer ceiling? RM 2,000 covers 100 equal RM 20 slots. The algorithm ranks eligible profiles, keeps the highest two per rescuer and takes the top 100 left. Each listing gets at most one grant. This maximizes total predicted long stays under those exact constraints. A lower-ranked application from the same rescuer can always be replaced by a higher-ranked eligible one at identical cost. For unequal costs this argument would fail.

| Selection rule | Historical long stays among 100 | Distinct rescuers |
|---|---:|---:|
| Random, mean of 100 seeded rounds | 48.71 | 88.33 |
| Oldest first | 58 | 92 |
| Previous PawPulse export | 67 | 93 |
| Standardized logistic regression | 74 | 91 |
| Sponsor Desk offline ensemble | 86 | 86 |
| **Care Relay browser score** | **88** | **83** |

The browser score gained 21 long-stay cases over PawPulse at identical cost. It also reached fewer rescuers. Change the cap to one in the notebook to prioritize breadth. The scoring comparison uses the same real outcome for every policy. Training data contains no verified payment log, so there is no causal revenue estimate.

![Executed grant comparisons and offline model audit](relay/evidence/sponsor.png)

## Quality and confidence

### Data and evaluation design

Source credit goes to Andy Koh, Addison Howard and Martyna Plomecka, [PetFinder.my – AI Fur Good](https://www.kaggle.com/competitions/petfinder-ai-fur-good), Kaggle 2026. The [competition data](https://www.kaggle.com/competitions/petfinder-ai-fur-good/data) include the earlier [Adoption Prediction](https://www.kaggle.com/competitions/petfinder-adoption-prediction) training CSV. The repository copy is in [six Git LFS parts](source%20data/). The notebook reads the 14,993 labeled rows, including 7,456 with AdoptionSpeed 3 or 4. It requires valid labels. It uses no live PetFinder.my requests, photo-quality targets, synthetic adoption labels or inferred donor histories.

We group by RescuerID because shared listing style or repeated animals can leak across row splits. Seed 179593 reserves 1,119 of 5,595 rescuers for testing. A pilot fits 10,293 rows and tests a logistic calibration layer learned on 2,016 separate rows. The raw pilot and calibrated pilot have the same ordering. Calibration worsened test ECE from 0.0174 to 0.0344. The shipped model refits a single booster on all 12,309 development rows. Only the pilot uses the inner calibration partition separately.

We examined the primary split while developing alternative feature sets and the calibration strategy. Its results are exploratory. No evaluation labels enter model fitting, and the independent group checks refit from scratch within each fold. Reusing one dataset across checks cannot replace a future intake cohort. No profile timestamps establish that every field predates adoption.

### Same test rows, same binary target

| Model | ROC AUC ↑ | Average precision ↑ | Accuracy ↑ | Brier ↓ | ECE ↓ |
|---|---:|---:|---:|---:|---:|
| Frozen PawPulse | 0.6223 | 0.5891 | 54.17% | 0.3078 | 0.2558 |
| Logistic, full browser features | 0.6302 | 0.6100 | 58.79% | 0.2366 | 0.0126 |
| Booster, first ten fields | 0.6730 | 0.6591 | 62.11% | 0.2273 | 0.0263 |
| PawFund logistic recipe | 0.6289 | 0.5969 | 59.28% | 0.2378 | 0.0309 |
| PawFund boosted recipe | 0.6754 | 0.6497 | 63.30% | 0.2268 | 0.0135 |
| **Care Relay** | **0.6913** | **0.6861** | **64.49%** | **0.2216** | **0.0181** |
| **Sponsor Desk ensemble** | **0.6940** | **0.6777** | **65.13%** | **0.2214** | **0.0204** |

[Full browser and baseline results](relay/site/report.json) · [Sponsor results](relay/evidence/sponsor.json) · [Comparison harness](relay/compare.py)

**Why the old headline differs.** At [670cf79](https://github.com/LeowBrandon/PetFinder.my---AI-Fur-Good/tree/670cf79), the [saved benchmark](benchmarks/benchmark_results.json) references a 3,972-profile file without AdoptionSpeed. The [loader](ml_engine/dataset.py) generates outcomes for unlabeled rows. Its original 0.8464 AUC answers a different question. We instead load the frozen PawPulse bundle and call its existing urgency predictor on each identical held-out CSV record with the label removed. Its optional visual and shelter fields take the engine defaults. Neither its source PetIDs nor its rescuers overlap the labeled data. This measures transfer of the shipped model to fresh tabular inputs. It does not isolate architecture from training data or compare every earlier feature.

**Why the new model helps.** Thirty inputs include basic care indicators, listing counts, fee, breed grouping, location and description statistics. Boosting can model nonlinear interactions missed by a linear fit. The ten-field ablation loses 0.0183 AUC versus the full browser model. This measures the combined feature block, without claiming that changing a field causes adoptions. The offline challenger blends the booster with sparse text and categorical logistic regression. Its slight primary AUC lead has a paired 95% cluster interval spanning zero, roughly −0.0069 to +0.0127. For the app, the smaller model also retained higher average precision.

**How reliable are the scores?** Across 500 paired rescuer bootstrap draws the browser AUC interval is 0.6623–0.7247. The difference from PawPulse is +0.0461 to +0.0953. These intervals condition on fitted models. Mean predicted-class confidence is 64.00%. Accuracy on the most confident half is 71.54%. Brier is mean squared probability error. ECE weights the gaps between predicted and observed rates in ten equal-width bins. The lower ECE of the logistic and PawFund models is a real tradeoff.

**Where it fails.** At 0.5, Care Relay records 974 true negatives, 404 false positives, 549 false negatives and 757 true positives. Recall is 58.0% overall, 48.1% under one year and 81.2% at or above one year. The no-photo slice contains only 65 listings. Never let a short predicted stay override a veterinary emergency. The product limits weighting, allows equal shares and shows all selected cases. Before deployment, audit exposure and calibration by region, language, age, species and resource access.

![Executed notebook metrics and calibration diagrams](relay/evidence/confidence.png)

## What the Kaggle comparisons support

The [comparison register](relay/PEERS.md) identifies all 30 public notebooks returned in the reviewed Code snapshot, by version. Their tasks include 100-day classifications, ordinal prediction, image retrieval and donor simulations. The competition uses a judged product rubric. There is no common ranking of accuracy, efficiency and fundraising outcomes.

* On identical grouped rows, both new models beat our reconstruction of PawFund's logistic and histogram boosting recipes on AUC, accuracy and Brier. The boosted recipe has better ECE.
* On the Micro-Sponsor permutation, the notebook ensemble achieved **0.7034 AUC** and **0.2180 Brier** versus the author's published blended result of 0.6999 and 0.2224. The browser refit reached 0.6905 AUC. These are descriptive comparisons with public outputs.
* Under five-fold StratifiedGroupKFold, the ensemble averaged 0.6954 AUC versus FurGood ML's published 0.6903. Differences of this size need replication. We did not run competitors' applications, measure their costs on identical hardware or test their donations.

## Performance and cost

![Live Impact lab showing historical and simulated metrics](relay/evidence/lab.png)

The static app runs 115 shallow numeric trees with a single JSON artifact, 54,915 bytes raw or 20,694 bytes under local gzip compression. Its SHA-256 starts with `4a0df8dc6cc44531`. The exported probabilities matched scikit-learn and JavaScript within 1e-12 for every held-out feature vector. A separate fixture exercises text and Unicode feature conversion.

On Node 24.22.3, Linux, Intel Xeon Platinum 8573C, 30 timed batches after five warm-ups yielded **0.0115 ms median** and **0.0144 ms p95** per profile using batch-average times. That is about 86,930 scores/s at the median. This is a scoring microbenchmark on prepared rows, excluding network, form processing, rendering and cold start. It is not a mobile response-time guarantee. The legacy app also has a client export. We make no claim about its latency based on these timings.

![Runtime evidence and parity tests](relay/evidence/performance.png)

For 1,000 monthly users, RM 50 per gift, 3% processing, RM 20 hosting and monitoring allowance, RM 0 metered inference and no sponsor income, the monthly scenario is as follows.

| Conversion | Gifts | Gross | After processing and hosting |
|---|---:|---:|---:|
| 0% | 0 | RM 0 | −RM 20 |
| 1% | 10 | RM 500 | RM 465 |
| 3% | 30 | RM 1,500 | RM 1,435 |
| 5% | 50 | RM 2,500 | RM 2,405 |

The demonstration uses free GitHub Pages hosting. The reserve is a planning assumption. These scenarios exclude labor, refunds, regulatory compliance, fixed payment fees and production settlement services. Actual rates require a local provider quote. A real deployment needs a payment-capable host, verified beneficiaries, prefunded matching, signed webhooks, transactional reservations, rate limits, duplicate checks and an auditable payout ledger. The browser must never authorize payouts. The [Writeup](relay/submission/WRITEUP.md) describes the proposed flow and a randomized pilot measuring net settled RM per eligible visitor.

## Reproduce

The [static site](relay/site/) is self-contained. No dataset or Python ML dependencies are needed for the demo. Skip large files when cloning for web work.

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/LeowBrandon/PetFinder.my---AI-Fur-Good.git
cd PetFinder.my---AI-Fur-Good
python -m http.server 3100 --bind 127.0.0.1 --directory relay/site
```

Visit http://127.0.0.1:3100/. For training, use Python 3.12, Node 24 and the [notebook guide](relay/README.md). Run from repository root in another terminal.

```bash
python -m pip install -r relay/requirements.txt
git lfs pull --include="source data/*"
OMP_NUM_THREADS=1 python -m relay.compare
node relay/test.js
OMP_NUM_THREADS=1 python relay/build_notebook.py
python relay/capture.py
python relay/proof.py
python relay/walkthrough.py
```

Alternatively set `ADOPTION_CSV` to the official extracted adoption train/train.csv in place of pulling the LFS parts. The study never extracts the photo collection. Browser screenshots require local Chromium at /usr/bin/chromium. The video builder also needs FFmpeg with libx264. The tests cover 1,728 allocation cases, the parity set, intake, selection, checkout, receipt, reset, lab and mobile rendering. Timing fields change between runs. Source assets are the earlier repository's three demo portraits and [DM Sans under the OFL](relay/site/OFL.txt).

The dedicated `gh-pages` branch contains only the contents of `relay/site`. Updating main alone does not redeploy it. See [deployment and submission instructions](relay/README.md). The [731-word Writeup draft](relay/submission/WRITEUP.md), [cover](relay/submission/cover.png), [screenshots](relay/evidence/) and [90-second captioned MP4](relay/submission/walkthrough.mp4) are ready for review. **GitHub publication does not submit the Kaggle entry.**
