# Kaggle comparison register

The public [Code tab](https://www.kaggle.com/competitions/petfinder-ai-fur-good/code) returned 30 notebooks in two pages during the 16 December 2026 review. These are public code versions, not necessarily submitted Writeups. We read their public artifacts without executing third-party notebook code. Entries can change. Titles link to Kaggle and the numeric version identifies the snapshot. The hackathon has no shared scalar leaderboard.

## Closest experiments

* **PawFund 383634245.** On its stratified row split the author reported 0.622 logistic and 0.709 GBM AUC. We implemented the 14 fields, scaling for logistic, default histogram booster with seed 7 and the same label. On our grouped split those recipes give 0.6289 and 0.6754. Care Relay gives 0.6913. The GBM recipe has lower calibration error (0.0135 versus 0.0181). This comparison changes the split, and says nothing about the author's live experience.
* **FurGood Micro-Sponsor 383552959.** Its saved output reports AUC 0.6999, Brier 0.2224 and log loss 0.6363 for the blended model before its additional calibration analysis. We reconstruct the 2,848-profile holdout by taking the first fifth of sorted unique rescuer IDs after NumPy's default_rng(42) permutation. Our refitted scores are in the table. These are comparisons with published outputs, without row-level paired tests or independent verification of peer predictions.
* **FurGood ML 383548486.** Its browser GBM reports mean AUC 0.6903, Brier 0.2225 and ECE 0.0232 under five-fold StratifiedGroupKFold. We rerun that split design with fresh fits. Library versions and feature definitions may differ.
* **FurFund v1 383599387.** The shipped cold-start ordinal model reports auc30d 0.6926. Its code computes an out-of-fold score. Our table reports an unweighted average of five fold AUCs. Similar values do not establish an ordering.

| Evaluation | Care Relay AUC | Sponsor Desk AUC | Peer reference AUC |
|---|---:|---:|---:|
| Our 2,684 test rows | 0.6913 | 0.6940 | 0.6754 PawFund GBM, our rerun |
| Micro-Sponsor 2,848 rows | 0.6905 | 0.7034 | 0.6999 published |
| StratifiedGroupKFold mean | 0.6881 | 0.6954 | 0.6903 published |
| GroupKFold mean | 0.6867 | 0.6960 | 0.6926 published pooled, different aggregation |

On the Micro-Sponsor split, Sponsor Desk achieved 0.2180 Brier and 0.6259 log loss. On StratifiedGroupKFold it averaged 0.2208 Brier and 0.02324 ECE. The batch route adds sparse text processing and a second fit. The browser version trails these peers on some AUC checks and uses one exported file. Different workloads, costs and validation choices rule out a universal efficiency ranking.

See [executed experiments](sponsor-desk.ipynb), [browser results](site/report.json) and [batch results](evidence/sponsor.json).

## Version inventory

| Notebook | Version | Comparison scope |
|---|---:|---|
| [AI Fur Good &#124; Who Needs Funding Most? Starter EDA](https://www.kaggle.com/code/adrianmcmahon/ai-fur-good-who-needs-funding-most-starter-eda) | 383352657 | Starter EDA and class 4. The 100-day label excludes class 3, which is positive here. |
| [ResistThisPawpularity Could you LGBM? ](https://www.kaggle.com/code/mpwolke/resistthispawpularity-could-you-lgbm) | 383410754 | Cross-validated LightGBM and kappa. Binary AUC cannot establish better ordinal agreement. |
| [Petfinder AI Fur Good Pawpledge](https://www.kaggle.com/code/pablodiegoo/petfinder-ai-fur-good-pawpledge) | 383315393 | GroupKFold adoption speed and 100-day triage alongside photo diagnostics. Different horizon. |
| [Petfinder &#124; AI Fur Good](https://www.kaggle.com/code/mobeenfatimah/petfinder-ai-fur-good) | 383579177 | Adoption speed plus photo diagnostics. Same title inside the notebook as Pawpledge, kept as a separate entry. |
| [Runway: adoption clock model](https://www.kaggle.com/code/ahmedali233/runway-adoption-clock-model) | 383565989 | Adoption-clock survival estimates, stratified row folds. Predictions are for multiple horizons. |
| [PawKind - Shelter Care Budgets and Direct Giving](https://www.kaggle.com/code/mihirughade/pawkind-shelter-care-budgets-and-direct-giving) | 383558689 | Care budgets from observed stays, including unseen 2024 stays. Different population and time split. |
| [FurGood Adoption Risk - LightGBM Browser Model](https://www.kaggle.com/code/kimnguyninh/furgood-adoption-risk-lightgbm-browser-model) | 383552959 | 30-day classification. We reproduce the rescuer permutation and compare in the table above. |
| [FurFund models](https://www.kaggle.com/code/zakirkhanaleemi/furfund-models) | 383550022 | GroupKFold and class 4. Advice on editable fields answers a different intervention question. |
| [FurGood ML Fundraising Engine & Validation](https://www.kaggle.com/code/jason5xie/furgood-ml-fundraising-engine-validation) | 383548486 | 30-day classification. Compare grouped fold means above. Bot detection and sponsor features need separate tests. |
| [Care Sponsor - AI Fur Good CPU Vision](https://www.kaggle.com/code/ngutrum/care-sponsor-ai-fur-good-cpu-vision) | 383540544 | CPU vision for rescue moments. No common ground truth for image matching here. |
| [Fur Boost: who will wait longest, and what helps](https://www.kaggle.com/code/davidvib/fur-boost-who-will-wait-longest-and-what-helps) | 383434944 | Class 4 plus a study of profile changes. Our probabilities cannot identify treatment effects. |
| [Rescue Twin](https://www.kaggle.com/code/arunayyasamy/rescue-twin) | 383519128 | Photo-to-rescue matching. Retrieval requires relevance judgments beyond adoption speed. |
| [Multimodal Adoption Triage & Pawpularity Modeling](https://www.kaggle.com/code/avikdas567/multimodal-adoption-triage-pawpularity-modeling) | 383391693 | Multimodal adoption velocity, photo scoring and anti-abuse. A bot-detector AUC is not a longer-stay AUC. |
| [SteadyPaws — AI Fundraising That Shows Its Work](https://www.kaggle.com/code/diinonnvbrooks/steadypaws-ai-fundraising-that-shows-its-work) | 383514343 | Austin animal-center data. Different geography and source distribution. |
| [FurGood SponsorMatch — adoption-speed model](https://www.kaggle.com/code/liuzewen123/furgood-sponsormatch-adoption-speed-model) | 383503428 | Multiclass speed with stratified folds. A five-way hit rate has a different denominator of choices. |
| [🐈‍⬛ AI Fur Good &#124; How Many Bowls Until Home?](https://www.kaggle.com/code/lucifer19/ai-fur-good-how-many-bowls-until-home) | 383369964 | Adoption bands translated into food planning. No observed bowls or ringgit in our evaluation. |
| [UntilHome: Survival-Priced Rolling Kennel Slots](https://www.kaggle.com/code/olaphlol/untilhome-survival-priced-rolling-kennel-slots) | 383369371 | GroupKFold survival and class 4. Our equal-value slots instead target classes 3 and 4 together. |
| [EDA - PetFinder.my - AI Fur Good](https://www.kaggle.com/code/jefersonpazze/eda-petfinder-my-ai-fur-good) | 383436901 | Dataset reconnaissance and EDA. No comparable end-to-end grant test identified. |
| [PetFinder AI Fur Good Beginner Starter](https://www.kaggle.com/code/sheroleg/petfinder-ai-fur-good-beginner-starter) | 383442085 | Starter EDA and 100-day adoption analysis. Class 3 is treated differently here. |
| [FurFund AI: Zero-Cost Client-Side Rescue Triage](https://www.kaggle.com/code/snorlaxlabs/furfund-ai-zero-cost-client-side-rescue-triage) | 383435300 | Client-side 100-day triage. Deployment costs would need the same device and traffic. |
| [AI Fur Good &#124; What Photos Add + Site-Ready Models](https://www.kaggle.com/code/adrianmcmahon/ai-fur-good-what-photos-add-site-ready-models) | 383423850 | Photo contribution and class 4. Our browser uses counts only and cannot evaluate photo quality. |
| [Fur Boost: photo embeddings](https://www.kaggle.com/code/davidvib/fur-boost-photo-embeddings) | 383410363 | Cover embeddings and class 4. Additional image inputs and a different target. |
| [PawFund — Sponsor a Bowl](https://www.kaggle.com/code/naitikjatav/pawfund-sponsor-a-bowl) | 383634245 | 30-day classification. We reimplement the logistic and boosted recipes on identical rows. |
| [FurFund v1 reproduce](https://www.kaggle.com/code/lucyleego/furfund-v1-reproduce) | 383599387 | Ordinal browser export reporting auc30d. See grouped comparison above. |
| [stayfund](https://www.kaggle.com/code/khamalputra/stayfund) | 383601480 | Router and card studio for class 4. Our test does not assess card generation. |
| [notebook1691edf819](https://www.kaggle.com/code/shloksharma0001/notebook1691edf819) | 383592888 | PawBoost includes ordinal QWK and photo analysis. Different evaluation objective. |
| [PawfectProfile End-to-End](https://www.kaggle.com/code/mumumumu666/pawfectprofile-end-to-end) | 383603179 | Profile generation and class 4 classification. No shared creative-quality reference. |
| [SponsorMatch](https://www.kaggle.com/code/kriptmwan/sponsormatch) | 383561354 | Fast adoption proxy (classes 0–1). This differs even after reversing the score because of class 2. |
| [PawFund AI — Donor Propensity & Optimal Ask Models](https://www.kaggle.com/code/elijahotor/pawfund-ai-donor-propensity-optimal-ask-models) | 383471939 | Donor matching with simulated giving propensity. No measured donation labels in our data. |
| [PetFinder AI Fur Good - Smart Fundraising Model](https://www.kaggle.com/code/thebestintheworld/petfinder-ai-fur-good-smart-fundraising-model) | 383465954 | Adoption urgency based on class 4. Different horizon. |
