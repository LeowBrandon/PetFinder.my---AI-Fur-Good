# Care Relay — One gift, more paws

[Try the live sandbox](https://leowbrandon.github.io/PetFinder.my---AI-Fur-Good/) · [Source and evidence](https://github.com/LeowBrandon/PetFinder.my---AI-Fur-Good)

## The decision

A donor wants to help several animals with one RM 60 gift. A local business wants to support 100 cases without giving its entire budget to a single large rescue. Both need to know where the money will go. Care Relay uses historical adoption outcomes to estimate one source of recurring expense, the chance of waiting longer than a month.

Waiting time is an imperfect proxy. A short-stay animal may have urgent medical needs and class 4 may include unobserved outcomes. We keep the decision visible and reversible before checkout. Clinical emergencies need a separate human process.

## Try it

Select **Add a rescue**, enter a fictional pet, a care goal and a story, and inspect the predicted probability. Return to **Give** and switch between equal and care-weighted shares. Each selected pet has a base weight of one, plus at most one extra unit from the model. A donor can deselect any case. Whole ringgit move to the least funded relative share until a goal fills. A simulated 1:1 sponsor adds only what fits within its remaining RM 300 pool and outstanding needs.

Review the split by rescue and confirm. The receipt records the beneficiary amounts. The session reduces the matching pool and care gaps. Reloading starts a fresh sandbox. No payment details are collected. No calls go to PetFinder.my or to an inference provider.

## Money and safeguards

All cases, charges, matches and transfers are simulated. A live pilot would verify rescue identity, bank ownership and expense evidence before listing. A business would prefund a capped care campaign in exchange for an aggregate reach report. Donors would pay through a hosted payment provider. A server would reserve the match and outstanding balances atomically, confirm signed payment notifications once per transaction, release failed reservations and reconcile refunds. The provider would settle net funds to verified beneficiary accounts. Recipients would report use against the care goal. No matching funds would be earned for clicks.

The demo validates amounts and limits repeated confirmation locally. It cannot secure real funds. Production would require durable idempotency keys, rate limits, duplicate case review, sponsor reconciliation and human approval of suspicious payouts.

## Validation

The attached Sponsor Desk notebook uses 14,993 labeled PetFinder.my adoption profiles from 5,595 rescuers. We test on 2,684 profiles from 1,119 separate rescuers. Classes 3 and 4 indicate extended stays. No rescuer or pet identifier enters the model. The 115-tree browser model uses age, listing details, care fields and text statistics. Its ROC AUC is 0.691, compared with 0.630 for logistic regression. The rescuer bootstrap interval is 0.662 to 0.725. Accuracy is 64.5% and the Brier score is 0.222. Browser and Python predictions agree on every test row to within 1e-12.

Errors matter. Recall is 48% below one year of age versus 81% for older animals. Style and location can encode unequal access to resources. We inspected results during development, so the comparisons are exploratory. Two grouped five-fold checks and a richer offline model test sensitivity. The offline model averages 0.695 AUC under stratified grouped folds, but the simpler model does better in the primary grant simulation.

Sponsor Desk allocates RM 2,000 as 100 equal grants, at most two per rescuer. The browser score selects 88 recorded long stays across 83 rescuers versus 74 long stays with logistic ranking and 48.71 on average across 100 lotteries. This tests targeting, not incremental money raised. The broader lottery coverage is a reason to consider a tighter rescuer cap.

## A monthly pilot

At 1,000 active users, 3% donor conversion and RM 50 per gift would yield RM 1,500 gross. Assume RM 45 processing at 3%, RM 20 for hosting and monitoring, and RM 0 in metered inference because scoring runs on the device. That leaves RM 1,435 before support, compliance and refunds. At 1% conversion the equivalent is RM 465. The demo uses free static hosting. We exclude sponsor money from both projections.

Before scaling, randomize eligible visitors between equal and weighted defaults. Compare net settled RM per visitor after refunds, track complaints and concentration by rescue, and audit coverage by age and species. Keep equal splitting available in both arms.

Source data credit goes to Andy Koh, Addison Howard and Martyna Plomecka, PetFinder.my – AI Fur Good, Kaggle 2026, and the PetFinder.my Adoption Prediction dataset.
