# PawPulse AI: Precision Micro-Sponsorship, Zero-GPU Photo Coaching, Bilingual Adoption Builder & CSR Co-Matching for PetFinder.my

**Competition:** PetFinder.my — AI Fur Good (**Main Track \$35k** + **Budget Deployment \$5k** + **Community Engagement \$5k** + **Premium Feature \$5k**)  
**Deliverables:** Live Web Platform (`web_app/`) + 2-Line PetFinder.my Edge Widget (`web_app/widget/pawpulse-widget.js`) + Executed Public Kaggle Notebook (`notebooks/petfinder_ai_fur_good_pawpulse_solution.ipynb`)

---

## 1. The Shelter Funding Paradox (Verified on Official PetFinder.my Data)

Inspecting **3,972 real official PetFinder.my shelter profiles** (`1,518` unique Malaysian `RescuerID`s) and **1,732 real shelter JPEG photographs** from the competition source archive reveals two acute shelter bottlenecks:
1. **56.7% of real PetFinder.my shelter photographs fail our sharpness threshold** (`cv_sharpness < 0.34`, mean brightness `0.471`), suppressing clicks on senior (`≥ 60m`), solid-black coated, and injured rescues that cost Malaysian shelters RM 350–1,200/month in food and veterinary bills while puppies/kittens (median age `4 months`) adopt out quickly.
2. **Expensive AI wrappers cost shelters more than they can sustain.** Hosted Vision-LLM, chat LLM, and diffusion APIs run ~\$42.50 per 1,000 active monthly users and invite bot credit drain.

**PawPulse AI** turns everyday pet-lover actions into steady, purely digital funding using compact classical ML and real CPU/browser pixel CV running at **\$0.07 per 1,000 active users/month**.

---

## 2. Product Loop: Who Pays, Why, and How Money Reaches Rescuers

PawPulse AI is 100% digital (zero physical merchandise, warehousing, or shipping) and never scrapes or queries the live PetFinder.my site. Funding flows via four aligned mechanisms spanning all three Category Awards:

1. **Itemized Rescue Care Micro-Sponsorships (B2C Pet Lovers — RM 5 / 15 / 35 / 80):**  
   Visitors on PetFinder.my listings (via our 2-line drop-in browser edge widget) or the standalone hub see each rescue's calibrated **90+ Day Stall Risk**, **90% Conformal Confidence Band**, and itemized care packs (*RM 15 = 5-Day Food & Deworm*, *RM 35 = Vaccination / Senior Vet Booster*). Donors instantly unlock a zero-GPU HTML5 Canvas **Verified Digital Care Certificate**.
2. **PawScore Photo Studio, Rescue-Twin Matcher & Bilingual Adoption Page Builder (*Premium Feature Award*):**  
   Everyday pet owners upload a photo of their own dog or cat for sub-60 ms CPU pixel CV grading (**PawScore 0–100**, counterfactual `+PawScore` coaching tips, and **Top-3 visually similar long-stay rescue twins** ready for 1-click RM 15 sponsorship). Rescuers and pet owners also unlock our **Zero-LLM English + Bahasa Melayu Adoption Page Builder & Listing Completeness Coach** (`$0.00` compute) for a voluntary RM 5–15 shelter tip.
3. **Verified Community Referral Streaks (*Community Engagement Award*):**  
   Every verified supporter receives a unique `FUR-XXXXXX` share code on their Care Certificate. When referred friends complete verified sponsorships, a **+RM 10 Bonus Corporate CSR Match** unlocks — strictly gated by our real-time ML Anti-Abuse Shield so self-referral bots cannot farm matches.
4. **Corporate 1:1 CSR Co-Matching ("Fur-Match" B2B Pools):**  
   Malaysian pet-food brands, vet clinics, and SMEs fund capped monthly matching pools (simulated RM 5,000/month) matching RM 15+ sponsorships 1:1 on high-urgency long-stay/injured pets.

### Explicit Disclosure of Simulated Hooks
- **Payment Checkout:** **DuitNow QR**, **FPX Online Banking**, **Touch 'n Go eWallet**, and **Stripe MY** flows are simulated locally with HMAC-SHA256 webhook verification and SQLite persistence; zero real funds are charged during judging.
- **Corporate CSR Pool:** Simulated at RM 5,000/month and released strictly **after** verified payment settlement and ML Anti-Abuse clearance — never on unverified clicks.
- **Production Handoff:** Swapping the simulated checkout handler for a Malaysian payment gateway webhook (Billplz / iPay88 / Stripe MY) routes 98.19% of funds (net of ~1.8% DuitNow/FPX fees and compute) directly to PetFinder.my and verified shelters/rescuers.

---

## 3. Data Science, Validation Rigor & Honest Error Analysis

Per `PetFinder.my - AI Fur Good (Data).md`, our pipeline automatically loads `/kaggle/input/petfinder-ai-fur-good/` (`14,993` Adoption Prediction + `9,912` Pawpularity records) or expanded Git LFS split archives (`source data/petfinder-ai-fur-good.zip.001..006`), and runs reproducibly out-of-the-box on **3,972 real official PetFinder.my profiles (`1,518` real `RescuerID`s)**, official `307` breeds, official `15` Malaysian states (`StateLabels.csv`), and **425 matched real shelter JPEG CV records (extracted from 1,732 official JPEGs)** paired with documented synthetic fundraising & security transaction logs.

All models are validated under **strictly leakage-free 5-Fold GroupKFold on `RescuerID`** (`0` overlapping rescuers across all 1,518 rescuers; rescuer workload priors smoothed strictly inside each training split).

### Four Integrated Production Models
1. **Multimodal Adoption Stall & Urgency Stack (`HistGBDT-Balanced + HistGBDT-Deep + L2-Logistic` -> Platt-Isotonic Calibration + Split Conformal Bounds):**  
   Fuses 45 features across official PetFinder.my tabular metadata, bilingual English + Bahasa Melayu rescue text NLP, out-of-fold rescuer load, and pixel CV signals.
   - **ROC-AUC = `0.8464`** (**`+0.1117` over Single Uncalibrated GBDT `0.7347`**, `+0.0536` over Logistic `0.7928`, `+0.1332` over Cloud LLM proxy `0.7132`)
   - **PR-AUC = `0.6430`** | **Ordinal `AdoptionSpeed` (0–4) QWK = `0.6140`** (`+0.3210` over Single GBDT `0.2930`)
   - **Calibration ECE = `0.0223`** (**77.2% lower** than Single GBDT `0.0978`; **63.0% reduction** vs uncalibrated stack `0.0603`; Brier = `0.1154`)
   - **Confidence Score Proof:** Selective accuracy rises monotonically from `84.0%` (100% coverage) to **`95.3%` (Top 50%)** and **`97.7%` (Top 30%)**; split conformal coverage = **`89.98%`**.
   - **Ablation:** Vision-Only (`0.7520`) -> Tabular-Only (`0.7664`) -> Full Multimodal Stack (`0.8464` calibrated, Brier `0.1154`).
2. **Lightweight CPU Computer Vision `PawScore` Ensemble (`HistGBDT + Ridge` with nested OOF blending & split conformal intervals):**  
   Extracts 14 pixel signals + 64-bit `dHash` in `< 55 ms` on CPU (zero cloud Vision APIs).
   - **5-Fold GroupKFold RMSE = `7.14`**, **R² = `0.7126`**, **Spearman ρ = `0.844`**, **90% Conformal Coverage = `91.62%`**.
   - Real shelter portrait separation: Sunlit Senior Dog Kopi (`70.9`, Grade A) > Ginger Cat Oyen (`62.2`) > Relit Kaya (`57.1`) > Dim Kennel Shadow (`47.0`) > Blurry Stress Case (`44.2`).
3. **Causal Fundraising Uplift T-Learner & Doubly-Robust Off-Policy Evaluation (OPE):**  
   Optimizes digital ask tier (RM 5/15/35/80) and CSR co-matching across 10,000 logged sessions.
   - **Qini Coefficient = `+0.5806`** | **Uplift@Top20% = `+RM 5.93/visitor`**
   - **Expected Funds Raised / 1,000 Active Users:** Static RM 50 button `RM 934` -> Random micro-sponsorships `RM 2,300` -> Doubly-Robust OPE `RM 2,942` -> **PawPulse Personalized Policy `RM 3,640` (+289.7% lift)**.
4. **Real-Time Anti-Abuse & CSR Pool Shield (`HistGBDT + Logistic` + Rate Limiter + `dHash`):**  
   Blocks click-farms, duplicate-photo spammers, stealth referral bots, and CSR drainers (`99.17%` legitimate donor pass rate, `100%` attack recall, `RM 43,165` simulated CSR drain blocked).

### Honest Error Analysis & Subgroup Fairness
- **Fairness Audit:** Audited across 11 welfare cohorts (Dogs, Cats, Seniors, Solid-Black Coat, Klang Valley vs Other Malaysian States, Healthy vs Injured); max ECE gap = `0.1037` (highest on rare solid-black/injured tails, motivating explicit conformal bands in the UI).
- **Failure Modes:** High-confidence false positives (`23 / 3,972`, `0.58%`) stem from unobserved off-platform viral adoption posts; high-confidence false negatives (`329 / 3,972`, `8.28%`) reflect young pets stalling due to rescuer response lag or strict screening.

---

## 4. Operating Cost & Margin per 1,000 Active Users (*Budget Deployment Award*)

Our notebook exports a **`76.5 KB` JSON bundle** (`0.37 ms` P50 CPU latency, `2,519 pred/s`) and **`29.2 KB` client-side JS edge model** (`~6.6 KB` gzipped, `$0.00` compute inside the visitor's browser):

| Monthly Cost Component (per 1,000 Active Users) | PawPulse AI (Edge + Classical) | Cloud LLM + Diffusion API Chain |
|---|---:|---:|
| Client-Side Widget Inference & Static CDN | \$0.00 | \$5.00 (GPU/egress) |
| Lightweight FastAPI Server (Amortized) | \$0.04 | \$10.00 (2k LLM text calls) |
| SQLite Ledger & Daily Backups | \$0.01 | \$12.50 (1k Vision LLM calls) |
| Rate Limiter & `dHash` Anti-Abuse Guard | \$0.02 | \$15.00 (500 diffusion portraits) |
| **Total Monthly Hosting + Inference Cost** | **\$0.07 (RM 0.31)** | **\$42.50 (RM 189.13)** |
| **Expected Gross Funds Raised / 1,000 Users** | **RM 3,640 (\$818)** | RM 2,484 (\$558) |
| **Net Reaching Shelters (after 1.8% DuitNow/FPX + Compute)** | **RM 3,574 (98.19%)** | RM 2,250 (90.59%) |

**PawPulse AI is 607× cheaper to operate than LLM/diffusion chains**, returning **98.19%** of funds raised to animal welfare.

---

## 5. Limitations & Rollout Plan

Offline OPE and synthetic fundraising logs cannot fully predict seasonal Malaysian giving surges (e.g., Hari Raya / CNY) or multi-month donor fatigue. We recommend a low-risk 2-week A/B pilot deploying the 2-line edge widget on 10% of senior/long-stay listings with SPCA Selangor while monitoring live calibration ECE.
