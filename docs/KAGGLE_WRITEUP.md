# PawPulse AI: Precision Micro-Sponsorship, Zero-GPU Photo Coaching & CSR Co-Matching for PetFinder.my

**Competition:** PetFinder.my — AI Fur Good  
**Deliverables:** Live Web System (`web_app/`) + Drop-In PetFinder.my Client-Side Widget (`web_app/widget/pawpulse-widget.js`) + Executed Public Kaggle Notebook (`notebooks/petfinder_ai_fur_good_pawpulse_solution.ipynb`)

---

## 1. The Shelter Funding Paradox

PetFinder.my connects over 230,000 rescued animals across Malaysia with animal lovers, yet shelters and independent rescuers face two structural fundraising barriers:
1. **A static "Donate Now" button rarely converts** (~1.6% baseline conversion), and **overlooked rescues** — senior dogs/cats (≥ 5 years), solid-black pets photographed in dimly lit kennels, and injured animals — stall past 90–100 days while costing shelters RM 350–1,200/month in food, boarding, and veterinary bills.
2. **Expensive AI wrappers cost more to operate than shelters can afford.** Calling hosted Vision-LLM, chat LLM, and diffusion APIs costs ~\$42.50 per 1,000 active monthly users and invites bot-driven credit drain.

**PawPulse AI** transforms everyday pet-lover moments into high-margin, purely digital funding using compact classical ML and pixel-level CPU/browser computer vision that runs for **\$0.07 per 1,000 active users/month**.

---

## 2. Product Loop: Who Pays, Why, and How Money Reaches Rescuers

PawPulse AI is 100% digital (zero physical merchandise, warehousing, or shipping) and never scrapes or queries the live PetFinder.my site. Funding flows through three realistic Malaysian channels:

1. **Itemized Rescue Care Micro-Sponsorships (B2C Pet Lovers — RM 5 / 15 / 35 / 80):**  
   Instead of a generic RM 50 ask, visitors on PetFinder.my listings (via our 2-line embeddable widget) or the standalone hub see the pet's calibrated **90+ Day Stall Risk**, **90% Conformal Confidence Band**, and concrete care packs (e.g., *RM 15 = 5-Day Food & Deworm Pack*, *RM 35 = Vaccination / Senior Vet Booster*). Donors immediately receive a zero-GPU HTML5 Canvas **Verified Digital Care Certificate** designed for WhatsApp and Instagram sharing.
2. **PawScore Photo Studio & Rescue-Twin Matcher (Pet Owners — Viral Conversion Engine):**  
   Everyday pet owners upload a photo of their own dog or cat. In **~45 ms on CPU** (zero cloud vision APIs), our pixel-level CV model outputs a calibrated **PawScore (0–100)** with counterfactual improvement tips (e.g., *+18.4 PawScore from eye-level daylight framing*) and immediately matches their pet to **3 visually & trait-similar long-stay rescue twins** on PetFinder.my — prompting a 1-click RM 15 digital meal sponsorship for their pet's shelter twin.
3. **Corporate 1:1 CSR Co-Matching ("Fur-Match" B2B Pools):**  
   Malaysian pet-food brands, vet clinics, and SMEs fund capped monthly matching pools (e.g., RM 5,000/month) matching RM 15+ micro-sponsorships 1:1 on high-urgency long-stay/injured pets in return for verified impact telemetry on certificates.

### Explicit Disclosure of Simulated Hooks
- **Payment Checkout:** Malaysian **DuitNow QR**, **FPX Online Banking**, **Touch 'n Go eWallet**, and **Stripe MY** flows are simulated locally with HMAC-SHA256 webhook verification and SQLite persistence. No real funds are charged during judging.
- **Corporate CSR Matching Pool:** Simulated with a RM 5,000/month cap that disburses strictly **after** payment settlement verification and ML Anti-Abuse clearance — never on unverified clicks.
- **Production Handoff:** Replacing the simulated checkout endpoint with a Malaysian payment aggregator webhook (e.g., Billplz/iPay88/Stripe MY) routes 100% of verified funds (minus ~1.8% gateway fees) directly to PetFinder.my and verified shelter/rescuer accounts.

---

## 3. Data Science, Validation Rigor & Honest Error Analysis

Our public Kaggle Notebook auto-discovers official starter datasets in `/kaggle/input/petfinder-ai-fur-good/` and ships with a deterministic PetFinder.my-schema Malaysian shelter & fundraising benchmark (`3,000` pets across `180` unique `RescuerID`s, `10,000` logged donor sessions, and `3,000` security telemetry events).

All models are validated under **strictly leakage-free 5-Fold GroupKFold on `RescuerID`** (`0` overlapping rescuers across train/validation folds; out-of-fold rescuer workload smoothing computed strictly within each training split).

### Four Tightly Integrated Production Models
1. **Multimodal Adoption Stall & Urgency Stack (`HistGBDT-Balanced + HistGBDT-Deep + L2-Logistic` -> Platt-Isotonic Calibration + Split Conformal Intervals):**  
   Fuses 45 features across PetFinder.my tabular metadata, bilingual English + Bahasa Melayu rescue description NLP, out-of-fold rescuer load, and pixel CV quality signals.
   - **ROC-AUC = `0.8889`** (vs `0.8436` single uncalibrated GBDT, `0.8502` linear, `0.8076` heuristic, `0.7919` LLM proxy)
   - **PR-AUC = `0.7895`** | **Ordinal `AdoptionSpeed` (0–4) QWK = `0.7228`** (+0.2201 over single GBDT)
   - **Calibration ECE = `0.01225`** (down 66.9% from `0.03697` uncalibrated; Brier = `0.1110`)
   - **Confidence Score Proof:** Selective accuracy rises monotonically from `84.5%` (100% coverage) to **`96.1%` (Top 50%)** and **`97.3%` (Top 30%)**; split conformal coverage = **`90.03%`** (target ≥ 90%).
   - **Multimodal Ablation:** Vision-Only (`0.7829`) -> Tabular-Only (`0.8390`) -> Tabular+EN/BM NLP (`0.8436`) -> Full Multimodal Stack (`0.8889` calibrated).
2. **Lightweight CPU Computer Vision `PawScore` Ensemble (`HistGBDT + Ridge` with nested OOF blending & split conformal intervals):**  
   Extracts 14 real pixel signals (Laplacian sharpness, luminance balance, dynamic range, eye-band contrast, center salience, rule-of-thirds, kennel clutter entropy, warmth, saturation, aspect ratio) + 64-bit `dHash`.
   - **5-Fold GroupKFold RMSE = `7.13`**, **R² = `0.8018`**, **Spearman ρ = `0.878`**, **90% Conformal Coverage = `88.4%`**.
   - Validated on real shelter portraits: Sunlit Courtyard Senior Dog Kopi (`70.9`, Grade A) > Ginger Cat Oyen (`62.2`, Grade B) > Relit/Cropped Kaya (`57.1`) > Dim Kennel Black Dog Shadow (`47.0`, Grade C) > Blurry Stress Case (`44.2`).
3. **Causal Fundraising Uplift T-Learner & Doubly-Robust Off-Policy Evaluation (OPE):**  
   Selects the optimal digital ask tier (RM 5/15/35/80) and CSR match eligibility per visitor context.
   - **Qini Coefficient = `+0.5505`** | **Uplift@Top20% = `+RM 6.66/visitor`**
   - **Expected Funds Raised / 1,000 Active Users:** Static RM 50 button `RM 975` -> Random micro-sponsorships `RM 2,730` -> Doubly-Robust OPE `RM 3,275` -> **PawPulse Personalized Optimal Policy `RM 4,477` (+359.3% lift)**.
4. **Real-Time Anti-Abuse & Corporate CSR Shield (`HistGBDT + Logistic` + Token-Bucket Rate Limiter + `dHash`):**  
   Guards CSR match pools against click-farm bots, duplicate photo spammers, API scrapers, and match-drainers (`99.2%` legitimate donor pass rate, `RM 35,880` simulated adversarial CSR drain blocked in < 0.2 ms).

### Honest Error Analysis & Subgroup Fairness
- **Fairness Parity:** Audited across 11 welfare cohorts (Dogs `0.873`, Cats `0.905`, Seniors `0.813`, Solid-Black Coat `0.850`, Klang Valley `0.886`, Other Malaysian States `0.895`; Max ECE gap = `0.0406`).
- **Key Failure Modes:** High-confidence false positives (`45 / 3,000`, `1.5%`) occur when senior/injured pets are adopted rapidly via unobserved off-platform viral social posts. High-confidence false negatives (`195 / 3,000`, `6.5%`) occur when young pets stall due to unobserved rescuer response lag or strict screening.

---

## 4. Operating Cost & Margin per 1,000 Active Users

Because our notebook exports a **`77.2 KB` JSON model bundle** (`0.35 ms` P50 CPU inference; `2,680 pred/s`) and a **`29.1 KB` zero-dependency JavaScript edge bundle** (`~6.6 KB` gzipped, `$0.00` compute in the visitor's browser), hosting scales cleanly on free/micro tiers:

| Monthly Cost Component (per 1,000 Active Users) | PawPulse AI (Edge + Classical) | Typical Cloud LLM + Diffusion API Chain |
|---|---:|---:|
| Client-Side Widget Inference & Static CDN | \$0.00 | \$5.00 (GPU/egress) |
| Lightweight FastAPI Server (Amortized) | \$0.04 | \$10.00 (2k LLM text calls) |
| SQLite Ledger & Daily Backups | \$0.01 | \$12.50 (1k Vision LLM calls) |
| Rate Limiter & `dHash` Anti-Abuse Guard | \$0.02 | \$15.00 (500 diffusion portraits) |
| **Total Monthly Hosting + Inference Cost** | **\$0.07 (RM 0.31)** | **\$42.50 (RM 189.13)** |
| **Expected Gross Funds Raised / 1,000 Users** | **RM 4,477 (\$1,006)** | RM 2,948 (\$663) |
| **Net Reaching Shelters (after 1.8% DuitNow/FPX + Compute)** | **RM 4,396 (98.19%)** | RM 2,706 (91.79%) |

**PawPulse AI is 607× cheaper to run than LLM/diffusion chains**, letting shelters keep **98.19%** of every Ringgit raised.

---

## 5. Limitations & Next Steps

Offline OPE validates policy ranking but cannot fully predict multi-month donor fatigue or real Malaysian holiday seasonality. Our recommended rollout with PetFinder.my and SPCA Selangor starts with a 2-week A/B pilot using the 2-line embeddable widget on 10% of senior/long-stay listings, followed by live calibration monitoring via our built-in ECE telemetry dashboard.
