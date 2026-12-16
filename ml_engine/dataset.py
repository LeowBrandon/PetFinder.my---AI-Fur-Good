"""
PetFinder.my - AI Fur Good: Data Loader & Calibrated Malaysian Shelter Benchmark Generator.

This module implements:
1. Automatic discovery and loading of official Kaggle competition datasets from
   `/kaggle/input/petfinder-ai-fur-good/` (as well as PetFinder Adoption Prediction
   and Pawpularity schemas when attached on Kaggle).
2. A fully deterministic, transparent, PetFinder.my-schema-calibrated Malaysian Shelter,
   Computer Vision, Digital Fundraising Uplift, and Anti-Abuse benchmark generator
   explicitly compliant with the competition rule:
   "You may use the provided PetFinder.my starter datasets, external or synthetic data,
   or any mix of these, as long as your submission clearly shows how the data is used
   and how results are produced."

Zero live scraping or querying of PetFinder.my is performed anywhere.
"""

from __future__ import annotations

import csv
import math
import os
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


# Official PetFinder.my Malaysian State Codes & Metadata
MALAYSIA_STATES: Dict[int, Dict[str, Any]] = {
    41326: {"name": "Selangor", "region": "Urban-Central", "shelter_density": 1.00, "avg_donor_income_idx": 1.18},
    41401: {"name": "Kuala Lumpur", "region": "Urban-Central", "shelter_density": 0.95, "avg_donor_income_idx": 1.25},
    41327: {"name": "Pulau Pinang", "region": "Urban-North", "shelter_density": 0.78, "avg_donor_income_idx": 1.10},
    41336: {"name": "Johor", "region": "Urban-South", "shelter_density": 0.72, "avg_donor_income_idx": 1.02},
    41330: {"name": "Perak", "region": "Semi-Urban", "shelter_density": 0.56, "avg_donor_income_idx": 0.88},
    41332: {"name": "Negeri Sembilan", "region": "Semi-Urban", "shelter_density": 0.50, "avg_donor_income_idx": 0.90},
    41324: {"name": "Melaka", "region": "Semi-Urban", "shelter_density": 0.48, "avg_donor_income_idx": 0.92},
    41335: {"name": "Pahang", "region": "East-Coast", "shelter_density": 0.36, "avg_donor_income_idx": 0.80},
    41325: {"name": "Kedah", "region": "North", "shelter_density": 0.38, "avg_donor_income_idx": 0.78},
    41367: {"name": "Sarawak", "region": "East-Malaysia", "shelter_density": 0.44, "avg_donor_income_idx": 0.85},
    41361: {"name": "Sabah", "region": "East-Malaysia", "shelter_density": 0.42, "avg_donor_income_idx": 0.82},
}

BREED_LABELS: Dict[int, Tuple[str, int, bool]] = {
    # id: (name, species_type 1=Dog/2=Cat, is_mixed)
    307: ("Mixed Breed (Kampung Dog)", 1, True),
    266: ("Domestic Short Hair", 2, True),
    265: ("Domestic Medium Hair", 2, True),
    264: ("Domestic Long Hair", 2, True),
    299: ("Tabby (Oyen / Mackerel)", 2, True),
    247: ("Calico / Tortoiseshell", 2, True),
    292: ("Siamese Mix", 2, False),
    285: ("Persian Mix", 2, False),
    109: ("Golden Retriever Mix", 1, False),
    141: ("Labrador Retriever Mix", 1, False),
    179: ("Poodle / Terrier Mix", 1, False),
    218: ("Spitz / Pomeranian Mix", 1, False),
    205: ("Shih Tzu Mix", 1, False),
    103: ("German Shepherd Mix", 1, False),
    195: ("Rottweiler / Guard Mix", 1, False),
}

COLOR_LABELS: Dict[int, str] = {
    1: "Black",
    2: "Brown",
    3: "Golden",
    4: "Yellow",
    5: "Cream",
    6: "Gray",
    7: "White",
}

STATE_IDS = list(MALAYSIA_STATES.keys())
STATE_WEIGHTS = [0.40, 0.22, 0.08, 0.07, 0.05, 0.04, 0.03, 0.03, 0.03, 0.025, 0.025]

URGENT_MEDICAL_SNIPPETS = [
    "Rescued from roadside drain in Klang Valley; recovering from hind leg fracture and needs weekly vet follow-up.",
    "Senior sweetheart surrendered when owner relocated. Needs renal wet food and dental scaling.",
    "Found with tick fever and skin mange near industrial park; responding warmly to antibiotics and medicated baths.",
    "Gentle survivor of a monsoon flood rescue. Vaccinated first dose, awaiting spay surgery sponsorship.",
    "Quiet shelter veteran who has waited over three months for a foster or loving family. Loves calm walks.",
    "Post-surgery recovery after road accident; friendly with volunteers and eats heartily when given soft food.",
]

HEALTHY_DESCRIPTIONS = [
    "Playful, affectionate, and litter-trained! Enjoys chasing feather toys and curling up beside volunteers.",
    "Friendly vaccinated pup who gets along with children and other gentle pets. Ready for a loving indoor home.",
    "Sweet natured companion rescued as a stray near Subang. Healthy, dewormed, and loves treats and belly rubs.",
    "Curious and bright-eyed rescue looking for a permanent family. House-trained and calm indoors.",
    "Active and cheerful buddy who greets every visitor with tail wags. Seeking foster or adoption in Malaysia.",
    "Manja dan jinak, sudah divaksin dan sangat suka bermain. Mencari keluarga penyayang di Selangor atau KL.",
]

LOW_EFFORT_DESCRIPTIONS = [
    "Good dog for adoption call shelter.",
    "Cat available free.",
    "Need home urgent pls help.",
    "",
]

DOG_NAMES = [
    "Kopi", "Shadow", "Biscuit", "Milo", "Brownie", "Coco", "Lucky", "Boba",
    "Pepper", "Max", "Bella", "Peanut", "Tofu", "Rocky", "Soya", "Chai",
    "Bruno", "Lulu", "Mocha", "Simba", "Oreo", "Kaya", "Noodle", "Rusty",
]
CAT_NAMES = [
    "Oyen", "Mochi", "Cendol", "Tux", "Luna", "Kueh", "Pandan", "Ginger",
    "Milo", "Susu", "Babu", "Neko", "Taro", "Matcha", "Putih", "Hitam",
    "Laksa", "Pebble", "Bintang", "Olive", "Mimi", "Saffron", "Pudding", "Cinnamon",
]


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def discover_kaggle_input_files(input_root: str = "/kaggle/input") -> Dict[str, List[str]]:
    """Inspect `/kaggle/input` for official competition CSVs without ever hitting external URLs."""
    found: Dict[str, List[str]] = {"csv": [], "images": []}
    root = Path(input_root)
    if not root.exists():
        return found
    for dirpath, _, filenames in os.walk(root):
        for fn in filenames:
            low = fn.lower()
            full = os.path.join(dirpath, fn)
            if low.endswith(".csv"):
                found["csv"].append(full)
            elif low.endswith((".jpg", ".jpeg", ".png")):
                if len(found["images"]) < 5000:
                    found["images"].append(full)
    return found


def load_petfinder_csv_if_available(csv_path: str, max_rows: int = 15000) -> Optional[List[Dict[str, Any]]]:
    """Load an official PetFinder-schema CSV if present and normalize types cleanly."""
    p = Path(csv_path)
    if not p.exists():
        return None
    rows: List[Dict[str, Any]] = []
    with p.open("r", encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            return None
        fields = set(reader.fieldnames)
        # Check for PetFinder Adoption Prediction core schema
        if not {"Type", "Age", "AdoptionSpeed"}.issubset(fields):
            return None
        for idx, r in enumerate(reader):
            if idx >= max_rows:
                break
            try:
                pet_type = int(float(r.get("Type", 1) or 1))
                age = max(0, int(float(r.get("Age", 12) or 12)))
                breed1 = int(float(r.get("Breed1", 307 if pet_type == 1 else 266) or 307))
                breed2 = int(float(r.get("Breed2", 0) or 0))
                gender = int(float(r.get("Gender", 1) or 1))
                color1 = int(float(r.get("Color1", 1) or 1))
                color2 = int(float(r.get("Color2", 0) or 0))
                color3 = int(float(r.get("Color3", 0) or 0))
                maturity = int(float(r.get("MaturitySize", 2) or 2))
                fur = int(float(r.get("FurLength", 1) or 1))
                vacc = int(float(r.get("Vaccinated", 2) or 2))
                deworm = int(float(r.get("Dewormed", 2) or 2))
                steril = int(float(r.get("Sterilized", 2) or 2))
                health = int(float(r.get("Health", 1) or 1))
                qty = max(1, int(float(r.get("Quantity", 1) or 1)))
                fee = max(0.0, float(r.get("Fee", 0) or 0))
                state = int(float(r.get("State", 41326) or 41326))
                rescuer = str(r.get("RescuerID", f"rescuer_{idx % 200}"))
                vid = max(0, int(float(r.get("VideoAmt", 0) or 0)))
                photo = max(0, int(float(r.get("PhotoAmt", 1) or 1)))
                desc = str(r.get("Description", "") or "")
                speed = int(float(r.get("AdoptionSpeed", 2) or 2))
                rows.append({
                    "PetID": str(r.get("PetID", f"PF{idx:05d}")),
                    "Type": pet_type,
                    "Name": str(r.get("Name", "") or ""),
                    "Age": age,
                    "Breed1": breed1,
                    "Breed2": breed2,
                    "Gender": gender,
                    "Color1": color1,
                    "Color2": color2,
                    "Color3": color3,
                    "MaturitySize": maturity,
                    "FurLength": fur,
                    "Vaccinated": vacc,
                    "Dewormed": deworm,
                    "Sterilized": steril,
                    "Health": health,
                    "Quantity": qty,
                    "Fee": fee,
                    "State": state,
                    "RescuerID": rescuer,
                    "VideoAmt": vid,
                    "PhotoAmt": photo,
                    "Description": desc,
                    "AdoptionSpeed": speed,
                    "LongStay": 1 if speed >= 3 else 0,
                    "data_source": "kaggle_official_csv",
                })
            except Exception:
                continue
    return rows if len(rows) >= 200 else None


def generate_calibrated_petfinder_dataset(
    n_pets: int = 5000,
    n_rescuers: int = 220,
    seed: int = 20261215,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Generate a realistic, PetFinder.my-calibrated Malaysian shelter benchmark dataset:
      1. `pets`: Pet profiles following exact PetFinder.my Adoption Prediction + Pawpularity
         + Malaysian RM care-cost schemas (grouped by `RescuerID` with realistic rescuer-level
         heterogeneity to properly evaluate GroupKFold generalization!).
      2. `sessions`: Donor fundraising sessions with logged randomized/epsilon-greedy propensities
         enabling unbiased Inverse Propensity Weighted (IPW) & Doubly Robust (DR) Off-Policy
         Evaluation and Causal Uplift modeling.
      3. `abuse_events`: Security & anti-fraud sessions (legitimate vs click-bots, duplicate-photo
         spammers, velocity bursts, and corporate-match draining attempts).
    """
    rng = random.Random(seed)

    # 1. Create rescuers (shelters + individual rescuers) with realistic volume & quality variation
    rescuers = []
    for r_idx in range(n_rescuers):
        is_shelter = r_idx < int(n_rescuers * 0.22)
        state = rng.choices(STATE_IDS, weights=STATE_WEIGHTS, k=1)[0]
        # Rescuer photo & storytelling skill creates real group-level correlation!
        photo_skill = rng.gauss(0.18 if is_shelter else -0.05, 0.35)
        adoption_network_strength = rng.gauss(0.15 if is_shelter else -0.04, 0.40)
        rescuers.append({
            "RescuerID": f"{'SHL' if is_shelter else 'IND'}_{state}_{r_idx:04d}",
            "is_shelter": is_shelter,
            "state": state,
            "photo_skill": photo_skill,
            "network_strength": adoption_network_strength,
            "weight": (5.5 if is_shelter else 1.0) * rng.uniform(0.6, 2.2),
        })
    rescuer_weights = [r["weight"] for r in rescuers]

    dog_breeds = [bid for bid, (_, t, _) in BREED_LABELS.items() if t == 1]
    dog_breed_w = [0.56 if BREED_LABELS[b][2] else 0.44 / (len(dog_breeds) - 1) for b in dog_breeds]
    cat_breeds = [bid for bid, (_, t, _) in BREED_LABELS.items() if t == 2]
    cat_breed_w = [0.34, 0.16, 0.08, 0.20, 0.12, 0.05, 0.05]

    pets: List[Dict[str, Any]] = []
    for i in range(n_pets):
        rescuer = rng.choices(rescuers, weights=rescuer_weights, k=1)[0]
        pet_type = 1 if rng.random() < 0.54 else 2  # ~54% dogs, 46% cats (matches PetFinder.my!)

        # Age in months: right-skewed mixture (puppies/kittens + adults + seniors)
        age_bucket = rng.random()
        if age_bucket < 0.38:
            age = rng.randint(1, 4)
        elif age_bucket < 0.68:
            age = rng.randint(5, 18)
        elif age_bucket < 0.88:
            age = rng.randint(19, 60)
        else:
            age = rng.randint(61, 144)

        if pet_type == 1:
            breed1 = rng.choices(dog_breeds, weights=dog_breed_w, k=1)[0]
            breed2 = 307 if (not BREED_LABELS[breed1][2] and rng.random() < 0.35) else (0 if rng.random() < 0.72 else rng.choice(dog_breeds))
            maturity = rng.choices([1, 2, 3, 4], weights=[0.18, 0.54, 0.24, 0.04], k=1)[0]
            fur = rng.choices([1, 2, 3], weights=[0.62, 0.31, 0.07], k=1)[0]
            name = rng.choice(DOG_NAMES) if rng.random() < 0.88 else ("Puppy" if age <= 4 else "")
        else:
            breed1 = rng.choices(cat_breeds, weights=cat_breed_w, k=1)[0]
            breed2 = 0 if rng.random() < 0.80 else 266
            maturity = rng.choices([1, 2, 3], weights=[0.30, 0.60, 0.10], k=1)[0]
            fur = rng.choices([1, 2, 3], weights=[0.68, 0.24, 0.08], k=1)[0]
            name = rng.choice(CAT_NAMES) if rng.random() < 0.86 else ("Kitten" if age <= 4 else "")

        gender = rng.choices([1, 2, 3], weights=[0.46, 0.47, 0.07], k=1)[0]
        color1 = rng.choices([1, 2, 3, 4, 5, 6, 7], weights=[0.30, 0.23, 0.11, 0.09, 0.07, 0.08, 0.12], k=1)[0]
        color2 = 0 if rng.random() < 0.38 else rng.choices([2, 5, 6, 7, 1], weights=[0.20, 0.15, 0.12, 0.40, 0.13], k=1)[0]
        color3 = 0 if (color2 == 0 or rng.random() < 0.72) else 7

        # Medical & care profile
        health_r = rng.random()
        if age > 60:
            health = 1 if health_r < 0.70 else (2 if health_r < 0.90 else 3)
        else:
            health = 1 if health_r < 0.88 else (2 if health_r < 0.97 else 3)

        vacc = 1 if rng.random() < (0.58 if age >= 4 else 0.28) else (2 if rng.random() < 0.80 else 3)
        deworm = 1 if rng.random() < 0.66 else (2 if rng.random() < 0.78 else 3)
        steril = 1 if (age >= 6 and rng.random() < 0.45) else (2 if rng.random() < 0.82 else 3)

        quantity = 1 if gender != 3 else rng.randint(2, 6)
        fee = 0.0 if rng.random() < 0.78 else float(rng.choice([30, 50, 80, 100, 150, 200, 300]))
        state = rescuer["state"]
        photo_amt = max(0, min(18, int(round(rng.expovariate(0.30) + (0.6 if rescuer["is_shelter"] else 0.0)))))
        video_amt = 1 if rng.random() < 0.08 else 0

        # Real-style CV photo quality signals (correlated with rescuer skill, black fur lighting, shelter kennel)
        skill = rescuer["photo_skill"]
        is_black_only = (color1 == 1 and color2 == 0)
        sharpness = _clamp(rng.gauss(0.56 + 0.16 * skill - (0.08 if photo_amt == 0 else 0.0), 0.18), 0.05, 0.99)
        blur_flag = 1 if sharpness < 0.34 else 0
        brightness = _clamp(rng.gauss(0.54 + 0.08 * skill - (0.14 if is_black_only else 0.0), 0.16), 0.08, 0.96)
        contrast = _clamp(rng.gauss(0.55 + 0.12 * skill - (0.10 if is_black_only else 0.0), 0.16), 0.08, 0.98)
        dynamic_range = _clamp(contrast * 0.7 + rng.uniform(0.10, 0.35), 0.12, 0.99)
        warmth = _clamp(rng.gauss(0.52 + (0.10 if color1 in (3, 4) else -0.05 if color1 == 1 else 0.0), 0.15), 0.10, 0.95)
        saturation = _clamp(rng.gauss(0.48 + 0.09 * skill, 0.16), 0.06, 0.96)
        center_salience = _clamp(rng.gauss(0.58 + 0.15 * skill, 0.17), 0.08, 0.98)
        rule_of_thirds = _clamp(rng.gauss(0.55 + 0.12 * skill, 0.16), 0.10, 0.97)
        edge_density = _clamp(rng.gauss(0.42 + 0.10 * (1.0 - sharpness), 0.14), 0.08, 0.95)
        clutter_entropy = _clamp(rng.gauss(0.46 - 0.15 * skill + (0.12 if rescuer["is_shelter"] else 0.0), 0.17), 0.06, 0.98)
        dark_ratio = _clamp((0.36 if brightness < 0.35 else 0.10) + (0.14 if is_black_only else 0.0) + rng.gauss(0.0, 0.06), 0.0, 0.85)
        bright_ratio = _clamp((0.28 if brightness > 0.78 else 0.06) + rng.gauss(0.0, 0.05), 0.0, 0.75)
        aspect_score = _clamp(rng.gauss(0.76 + 0.08 * skill, 0.15), 0.25, 1.0)
        eye_contrast = _clamp(0.45 * sharpness + 0.35 * center_salience + 0.20 * contrast + rng.gauss(0.0, 0.08), 0.05, 0.99)

        # Pawpularity binary metadata (exact PetFinder Pawpularity schema)
        eyes = 1 if (eye_contrast > 0.42 and not blur_flag) else 0
        face = 1 if center_salience > 0.38 else 0
        near = 1 if center_salience > 0.56 else 0
        subject_focus = 1 if (center_salience > 0.65 and clutter_entropy < 0.48) else 0
        occlusion = 1 if clutter_entropy > 0.62 else 0
        group_flag = 1 if quantity > 1 else (1 if rng.random() < 0.10 else 0)
        collage = 1 if rng.random() < 0.07 else 0
        accessory = 1 if rng.random() < 0.14 else 0
        action_flag = 1 if rng.random() < 0.09 else 0
        human = 1 if rng.random() < 0.16 else 0
        info_overlay = 1 if (collage or rng.random() < 0.08) else 0

        # Ground-truth Pawpularity score (1–100) with realistic nonlinear interactions + noise
        raw_paw = (
            30.0
            + 20.5 * eye_contrast
            + 14.0 * sharpness
            + 12.0 * center_salience
            + 8.5 * rule_of_thirds
            + 6.0 * warmth
            - 14.5 * clutter_entropy
            - 11.0 * blur_flag
            - 7.5 * occlusion
            - 6.0 * info_overlay
            - 5.5 * abs(brightness - 0.56) * 2.0
            + 4.5 * eyes
            + 4.0 * subject_focus
            + 3.5 * near
            + (4.5 if age <= 6 else (-3.0 if age >= 72 else 0.0))
            + 5.0 * (sharpness * center_salience)
            + rng.gauss(0.0, 7.2)  # Honest irreducible visual subjectivity noise!
        )
        pawpularity = round(_clamp(raw_paw, 4.0, 99.0), 1)

        # Description text (authentic bilingual Malaysian English + Bahasa Melayu cues)
        if health >= 2 or (age >= 60 and rng.random() < 0.55):
            desc = rng.choice(URGENT_MEDICAL_SNIPPETS)
            if rng.random() < 0.45:
                desc += f" Currently fostered in {MALAYSIA_STATES[state]['name']}."
        elif rng.random() < 0.16:
            desc = rng.choice(LOW_EFFORT_DESCRIPTIONS)
        else:
            desc = rng.choice(HEALTHY_DESCRIPTIONS)
            if steril == 1:
                desc += " Already spayed/neutered and vaccinated."
            if fee > 0:
                desc += f" Adoption contribution RM{int(fee)} covers vet card."

        # Ground-truth latent adoption difficulty -> AdoptionSpeed (0..4) & LongStay (>=3)
        is_mixed_dog = 1.0 if (pet_type == 1 and BREED_LABELS[breed1][2]) else 0.0
        state_info = MALAYSIA_STATES[state]
        desc_len_norm = min(1.0, len(desc) / 180.0)
        unmet_care = (1.0 if vacc != 1 else 0.0) + (1.0 if deworm != 1 else 0.0) + (1.0 if steril != 1 and age >= 6 else 0.0)

        stall_logit = (
            -0.35
            + 0.85 * math.log1p(age) / 3.0            # Older pets stall far longer!
            + (0.72 if age >= 60 else 0.0)             # Senior adoption barrier
            + 0.48 * is_mixed_dog                      # Kampung mixed-breed bias
            + (0.38 if is_black_only else 0.0)         # Black-dog / black-cat syndrome
            + 0.34 * (maturity - 2)                    # Larger dogs harder to house in apartments
            + 0.78 * (health - 1)                      # Minor/serious injury increases wait & vet needs
            + 0.25 * (quantity - 1)                    # Group listings slower to adopt out
            + 0.22 * (1.0 if fee >= 150 else 0.0)      # High adoption fee friction
            - 0.32 * (1.0 if pet_type == 2 and age <= 6 else 0.0)  # Kittens adopted fast
            - 0.028 * (pawpularity - 45.0)             # Better photos genuinely speed adoption!
            - 0.48 * desc_len_norm                     # Thoughtful write-ups speed adoption
            - 0.26 * min(photo_amt, 5) / 5.0           # Multiple clear photos help
            - 0.28 * state_info["shelter_density"]     # Urban Klang Valley has deeper adopter pool
            - 0.42 * rescuer["network_strength"]       # Group-level rescuer effect!
            + 0.26 * (1.0 if (pet_type == 1 and color1 == 1 and age > 24) else 0.0)  # Nonlinear interaction
            + 0.22 * (1.0 if (health >= 2 and photo_amt <= 1) else 0.0)
            + rng.gauss(0.0, 0.72)                     # Honest aleatoric shelter adoption noise
        )

        # Map continuous latent stall score to ordinal AdoptionSpeed 0..4
        # Realistic PetFinder.my distribution: ~3% (0), ~21% (1), ~27% (2), ~22% (3), ~27% (4)
        if stall_logit < -1.85:
            adoption_speed = 0
            est_wait_days = 1
        elif stall_logit < -0.52:
            adoption_speed = 1
            est_wait_days = rng.randint(2, 7)
        elif stall_logit < 0.35:
            adoption_speed = 2
            est_wait_days = rng.randint(8, 30)
        elif stall_logit < 1.15:
            adoption_speed = 3
            est_wait_days = rng.randint(31, 90)
        else:
            adoption_speed = 4
            est_wait_days = rng.randint(100, 210)

        long_stay = 1 if adoption_speed >= 3 else 0

        # Realistic Malaysian shelter monthly care cost (RM)
        base_food_rm = (135.0 if pet_type == 1 else 85.0) * (0.75 + 0.25 * maturity)
        medical_rm = 0.0 if health == 1 else (240.0 if health == 2 else 680.0)
        preventive_rm = (55.0 if vacc != 1 else 0.0) + (25.0 if deworm != 1 else 0.0) + (140.0 if (steril != 1 and age >= 6) else 0.0)
        senior_rm = 110.0 if age >= 72 else 0.0
        monthly_care_rm = round((base_food_rm + medical_rm + preventive_rm * 0.5 + senior_rm) * quantity, 2)
        funding_goal_rm = round(max(45.0, min(1500.0, monthly_care_rm * (1.35 if long_stay else 0.85))), 0)

        pets.append({
            "PetID": f"PF{i + 1:05d}",
            "Type": pet_type,
            "Name": name or f"Rescue #{i + 1}",
            "Age": age,
            "Breed1": breed1,
            "Breed2": breed2,
            "BreedName": BREED_LABELS[breed1][0],
            "Gender": gender,
            "Color1": color1,
            "Color2": color2,
            "Color3": color3,
            "ColorName": COLOR_LABELS[color1],
            "MaturitySize": maturity,
            "FurLength": fur,
            "Vaccinated": vacc,
            "Dewormed": deworm,
            "Sterilized": steril,
            "Health": health,
            "Quantity": quantity,
            "Fee": fee,
            "State": state,
            "StateName": state_info["name"],
            "RescuerID": rescuer["RescuerID"],
            "IsShelter": 1 if rescuer["is_shelter"] else 0,
            "VideoAmt": video_amt,
            "PhotoAmt": photo_amt,
            "Description": desc,
            # Pawpularity & CV features
            "SubjectFocus": subject_focus,
            "Eyes": eyes,
            "Face": face,
            "Near": near,
            "Action": action_flag,
            "Accessory": accessory,
            "Group": group_flag,
            "Collage": collage,
            "Human": human,
            "Occlusion": occlusion,
            "Info": info_overlay,
            "Blur": blur_flag,
            "cv_sharpness": round(sharpness, 4),
            "cv_brightness": round(brightness, 4),
            "cv_contrast": round(contrast, 4),
            "cv_dynamic_range": round(dynamic_range, 4),
            "cv_warmth": round(warmth, 4),
            "cv_saturation": round(saturation, 4),
            "cv_center_salience": round(center_salience, 4),
            "cv_rule_of_thirds": round(rule_of_thirds, 4),
            "cv_edge_density": round(edge_density, 4),
            "cv_clutter_entropy": round(clutter_entropy, 4),
            "cv_dark_ratio": round(dark_ratio, 4),
            "cv_bright_ratio": round(bright_ratio, 4),
            "cv_aspect_score": round(aspect_score, 4),
            "cv_eye_contrast": round(eye_contrast, 4),
            "Pawpularity": pawpularity,
            # Targets & Economics
            "AdoptionSpeed": adoption_speed,
            "LongStay": long_stay,
            "EstWaitDays": est_wait_days,
            "MonthlyCareCostRM": monthly_care_rm,
            "FundingGoalRM": funding_goal_rm,
            "UnmetPreventiveCare": int(unmet_care),
            "data_source": "calibrated_petfinder_my_benchmark",
        })

    # 2. Generate 20,000 realistic fundraising interaction sessions for Causal Uplift & OPE
    # Policies logged with known exploration propensity so IPS/DR Off-Policy Evaluation is exact!
    ask_tiers = [5, 15, 35, 80]
    channels = ["petfinder_profile", "pawscore_studio", "whatsapp_share", "shelter_feed"]
    segments = ["casual_visitor", "pet_owner", "repeat_supporter", "corporate_matched"]

    sessions: List[Dict[str, Any]] = []
    n_sessions = 20000
    for s_idx in range(n_sessions):
        pet = pets[rng.randrange(n_pets)]
        seg = rng.choices(segments, weights=[0.44, 0.34, 0.14, 0.08], k=1)[0]
        chan = rng.choices(channels, weights=[0.38, 0.28, 0.20, 0.14], k=1)[0]
        is_mobile = 1 if rng.random() < 0.78 else 0
        hour_evening = 1 if rng.random() < 0.48 else 0
        # Visual twin similarity (meaningful when user came via PawScore Photo Studio or Pet Owner)
        twin_sim = _clamp(rng.gauss(0.82 if chan == "pawscore_studio" else 0.45, 0.14), 0.10, 0.99)
        session_depth = rng.randint(1, 8)
        prior_donations = 0 if seg != "repeat_supporter" else rng.randint(1, 5)
        income_idx = MALAYSIA_STATES[pet["State"]]["avg_donor_income_idx"]

        # Treatment assignment (randomized 50/50 control vs AI-personalized micro-sponsorship card)
        # Control = generic "Donate RM 50" button; Treatment = PawPulse itemized care + urgency + match
        treatment = 1 if rng.random() < 0.50 else 0
        ask_tier = rng.choice(ask_tiers) if treatment == 1 else 50
        has_csr_match = 1 if (treatment == 1 and (pet["LongStay"] == 1 or pet["Health"] >= 2) and rng.random() < 0.65) else 0

        # Realistic Malaysian digital fundraising conversion model (baseline ~1.6%, AI uplift ~4.5-7.5%)
        base_logit = (
            -4.15
            + (0.55 if seg == "pet_owner" else 1.05 if seg == "repeat_supporter" else 0.85 if seg == "corporate_matched" else 0.0)
            + (0.28 if chan == "pawscore_studio" else 0.18 if chan == "whatsapp_share" else 0.0)
            + 0.22 * math.log1p(session_depth)
            + 0.25 * (income_idx - 1.0)
            + 0.15 * hour_evening
            + 0.14 * (pet["Pawpularity"] - 45.0) / 25.0
            - 0.018 * ask_tier
        )
        # True heterogeneous causal uplift tau(x) of PawPulse AI mechanics
        tau = 0.0
        if treatment == 1:
            # Smaller frictionless RM 5 / 15 / 35 concrete care packs + long-stay urgency + Rescue Twin + CSR 1:1 match
            tier_fit = 0.72 if (ask_tier == 15 and seg in ("casual_visitor", "pet_owner")) else (
                0.85 if (ask_tier == 35 and seg in ("repeat_supporter", "corporate_matched")) else (
                    0.55 if ask_tier == 5 else 0.22
                )
            )
            urgency_hook = 0.65 * pet["LongStay"] + 0.58 * (pet["Health"] >= 2) + 0.28 * (pet["Age"] >= 60)
            twin_hook = 0.95 * max(0.0, twin_sim - 0.55) if seg in ("pet_owner", "repeat_supporter") else 0.20 * twin_sim
            csr_hook = 0.52 * has_csr_match
            tau = 0.35 + tier_fit + 0.55 * urgency_hook + twin_hook + csr_hook

        p_donate = _sigmoid(base_logit + tau)
        donated = 1 if rng.random() < p_donate else 0
        # Include 1:1 corporate sponsor match on verified donation when eligible
        user_paid_rm = float(ask_tier) if donated else 0.0
        sponsor_match_rm = float(min(ask_tier, 50)) if (donated and has_csr_match) else 0.0
        total_raised_rm = user_paid_rm + sponsor_match_rm

        sessions.append({
            "session_id": f"SES{s_idx + 1:06d}",
            "PetID": pet["PetID"],
            "RescuerID": pet["RescuerID"],
            "pet_type": pet["Type"],
            "pet_age": pet["Age"],
            "pet_health": pet["Health"],
            "pet_long_stay": pet["LongStay"],
            "pet_pawpularity": pet["Pawpularity"],
            "pet_monthly_cost_rm": pet["MonthlyCareCostRM"],
            "user_segment": seg,
            "channel": chan,
            "is_mobile": is_mobile,
            "hour_evening": hour_evening,
            "twin_similarity": round(twin_sim, 4),
            "session_depth": session_depth,
            "prior_donations": prior_donations,
            "income_idx": income_idx,
            "treatment": treatment,
            "ask_tier_rm": ask_tier,
            "has_csr_match": has_csr_match,
            "propensity": 0.50,
            "true_p_donate": round(p_donate, 5),
            "donated": donated,
            "user_paid_rm": user_paid_rm,
            "sponsor_match_rm": sponsor_match_rm,
            "total_raised_rm": total_raised_rm,
        })

    # 3. Generate 3,000 anti-abuse / bot-fraud events (92% legitimate, 8% adversarial attacks)
    abuse_events: List[Dict[str, Any]] = []
    for a_idx in range(3000):
        is_abuse = 1 if rng.random() < 0.085 else 0
        if not is_abuse:
            req_per_min = _clamp(rng.expovariate(0.45), 0.2, 12.0)
            dup_hash_count = 0 if rng.random() < 0.94 else 1
            dwell_ms = int(_clamp(rng.gauss(18500, 9500), 1800, 120000))
            payload_entropy = _clamp(rng.gauss(0.72, 0.11), 0.35, 0.98)
            ip_subnet_sessions = rng.randint(1, 3)
            unverified_match_attempts = 0
            ua_headless_score = _clamp(rng.gauss(0.06, 0.06), 0.0, 0.38)
            pledge_amt_rm = float(rng.choice([5, 15, 35, 80]))
            attack_type = "legitimate"
        else:
            attack_type = rng.choice(["click_farm_bot", "duplicate_image_spam", "csr_match_drainer", "api_scraper"])
            if attack_type == "click_farm_bot":
                req_per_min = rng.uniform(18.0, 120.0)
                dup_hash_count = rng.randint(0, 3)
                dwell_ms = rng.randint(80, 1100)
                payload_entropy = rng.uniform(0.10, 0.42)
                ip_subnet_sessions = rng.randint(6, 45)
                unverified_match_attempts = rng.randint(2, 12)
                ua_headless_score = rng.uniform(0.55, 0.99)
                pledge_amt_rm = 5.0
            elif attack_type == "duplicate_image_spam":
                req_per_min = rng.uniform(8.0, 40.0)
                dup_hash_count = rng.randint(4, 30)
                dwell_ms = rng.randint(400, 2600)
                payload_entropy = rng.uniform(0.15, 0.45)
                ip_subnet_sessions = rng.randint(2, 15)
                unverified_match_attempts = rng.randint(0, 4)
                ua_headless_score = rng.uniform(0.35, 0.90)
                pledge_amt_rm = 0.0
            elif attack_type == "csr_match_drainer":
                req_per_min = rng.uniform(6.0, 32.0)
                dup_hash_count = rng.randint(1, 6)
                dwell_ms = rng.randint(250, 2400)
                payload_entropy = rng.uniform(0.22, 0.55)
                ip_subnet_sessions = rng.randint(4, 28)
                unverified_match_attempts = rng.randint(4, 20)
                ua_headless_score = rng.uniform(0.45, 0.95)
                pledge_amt_rm = 50.0
            else:  # api_scraper or stealthy low-and-slow bot
                if rng.random() < 0.28:
                    # Stealthy low-and-slow bot deliberately mimicking human dwell time
                    req_per_min = rng.uniform(5.5, 16.0)
                    dup_hash_count = rng.randint(1, 3)
                    dwell_ms = rng.randint(1400, 7500)
                    payload_entropy = rng.uniform(0.42, 0.70)
                    ip_subnet_sessions = rng.randint(2, 6)
                    unverified_match_attempts = rng.randint(1, 3)
                    ua_headless_score = rng.uniform(0.24, 0.56)
                    pledge_amt_rm = 15.0
                else:
                    req_per_min = rng.uniform(30.0, 180.0)
                    dup_hash_count = rng.randint(0, 2)
                    dwell_ms = rng.randint(50, 650)
                    payload_entropy = rng.uniform(0.08, 0.35)
                    ip_subnet_sessions = rng.randint(3, 20)
                    unverified_match_attempts = rng.randint(0, 2)
                    ua_headless_score = rng.uniform(0.65, 0.99)
                    pledge_amt_rm = 0.0

        abuse_events.append({
            "event_id": f"SEC{a_idx + 1:05d}",
            "req_per_min": round(req_per_min, 2),
            "dup_hash_count": dup_hash_count,
            "dwell_ms": dwell_ms,
            "payload_entropy": round(payload_entropy, 4),
            "ip_subnet_sessions": ip_subnet_sessions,
            "unverified_match_attempts": unverified_match_attempts,
            "ua_headless_score": round(ua_headless_score, 4),
            "pledge_amt_rm": pledge_amt_rm,
            "attack_type": attack_type,
            "is_abuse": is_abuse,
        })

    return pets, sessions, abuse_events
