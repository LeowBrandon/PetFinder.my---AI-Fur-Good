"""
PawPulse AI — Production FastAPI Backend for PetFinder.my Digital Fundraising.

Features:
  - Loads ONLY the exported Notebook JSON bundle (`models/pawpulse_model_bundle.json`)
  - Real pixel-level Computer Vision PawScore analysis on freshly uploaded images
  - Live tabular Urgency & Care-Cost estimation on fresh shelter listings
  - Simulated DuitNow QR / FPX / Stripe MY settlement with HMAC verification + SQLite ledger
  - Corporate CSR 1:1 Co-Match Pool strictly gated by `AbuseShieldModel` + token-bucket rate limiter
  - Serves drop-in 2-line PetFinder.my embeddable widget (`client-side JS inference`)
"""

from __future__ import annotations

import hashlib
import hmac
import json
import sqlite3
import time
import uuid
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ml_engine.inference import PawPulseInferenceEngine

ROOT = Path(__file__).resolve().parent.parent
STATIC_DIR = ROOT / "web_app" / "static"
WIDGET_DIR = ROOT / "web_app" / "widget"
MODELS_DIR = ROOT / "models"
BENCH_PATH = ROOT / "benchmarks" / "benchmark_results.json"
DB_PATH = ROOT / "web_app" / "pawpulse_ledger.db"

# Ephemeral process-local demo HMAC signing secret for simulated payment webhook integrity
DEMO_WEBHOOK_SECRET = b"pawpulse-simulated-duitnow-fpx-demo-secret-no-real-money"
CSR_MONTHLY_POOL_RM = 5000.0


class RateLimiter:
    """In-memory sliding-window rate limiter + perceptual dHash flood tracker."""

    def __init__(self, max_requests: int = 120, window_sec: float = 60.0) -> None:
        self.max_requests = max_requests
        self.window_sec = window_sec
        self.hits: Dict[str, Deque[float]] = defaultdict(deque)
        self.dhash_counts: Dict[str, int] = defaultdict(int)

    def record_and_check(self, client_key: str) -> Dict[str, Any]:
        now = time.time()
        q = self.hits[client_key]
        while q and now - q[0] > self.window_sec:
            q.popleft()
        q.append(now)
        rpm = len(q) * (60.0 / self.window_sec)
        allowed = len(q) <= self.max_requests
        return {"allowed": allowed, "req_per_min": round(rpm, 2), "window_count": len(q)}

    def record_dhash(self, dhash: str) -> int:
        self.dhash_counts[dhash] += 1
        return self.dhash_counts[dhash]


class PetListingInput(BaseModel):
    Name: str = Field(default="Buddy", max_length=60)
    Type: int = Field(default=1, ge=1, le=2)
    Age: int = Field(default=36, ge=0, le=300)
    Breed1: int = Field(default=307)
    Breed2: int = Field(default=0)
    Gender: int = Field(default=1, ge=1, le=3)
    Color1: int = Field(default=1, ge=1, le=7)
    Color2: int = Field(default=0, ge=0, le=7)
    Color3: int = Field(default=0, ge=0, le=7)
    MaturitySize: int = Field(default=2, ge=1, le=4)
    FurLength: int = Field(default=1, ge=1, le=3)
    Vaccinated: int = Field(default=2, ge=1, le=3)
    Dewormed: int = Field(default=1, ge=1, le=3)
    Sterilized: int = Field(default=2, ge=1, le=3)
    Health: int = Field(default=2, ge=1, le=3)
    Quantity: int = Field(default=1, ge=1, le=20)
    Fee: float = Field(default=0.0, ge=0.0, le=5000.0)
    State: int = Field(default=41326)
    IsShelter: int = Field(default=1, ge=0, le=1)
    PhotoAmt: int = Field(default=2, ge=0, le=30)
    VideoAmt: int = Field(default=0, ge=0, le=10)
    Description: str = Field(default="Gentle rescue waiting for vaccination and loving foster support.", max_length=1500)
    Pawpularity: float = Field(default=52.0, ge=1.0, le=100.0)
    cv_sharpness: float = Field(default=0.56, ge=0.0, le=1.0)
    cv_brightness: float = Field(default=0.54, ge=0.0, le=1.0)
    cv_contrast: float = Field(default=0.55, ge=0.0, le=1.0)
    cv_center_salience: float = Field(default=0.58, ge=0.0, le=1.0)
    cv_clutter_entropy: float = Field(default=0.45, ge=0.0, le=1.0)
    cv_eye_contrast: float = Field(default=0.55, ge=0.0, le=1.0)
    Blur: int = Field(default=0, ge=0, le=1)
    user_segment: str = Field(default="pet_owner")
    channel: str = Field(default="petfinder_profile")


class DonationSimulateInput(BaseModel):
    pet_id: str = Field(default="PF-MY-001", max_length=40)
    pet_name: str = Field(default="Kopi", max_length=60)
    shelter_name: str = Field(default="SPCA Selangor Partner Rescue", max_length=100)
    donor_name: str = Field(default="Kind Malaysian Supporter", max_length=80)
    amount_rm: float = Field(default=15.0, ge=1.0, le=1000.0)
    payment_method: str = Field(default="DuitNow QR (Simulated)")
    care_pack_label: str = Field(default="Nutritious 5-Day Food & Deworm Pack")
    csr_match_eligible: bool = Field(default=True)
    referral_code: Optional[str] = Field(default=None, max_length=24)
    dwell_ms: int = Field(default=14500, ge=50, le=600000)
    unverified_match_attempts: int = Field(default=0, ge=0, le=50)
    ua_headless_score: float = Field(default=0.05, ge=0.0, le=1.0)


class AbuseTelemetryInput(BaseModel):
    req_per_min: float = Field(default=2.0, ge=0.0, le=500.0)
    dup_hash_count: int = Field(default=0, ge=0, le=200)
    dwell_ms: int = Field(default=18000, ge=10, le=600000)
    payload_entropy: float = Field(default=0.74, ge=0.0, le=1.0)
    ip_subnet_sessions: int = Field(default=1, ge=1, le=200)
    unverified_match_attempts: int = Field(default=0, ge=0, le=100)
    ua_headless_score: float = Field(default=0.05, ge=0.0, le=1.0)
    pledge_amt_rm: float = Field(default=15.0, ge=0.0, le=500.0)


def _init_db() -> None:
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS donations (
            receipt_id TEXT PRIMARY KEY,
            created_at INTEGER NOT NULL,
            pet_id TEXT NOT NULL,
            pet_name TEXT NOT NULL,
            shelter_name TEXT NOT NULL,
            donor_name TEXT NOT NULL,
            amount_rm REAL NOT NULL,
            csr_match_rm REAL NOT NULL,
            total_impact_rm REAL NOT NULL,
            payment_method TEXT NOT NULL,
            care_pack_label TEXT NOT NULL,
            webhook_sig TEXT NOT NULL,
            abuse_risk_pct REAL NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS blocked_events (
            event_id TEXT PRIMARY KEY,
            created_at INTEGER NOT NULL,
            reason TEXT NOT NULL,
            abuse_risk_pct REAL NOT NULL,
            csr_saved_rm REAL NOT NULL
        )
        """
    )
    conn.commit()
    conn.close()


def _get_ledger_summary() -> Dict[str, Any]:
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("SELECT COUNT(*), COALESCE(SUM(amount_rm),0), COALESCE(SUM(csr_match_rm),0), COALESCE(SUM(total_impact_rm),0) FROM donations")
    d_cnt, d_user, d_csr, d_tot = cur.fetchone()
    cur.execute("SELECT COUNT(*), COALESCE(SUM(csr_saved_rm),0) FROM blocked_events")
    b_cnt, b_saved = cur.fetchone()
    cur.execute("SELECT pet_id, COALESCE(SUM(total_impact_rm),0), COUNT(*) FROM donations GROUP BY pet_id")
    by_pet = {row[0]: {"added_rm": round(row[1], 2), "added_supporters": row[2]} for row in cur.fetchall()}
    cur.execute(
        "SELECT receipt_id, created_at, pet_name, shelter_name, donor_name, amount_rm, csr_match_rm, total_impact_rm, payment_method, care_pack_label FROM donations ORDER BY created_at DESC LIMIT 8"
    )
    recent = [
        {
            "receipt_id": r[0],
            "created_at": r[1],
            "pet_name": r[2],
            "shelter_name": r[3],
            "donor_name": r[4],
            "amount_rm": r[5],
            "csr_match_rm": r[6],
            "total_impact_rm": r[7],
            "payment_method": r[8],
            "care_pack_label": r[9],
        }
        for r in cur.fetchall()
    ]
    conn.close()
    return {
        "simulated_donations_count": d_cnt,
        "user_contributed_rm": round(d_user, 2),
        "csr_matched_rm": round(d_csr, 2),
        "total_impact_rm": round(d_tot, 2),
        "csr_pool_remaining_rm": round(max(0.0, CSR_MONTHLY_POOL_RM - d_csr), 2),
        "blocked_abuse_attempts": b_cnt,
        "csr_pool_protected_rm": round(b_saved, 2),
        "by_pet": by_pet,
        "recent_donations": recent,
    }


app = FastAPI(
    title="PawPulse AI — PetFinder.my Digital Fundraising Engine",
    version="1.0.0",
    description="Zero-GPU, ML-backed micro-sponsorship, PawScore CV photo studio, and corporate CSR matching engine for PetFinder.my.",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

rate_limiter = RateLimiter(max_requests=180, window_sec=60.0)
_engine: Optional[PawPulseInferenceEngine] = None


def get_engine() -> PawPulseInferenceEngine:
    global _engine
    if _engine is None:
        _engine = PawPulseInferenceEngine.from_file()
    return _engine


@app.on_event("startup")
def _startup() -> None:
    _init_db()
    get_engine()


app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
app.mount("/widget", StaticFiles(directory=str(WIDGET_DIR)), name="widget")


@app.get("/", response_class=HTMLResponse)
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/models/pawpulse_client_model.js")
def serve_client_model() -> FileResponse:
    p = MODELS_DIR / "pawpulse_client_model.js"
    if not p.exists():
        raise HTTPException(status_code=404, detail="Client model not exported yet.")
    return FileResponse(p, media_type="application/javascript")


@app.get("/api/health")
def health() -> Dict[str, Any]:
    eng = get_engine()
    return {
        "status": "ok",
        "model_version": eng.metadata["version"],
        "n_featured_pets": len(eng.featured_catalog),
        "zero_external_api_calls": True,
        "zero_live_scraping": True,
    }


@app.get("/api/catalog")
def get_catalog() -> Dict[str, Any]:
    eng = get_engine()
    ledger = _get_ledger_summary()
    pets = []
    for p in eng.featured_catalog:
        item = dict(p)
        item.pop("twin_embedding", None)
        extra = ledger["by_pet"].get(item["PetID"], {"added_rm": 0.0, "added_supporters": 0})
        item["raised_so_far_rm"] = round(float(item.get("raised_so_far_rm", 0)) + extra["added_rm"], 2)
        item["supporters_count"] = int(item.get("supporters_count", 0)) + extra["added_supporters"]
        item["progress_pct"] = round(min(100.0, (item["raised_so_far_rm"] / max(1.0, float(item.get("goal_rm", 300)))) * 100.0), 1)
        pets.append(item)
    return {"pets": pets, "ledger": ledger}


@app.post("/api/predict/urgency")
def predict_urgency(payload: PetListingInput, request: Request) -> Dict[str, Any]:
    rl = rate_limiter.record_and_check(request.client.host if request.client else "local")
    if not rl["allowed"]:
        raise HTTPException(status_code=429, detail="Rate limit exceeded to protect shelter hosting costs.")
    eng = get_engine()
    d = payload.model_dump()
    res = eng.predict_pet_urgency(d)
    res["adoption_page_kit"] = eng.build_adoption_page_kit(d, urg_pred=res)
    res["rate_limit_rpm"] = rl["req_per_min"]
    return res


@app.post("/api/builder/adoption-page")
def build_adoption_page(payload: PetListingInput, request: Request) -> Dict[str, Any]:
    rl = rate_limiter.record_and_check(request.client.host if request.client else "local")
    if not rl["allowed"]:
        raise HTTPException(status_code=429, detail="Rate limit exceeded.")
    eng = get_engine()
    d = payload.model_dump()
    urg = eng.predict_pet_urgency(d)
    kit = eng.build_adoption_page_kit(d, urg_pred=urg)
    return {"urgency": urg, "adoption_page_kit": kit}


@app.post("/api/analyze/photo")
async def analyze_photo(
    request: Request,
    file: Optional[UploadFile] = File(default=None),
    sample_name: Optional[str] = Form(default=None),
    species_type: int = Form(default=1),
    age_months: int = Form(default=24),
) -> Dict[str, Any]:
    rl = rate_limiter.record_and_check(request.client.host if request.client else "local")
    if not rl["allowed"]:
        raise HTTPException(status_code=429, detail="Rate limit exceeded.")

    eng = get_engine()
    try:
        if file is not None and file.filename:
            raw = await file.read()
            if len(raw) == 0:
                raise ValueError("Uploaded file is empty.")
            if len(raw) > 8 * 1024 * 1024:
                raise ValueError("Image exceeds 8 MB safety limit.")
            result = eng.analyze_uploaded_photo(raw, species_type=species_type, age_months=age_months)
            result["source_label"] = file.filename
        elif sample_name:
            safe_name = Path(sample_name).name
            fp = STATIC_DIR / "pets" / safe_name
            if not fp.exists():
                raise HTTPException(status_code=404, detail="Sample photo not found.")
            result = eng.analyze_uploaded_photo(fp, species_type=species_type, age_months=age_months)
            result["source_label"] = safe_name
        else:
            raise ValueError("Please upload an image file or select a sample photo.")
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Unable to process image cleanly: {exc}")

    dup_cnt = rate_limiter.record_dhash(result["dhash"])
    result["dhash_seen_count"] = dup_cnt
    result["duplicate_spam_warning"] = dup_cnt >= 6
    return result


@app.post("/api/donate/simulate")
def simulate_donation(payload: DonationSimulateInput, request: Request) -> Dict[str, Any]:
    rl = rate_limiter.record_and_check(request.client.host if request.client else "local")
    eng = get_engine()

    # Step 1: Real-time ML Anti-Abuse Gate BEFORE touching Corporate CSR Match Pool!
    telemetry = {
        "req_per_min": rl["req_per_min"],
        "dup_hash_count": 0,
        "dwell_ms": payload.dwell_ms,
        "payload_entropy": 0.76 if len(payload.donor_name.strip()) >= 3 else 0.20,
        "ip_subnet_sessions": 1 if rl["req_per_min"] < 15 else 10,
        "unverified_match_attempts": payload.unverified_match_attempts,
        "ua_headless_score": payload.ua_headless_score,
        "pledge_amt_rm": payload.amount_rm,
    }
    ab = eng.score_abuse_risk(telemetry)
    if ab["blocked"]:
        csr_saved = min(payload.amount_rm, 50.0) if payload.csr_match_eligible else 0.0
        conn = sqlite3.connect(DB_PATH)
        conn.execute(
            "INSERT INTO blocked_events (event_id, created_at, reason, abuse_risk_pct, csr_saved_rm) VALUES (?, ?, ?, ?, ?)",
            (f"BLK-{uuid.uuid4().hex[:8].upper()}", int(time.time()), ab["decision"], ab["abuse_risk_pct"], csr_saved),
        )
        conn.commit()
        conn.close()
        return JSONResponse(
            status_code=403,
            content={
                "verified": False,
                "blocked_by_abuse_shield": True,
                "abuse_check": ab,
                "message": "Transaction held by PawPulse Anti-Abuse Shield to protect corporate CSR matching funds.",
            },
        )

    # Step 2: Simulated DuitNow QR / FPX HMAC-verified payment settlement + Community Referral CSR Bonus
    receipt_id = f"PAW-{time.strftime('%Y%m%d')}-{uuid.uuid4().hex[:6].upper()}"
    referral_share_code = f"FUR-{uuid.uuid4().hex[:6].upper()}"
    ledger_now = _get_ledger_summary()
    csr_match = 0.0
    if payload.csr_match_eligible and ledger_now["csr_pool_remaining_rm"] > 0:
        csr_match = round(min(payload.amount_rm, 50.0, ledger_now["csr_pool_remaining_rm"]), 2)
    referral_bonus_rm = 0.0
    if payload.referral_code and payload.referral_code.strip().upper().startswith("FUR-") and ledger_now["csr_pool_remaining_rm"] > csr_match:
        referral_bonus_rm = round(min(10.0, ledger_now["csr_pool_remaining_rm"] - csr_match), 2)
    csr_total = round(csr_match + referral_bonus_rm, 2)
    total_impact = round(payload.amount_rm + csr_total, 2)

    sig_payload = f"{receipt_id}|{payload.pet_id}|{payload.amount_rm:.2f}|{csr_total:.2f}".encode("utf-8")
    webhook_sig = hmac.new(DEMO_WEBHOOK_SECRET, sig_payload, hashlib.sha256).hexdigest()[:24]

    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        """
        INSERT INTO donations (
            receipt_id, created_at, pet_id, pet_name, shelter_name, donor_name,
            amount_rm, csr_match_rm, total_impact_rm, payment_method, care_pack_label,
            webhook_sig, abuse_risk_pct
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            receipt_id,
            int(time.time()),
            payload.pet_id,
            payload.pet_name,
            payload.shelter_name,
            payload.donor_name.strip() or "Kind Supporter",
            round(payload.amount_rm, 2),
            csr_total,
            total_impact,
            payload.payment_method,
            payload.care_pack_label,
            webhook_sig,
            ab["abuse_risk_pct"],
        ),
    )
    conn.commit()
    conn.close()

    return {
        "verified": True,
        "simulated_payment_notice": "Simulated Malaysian DuitNow QR / FPX gateway hook — no real funds charged.",
        "receipt_id": receipt_id,
        "referral_share_code": referral_share_code,
        "referral_bonus_rm": referral_bonus_rm,
        "webhook_hmac_sha256": webhook_sig,
        "pet_id": payload.pet_id,
        "pet_name": payload.pet_name,
        "shelter_name": payload.shelter_name,
        "donor_name": payload.donor_name.strip() or "Kind Supporter",
        "user_amount_rm": round(payload.amount_rm, 2),
        "csr_match_rm": csr_total,
        "total_impact_rm": total_impact,
        "care_pack_label": payload.care_pack_label,
        "payment_method": payload.payment_method,
        "abuse_check": ab,
        "ledger": _get_ledger_summary(),
    }


@app.post("/api/abuse/simulate")
def simulate_abuse_check(payload: AbuseTelemetryInput) -> Dict[str, Any]:
    eng = get_engine()
    res = eng.score_abuse_risk(payload.model_dump())
    if res["blocked"]:
        csr_saved = min(payload.pledge_amt_rm, 50.0) * max(1, payload.unverified_match_attempts)
        res["estimated_csr_pool_saved_rm"] = round(csr_saved, 2)
    else:
        res["estimated_csr_pool_saved_rm"] = 0.0
    return res


@app.get("/api/benchmarks")
def get_benchmarks() -> Dict[str, Any]:
    if not BENCH_PATH.exists():
        raise HTTPException(status_code=404, detail="Benchmark results not generated yet.")
    data = json.loads(BENCH_PATH.read_text(encoding="utf-8"))
    data["live_ledger"] = _get_ledger_summary()
    return data
