"""
Capture Live Interactive Application Screenshots (2x Retina PNG) using Playwright Headless Chrome.

Starts the real FastAPI production server locally, exercises every interactive feature on fresh inputs
(fresh image file upload, fresh tabular shelter listing, simulated DuitNow QR donation & Canvas
Digital Care Certificate, drop-in client-side widget, and ML Anti-Abuse bot block), and saves
clean evidence screenshots to `screenshots/`.
"""

from __future__ import annotations

import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "screenshots"
CHROME_PATH = "/usr/bin/google-chrome"
PORT = 8765
BASE_URL = f"http://127.0.0.1:{PORT}"


def wait_for_health(timeout_sec: float = 20.0) -> None:
    deadline = time.time() + timeout_sec
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"{BASE_URL}/api/health", timeout=2) as resp:
                if resp.status == 200:
                    return
        except Exception:
            time.sleep(0.3)
    raise RuntimeError("FastAPI server failed to start within timeout.")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # Reset demo SQLite ledger before capturing crisp fresh screenshots
    db_file = ROOT / "web_app" / "pawpulse_ledger.db"
    if db_file.exists():
        db_file.unlink()

    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "web_app.server:app", "--host", "127.0.0.1", "--port", str(PORT)],
        cwd=str(ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        wait_for_health()
        with sync_playwright() as p:
            browser = p.chromium.launch(executable_path=CHROME_PATH, headless=True, args=["--no-sandbox"])
            context = browser.new_context(viewport={"width": 1360, "height": 980}, device_scale_factor=2)
            page = context.new_page()

            def scroll_panel(selector: str) -> None:
                page.evaluate(
                    "(sel) => { const el = document.querySelector(sel); if (el) window.scrollTo(0, el.getBoundingClientRect().top + window.scrollY - 88); }",
                    selector,
                )
                page.wait_for_timeout(300)

            # 1. Landing Hero + Priority Shelter Sponsorship Feed
            page.goto(BASE_URL, wait_until="networkidle")
            page.wait_for_selector(".pet-card", timeout=10000)
            page.wait_for_timeout(450)
            page.screenshot(path=str(OUT_DIR / "app_01_shelter_feed.png"), full_page=False)
            print("Captured app_01_shelter_feed.png")

            # 2. Simulated DuitNow QR Checkout -> Verified HTML5 Canvas Digital Care Certificate
            page.locator(".btn-sponsor-pet").first.click()
            page.wait_for_selector("#donate-modal.open", timeout=5000)
            page.fill("#donor-name-input", "Mei Ling & SPCA Friends")
            page.click("#btn-confirm-donation")
            page.wait_for_selector("#modal-receipt-step", state="visible", timeout=8000)
            page.wait_for_timeout(400)
            page.screenshot(path=str(OUT_DIR / "app_02_checkout_certificate.png"), full_page=False)
            print("Captured app_02_checkout_certificate.png")
            page.click("#btn-done-modal")
            page.wait_for_timeout(250)

            # 3. PawScore Photo Studio — REAL fresh file upload via set_input_files!
            page.click("#tab-studio")
            page.wait_for_selector("#panel-studio.active")
            page.set_input_files("#photo-file-input", str(ROOT / "web_app" / "static" / "pets" / "shadow.jpg"))
            page.wait_for_selector("#studio-results-body .score-banner", timeout=8000)
            page.wait_for_timeout(400)
            scroll_panel("#panel-studio")
            page.screenshot(path=str(OUT_DIR / "app_03_photo_studio_twins.png"), full_page=False)
            print("Captured app_03_photo_studio_twins.png")

            # 4. New Shelter Listing Urgency Estimator & Zero-LLM Bilingual Adoption Page Builder
            page.click("#tab-estimator")
            page.wait_for_selector("#panel-estimator.active")
            page.click("#btn-run-estimator")
            page.wait_for_selector("#estimator-results-body .score-banner", timeout=8000)
            page.wait_for_timeout(350)
            scroll_panel("#panel-estimator")
            page.screenshot(path=str(OUT_DIR / "app_04_listing_estimator.png"), full_page=False)
            print("Captured app_04_listing_estimator.png")
            page.evaluate("""() => {
              const h4 = Array.from(document.querySelectorAll('#estimator-results-body h4'))
                .find(e => e.textContent.includes('Bilingual Adoption Page Builder'));
              if (h4) {
                const top = h4.getBoundingClientRect().top + window.scrollY - 130;
                window.scrollTo(0, Math.max(0, top));
              } else {
                window.scrollBy(0, 780);
              }
            }""")
            page.wait_for_timeout(250)
            page.screenshot(path=str(OUT_DIR / "app_04b_adoption_page_builder.png"), full_page=False)
            print("Captured app_04b_adoption_page_builder.png")

            # 5. Drop-In 2-Line PetFinder.my Client-Side Edge Widget
            page.click("#tab-widget")
            page.wait_for_selector("#panel-widget.active")
            page.wait_for_selector(".pw-sponsor-cta", timeout=5000)
            page.click(".pw-sponsor-cta")
            page.wait_for_timeout(300)
            scroll_panel("#panel-widget")
            page.screenshot(path=str(OUT_DIR / "app_05_embeddable_widget.png"), full_page=False)
            print("Captured app_05_embeddable_widget.png")

            # 6. Unit Economics, 7-Paradigm Benchmarks & Live ML Anti-Abuse Shield (blocking CSR drainer!)
            page.click("#tab-benchmarks")
            page.wait_for_selector("#panel-benchmarks.active")
            page.click('.abuse-preset[data-preset="csrdrain"]')
            page.wait_for_timeout(400)
            scroll_panel("#panel-benchmarks")
            page.screenshot(path=str(OUT_DIR / "app_06_economics_and_shield.png"), full_page=False)
            print("Captured app_06_economics_and_shield.png")

            # 7. Mobile Responsive View (390x844 iPhone viewport — 78% Malaysian mobile users!)
            mob_ctx = browser.new_context(viewport={"width": 390, "height": 844}, device_scale_factor=2)
            mob_page = mob_ctx.new_page()
            mob_page.goto(BASE_URL, wait_until="networkidle")
            mob_page.wait_for_selector(".pet-card", timeout=10000)
            mob_page.wait_for_timeout(350)
            mob_page.screenshot(path=str(OUT_DIR / "app_07_mobile_responsive.png"), full_page=False)
            print("Captured app_07_mobile_responsive.png")
            mob_ctx.close()

            browser.close()
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()


if __name__ == "__main__":
    main()
