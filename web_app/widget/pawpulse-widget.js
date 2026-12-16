/* PawPulse AI Drop-In Embeddable Widget for PetFinder.my Listing Pages
 * Usage (2 lines of HTML on any PetFinder.my pet profile):
 *   <div id="pawpulse-widget" data-pet-name="Kopi" data-type="1" data-age="84" data-health="2" data-color1="2" data-shelter="SPCA Selangor"></div>
 *   <script src="/models/pawpulse_client_model.js"></script>
 *   <script src="/widget/pawpulse-widget.js"></script>
 * Runs 100% client-side in < 1 ms at $0.00/1,000 users inference cost!
 */
(function () {
  function renderWidget(el) {
    if (!el || !window.PawPulseClientModel) return;
    const pet = {
      Name: el.dataset.petName || "Kopi",
      Type: Number(el.dataset.type || 1),
      Age: Number(el.dataset.age || 84),
      Breed1: Number(el.dataset.breed1 || 307),
      Color1: Number(el.dataset.color1 || 2),
      Color2: Number(el.dataset.color2 || 0),
      MaturitySize: Number(el.dataset.maturity || 3),
      Health: Number(el.dataset.health || 2),
      Vaccinated: Number(el.dataset.vaccinated || 1),
      Dewormed: Number(el.dataset.dewormed || 1),
      Sterilized: Number(el.dataset.sterilized || 1),
      PhotoAmt: Number(el.dataset.photoAmt || 2),
      Pawpularity: Number(el.dataset.pawpularity || 58),
      Description: el.dataset.description || "Senior shelter rescue waiting for care sponsorship.",
      Shelter: el.dataset.shelter || "SPCA Selangor Partner Rescue",
    };

    const pred = window.PawPulseClientModel.scorePetClientSide(pet);
    const tier = pred.recommended_tier_rm;
    const matchText = pred.csr_match_eligible
      ? `1:1 Corporate CSR Match active (+RM ${Math.min(tier, 50)})`
      : "100% digital care pack — zero shipping overhead";

    el.innerHTML = `
      <div style="font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; background:#FFFFFF; border:1px solid #DDD6CA; border-radius:14px; padding:18px 20px; max-width:440px; box-shadow:0 4px 18px rgba(27,67,50,0.08); color:#1C1F1D;">
        <div style="display:flex; justify-content:space-between; align-items:center; gap:10px; margin-bottom:10px;">
          <span style="font-size:11px; font-weight:700; letter-spacing:0.06em; text-transform:uppercase; color:#1B4332;">PawPulse AI · Edge Widget</span>
          <span style="font-size:11px; font-family:ui-monospace,monospace; background:#EDF3EF; color:#1B4332; padding:3px 8px; border-radius:6px;">
            ${pred.client_inference_ms} ms · $0.00 compute
          </span>
        </div>
        <div style="font-family:Georgia,serif; font-size:19px; font-weight:700; margin-bottom:6px; color:#14281E;">
          Help ${pet.Name} while waiting for adoption
        </div>
        <p style="font-size:13px; line-height:1.45; color:#4A524D; margin:0 0 12px 0;">
          Our calibrated on-device model estimates a <strong>${pred.long_stay_pct}%</strong>
          <span style="font-size:12px; color:#6A736D;">(90% CI: ${pred.conformal_90_interval[0]}%–${pred.conformal_90_interval[1]}%, Conf: ${pred.confidence_score}%)</span>
          risk of waiting 90+ days at <strong>${pet.Shelter}</strong>.
        </p>
        <div style="display:flex; gap:8px; margin-bottom:12px;">
          ${[5, 15, 35, 80]
            .map(
              (amt) => `
            <button type="button" data-tier="${amt}" class="pw-tier-btn" style="flex:1; padding:8px 4px; border-radius:8px; border:1.5px solid ${
              amt === tier ? "#C95B24" : "#D6CFC3"
            }; background:${amt === tier ? "#FDF1EA" : "#FAF8F4"}; color:${
                amt === tier ? "#9B3D12" : "#2D332F"
              }; font-weight:700; font-size:13px; cursor:pointer;">
              RM ${amt}
            </button>`
            )
            .join("")}
        </div>
        <div style="font-size:12px; color:#1B4332; background:#EDF3EF; padding:7px 10px; border-radius:8px; margin-bottom:12px;">
          ${matchText}
        </div>
        <button type="button" class="pw-sponsor-cta" style="width:100%; background:#C95B24; color:#FFFFFF; border:none; border-radius:9px; padding:11px 14px; font-size:14px; font-weight:700; cursor:pointer;">
          Sponsor RM <span class="pw-selected-amt">${tier}</span> Digital Care Pack via DuitNow QR
        </button>
        <div class="pw-widget-status" style="font-size:12px; color:#1B4332; margin-top:8px; min-height:16px;"></div>
      </div>
    `;

    let selectedAmt = tier;
    const btns = el.querySelectorAll(".pw-tier-btn");
    const amtSpan = el.querySelector(".pw-selected-amt");
    const statusDiv = el.querySelector(".pw-widget-status");
    btns.forEach((b) => {
      b.addEventListener("click", () => {
        selectedAmt = Number(b.dataset.tier);
        amtSpan.textContent = String(selectedAmt);
        btns.forEach((other) => {
          const isSel = Number(other.dataset.tier) === selectedAmt;
          other.style.borderColor = isSel ? "#C95B24" : "#D6CFC3";
          other.style.background = isSel ? "#FDF1EA" : "#FAF8F4";
          other.style.color = isSel ? "#9B3D12" : "#2D332F";
        });
      });
    });

    el.querySelector(".pw-sponsor-cta").addEventListener("click", () => {
      const match = pred.csr_match_eligible ? Math.min(selectedAmt, 50) : 0;
      statusDiv.innerHTML = `<strong>Simulated Receipt Ready:</strong> RM ${selectedAmt}${
        match ? ` + RM ${match} CSR Match = RM ${selectedAmt + match}` : ""
      } routed to ${pet.Shelter}. (Zero server GPU used!)`;
    });
  }

  function initAll() {
    document.querySelectorAll("[data-pawpulse-widget], #pawpulse-widget").forEach(renderWidget);
  }

  window.PawPulseWidget = { renderWidget, initAll };
  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", initAll);
  } else {
    initAll();
  }
})();
