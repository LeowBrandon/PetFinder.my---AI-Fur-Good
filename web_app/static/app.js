/* PawPulse AI Frontend Logic — connects cleanly to FastAPI + Client-Side Edge Model */
(function () {
  let catalogPets = [];
  let benchData = null;
  let activeFilter = "all";
  let selectedPetForModal = null;
  let selectedTierRm = 15;
  let selectedSamplePhoto = "shadow.jpg";
  let uploadedFileObj = null;

  const $ = (id) => document.getElementById(id);

  function switchTab(tabName) {
    document.querySelectorAll(".nav-tab").forEach((b) => {
      b.classList.toggle("active", b.dataset.tab === tabName);
    });
    document.querySelectorAll(".tab-panel").forEach((p) => {
      p.classList.toggle("active", p.id === `panel-${tabName}`);
    });
  }

  document.querySelectorAll(".nav-tab").forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  });

  $("hero-open-studio").addEventListener("click", () => {
    switchTab("studio");
    runStudioAnalysis();
  });

  $("hero-open-estimator").addEventListener("click", () => {
    switchTab("estimator");
    runEstimator();
  });

  document.querySelectorAll(".filter-chip[data-filter]").forEach((btn) => {
    btn.addEventListener("click", () => {
      activeFilter = btn.dataset.filter;
      document.querySelectorAll(".filter-chip[data-filter]").forEach((b) =>
        b.classList.toggle("active", b.dataset.filter === activeFilter)
      );
      renderCatalog();
    });
  });

  async function loadInitialData() {
    try {
      const [catRes, benRes] = await Promise.all([
        fetch("/api/catalog").then((r) => r.json()),
        fetch("/api/benchmarks").then((r) => r.json()),
      ]);
      catalogPets = catRes.pets || [];
      benchData = benRes;
      renderHeroKPIs(catRes.ledger, benRes);
      renderCatalog();
      renderLedger(catRes.ledger);
      renderBenchmarkTable(benRes);
      renderEconomics(10000);
      runAbusePreset("legit");
      updateWidgetFootprint();
    } catch (err) {
      console.error("Failed loading PawPulse data:", err);
    }
  }

  function renderHeroKPIs(ledger, ben) {
    if (ben && ben.unit_economics) {
      const ue = ben.unit_economics;
      $("kpi-raised-1k").textContent = `RM ${Math.round(ue.expected_gross_raised_rm_per_1k).toLocaleString()}`;
      $("kpi-lift-static").textContent = `+${ue.fundraising_lift_vs_static_pct}% lift vs static RM 50 button`;
      $("kpi-cost-1k").textContent = `$${ue.cost_breakdown_usd.total_monthly_cost_usd.toFixed(2)}`;
      $("kpi-margin").textContent = `${ue.net_to_shelters_pct}% net reaches shelters (${ue.cost_reduction_factor}x cheaper than LLM)`;
    }
    if (ledger) {
      $("kpi-csr-pool").textContent = `RM ${Math.round(ledger.csr_pool_remaining_rm).toLocaleString()}`;
    }
    if (ben && ben.urgency_detailed) {
      const auc = ben.urgency_detailed.binary_metrics.roc_auc;
      const lat = ben.efficiency_benchmarks.latency_p50_ms;
      const cov = (ben.urgency_detailed.conformal_90_empirical_coverage * 100).toFixed(1);
      $("kpi-auc").textContent = `${auc.toFixed(3)} AUC`;
      $("kpi-latency").textContent = `${lat} ms P50 · ${cov}% conformal coverage`;
    }
  }

  function renderCatalog() {
    const grid = $("pet-grid");
    const filtered = catalogPets.filter((p) => {
      if (activeFilter === "critical") return p.care_urgency_index >= 72;
      if (activeFilter === "dogs") return p.Type === 1;
      if (activeFilter === "cats") return p.Type === 2;
      return true;
    });

    grid.innerHTML = filtered
      .map((p) => {
        const isCrit = p.care_urgency_index >= 72;
        const ask = p.recommended_ask || { optimal_tier_rm: 15, csr_match_rm: 15 };
        const ageTxt = p.Age >= 12 ? `${(p.Age / 12).toFixed(1)} yrs` : `${p.Age} mos`;
        return `
        <article class="pet-card">
          <div class="pet-photo-wrap">
            <img src="${p.image_url}" alt="${p.Name} — ${p.BreedName} at ${p.ShelterName}" loading="lazy" />
            <span class="urgency-tag ${isCrit ? "critical" : ""}">${p.urgency_tier} · ${p.care_urgency_index}/100</span>
            <span class="paw-badge">PawScore ${p.Pawpularity}</span>
          </div>
          <div class="pet-body">
            <div class="pet-title-row">
              <h3>${p.Name}</h3>
              <span class="pet-wait">Waiting ${p.DaysWaiting} days</span>
            </div>
            <div class="pet-meta">${p.BreedName} · ${ageTxt} · ${p.ShelterName}, ${p.StateName}</div>
            <p class="pet-desc">${p.Description}</p>
            <div class="ml-readout">
              <div class="ml-readout-row">
                <span>Long-Stay Risk (90% CI)</span>
                <span class="mono">${p.long_stay_pct}% [${p.conformal_90_interval[0]}–${p.conformal_90_interval[1]}%]</span>
              </div>
              <div class="ml-readout-row">
                <span>Model Confidence · Care Need</span>
                <span class="mono">${p.confidence_score}% · RM ${p.monthly_care_rm}/mo</span>
              </div>
            </div>
            <div class="progress-wrap">
              <div class="progress-meta">
                <strong>RM ${p.raised_so_far_rm} raised</strong>
                <span>Goal RM ${p.goal_rm} · ${p.supporters_count} supporters</span>
              </div>
              <div class="progress-track">
                <div class="progress-fill" style="width:${p.progress_pct}%"></div>
              </div>
            </div>
            <div class="pet-cta-wrap">
              <div class="csr-note">
                ${ask.csr_match_rm > 0 ? `1:1 Corporate CSR Match active (+RM ${ask.csr_match_rm} on RM ${ask.optimal_tier_rm})` : "100% digital care allocation · zero shipping"}
              </div>
              <button class="btn btn-primary btn-sponsor-pet" data-pet-id="${p.PetID}">
                Sponsor RM ${ask.optimal_tier_rm} Care Pack for ${p.Name}
              </button>
            </div>
          </div>
        </article>`;
      })
      .join("");

    grid.querySelectorAll(".btn-sponsor-pet").forEach((btn) => {
      btn.addEventListener("click", () => {
        const pet = catalogPets.find((x) => x.PetID === btn.dataset.petId);
        if (pet) openDonateModal(pet);
      });
    });
  }

  function renderLedger(ledger) {
    if (!ledger) return;
    $("ledger-totals").textContent = `${ledger.simulated_donations_count} verified · RM ${ledger.total_impact_rm} total impact (RM ${ledger.csr_matched_rm} CSR matched) · ${ledger.blocked_abuse_attempts} bot attempts blocked`;
    const rows = $("ledger-rows");
    if (!ledger.recent_donations || !ledger.recent_donations.length) {
      rows.innerHTML = `<div style="font-size:13px; color:var(--ink-muted); padding:8px 0;">No simulated sponsorships recorded yet. Click any "Sponsor Care Pack" button above to test the full HMAC-verified DuitNow QR checkout and Canvas Digital Care Certificate flow!</div>`;
      return;
    }
    rows.innerHTML = ledger.recent_donations
      .map(
        (d) => `
      <div class="ledger-row">
        <div>
          <strong>${d.donor_name}</strong> sponsored <strong>${d.pet_name}</strong> (${d.shelter_name})
          <div style="font-size:12px; color:var(--ink-muted);">${d.care_pack_label} · ${d.payment_method} · <span class="mono">${d.receipt_id}</span></div>
        </div>
        <div class="mono" style="color:var(--brand-pine); text-align:right;">
          RM ${d.amount_rm}${d.csr_match_rm > 0 ? ` + RM ${d.csr_match_rm} CSR` : ""}<br />
          <span style="font-size:11.5px; color:var(--ink-muted);">Total RM ${d.total_impact_rm}</span>
        </div>
      </div>`
      )
      .join("");
  }

  /* ---- MODAL & DIGITAL CARE CERTIFICATE ---- */
  function openDonateModal(pet) {
    selectedPetForModal = pet;
    selectedTierRm = (pet.recommended_ask && pet.recommended_ask.optimal_tier_rm) || 15;
    $("modal-title").textContent = `Sponsor ${pet.Name} (${pet.ShelterName})`;
    $("modal-pet-summary").textContent = `${pet.Name} has a calibrated ${pet.long_stay_pct}% risk of waiting 90+ days (Confidence: ${pet.confidence_score}%). Choose an itemized purely digital care pack below:`;
    $("modal-checkout-step").style.display = "block";
    $("modal-receipt-step").style.display = "none";
    renderModalTiers();
    $("donate-modal").classList.add("open");
  }

  function renderModalTiers() {
    const tiers = [
      { rm: 5, desc: "2-Day Meal Bowl" },
      { rm: 15, desc: "5-Day Food + Deworm" },
      { rm: 35, desc: "Vet Booster / Senior Care" },
      { rm: 80, desc: "Spay / Recovery Sponsor" },
    ];
    $("modal-tier-grid").innerHTML = tiers
      .map(
        (t) => `
      <button type="button" class="tier-option ${t.rm === selectedTierRm ? "selected" : ""}" data-rm="${t.rm}">
        <div style="font-size:15px;">RM ${t.rm}</div>
        <div style="font-size:11px; font-weight:500; color:var(--ink-secondary); margin-top:2px;">${t.desc}</div>
      </button>`
      )
      .join("");

    $("modal-tier-grid").querySelectorAll(".tier-option").forEach((b) => {
      b.addEventListener("click", () => {
        selectedTierRm = Number(b.dataset.rm);
        renderModalTiers();
      });
    });

    const eligible = selectedTierRm >= 15 && selectedPetForModal && (selectedPetForModal.long_stay_pct >= 45 || selectedPetForModal.Health >= 2);
    const matchRm = eligible ? Math.min(selectedTierRm, 50) : 0;
    $("modal-csr-banner").textContent = matchRm > 0
      ? `Corporate CSR 1:1 Co-Match unlocked: Your RM ${selectedTierRm} + RM ${matchRm} Sponsor Match = RM ${selectedTierRm + matchRm} total shelter care!`
      : `Your RM ${selectedTierRm} goes directly toward ${selectedPetForModal ? selectedPetForModal.Name : "rescue"} food & vet supplies (upgrade to RM 15+ to unlock 1:1 CSR match).`;
  }

  $("modal-close").addEventListener("click", () => $("donate-modal").classList.remove("open"));
  $("btn-done-modal").addEventListener("click", () => $("donate-modal").classList.remove("open"));

  $("btn-confirm-donation").addEventListener("click", async () => {
    if (!selectedPetForModal) return;
    const eligible = selectedTierRm >= 15 && (selectedPetForModal.long_stay_pct >= 45 || selectedPetForModal.Health >= 2);
    const packMap = {
      5: "Warm Meal Bowl (2 Days)",
      15: "Nutritious 5-Day Food & Deworm Pack",
      35: "Vaccination / Senior Vet Care Pack",
      80: "Full Medical Recovery / Spay Sponsorship",
    };
    const body = {
      pet_id: selectedPetForModal.PetID,
      pet_name: selectedPetForModal.Name,
      shelter_name: selectedPetForModal.ShelterName,
      donor_name: $("donor-name-input").value || "Kind Supporter",
      amount_rm: selectedTierRm,
      payment_method: $("payment-method-input").value,
      care_pack_label: packMap[selectedTierRm] || "Digital Shelter Care Pack",
      csr_match_eligible: eligible,
      dwell_ms: 16200,
    };
    const res = await fetch("/api/donate/simulate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }).then((r) => r.json());

    if (!res.verified) {
      alert(res.message || "Blocked by Anti-Abuse Shield.");
      return;
    }

    $("modal-checkout-step").style.display = "none";
    $("modal-receipt-step").style.display = "block";
    $("receipt-summary").innerHTML = `
      <div class="ml-readout-row"><span>Verified Receipt ID</span><span class="mono">${res.receipt_id}</span></div>
      <div class="ml-readout-row"><span>Community Share Code (+RM 10 Friend CSR Bonus)</span><span class="mono" style="color:var(--accent-terra);">${res.referral_share_code || "FUR-ACTIVE"}</span></div>
      <div class="ml-readout-row"><span>HMAC-SHA256 Webhook Seal</span><span class="mono">${res.webhook_hmac_sha256}</span></div>
      <div class="ml-readout-row"><span>Total Shelter Impact</span><span class="mono" style="color:var(--brand-pine);">RM ${res.user_amount_rm} + RM ${res.csr_match_rm} CSR = RM ${res.total_impact_rm}</span></div>
      <div class="ml-readout-row"><span>Anti-Abuse Clearance</span><span class="mono">${res.abuse_check.decision} (${res.abuse_check.abuse_risk_pct}% risk)</span></div>
    `;
    drawCareCertificate(res);
    // Refresh live catalog & ledger
    const catRes = await fetch("/api/catalog").then((r) => r.json());
    catalogPets = catRes.pets || catalogPets;
    renderCatalog();
    renderLedger(catRes.ledger);
    renderHeroKPIs(catRes.ledger, benchData);
  });

  function drawCareCertificate(receipt) {
    const canvas = $("cert-canvas");
    const ctx = canvas.getContext("2d");
    const W = canvas.width, H = canvas.height;
    ctx.fillStyle = "#FAF8F4";
    ctx.fillRect(0, 0, W, H);
    ctx.strokeStyle = "#1B4332";
    ctx.lineWidth = 8;
    ctx.strokeRect(20, 20, W - 40, H - 40);
    ctx.strokeStyle = "#D8CFC0";
    ctx.lineWidth = 2;
    ctx.strokeRect(34, 34, W - 68, H - 68);

    ctx.fillStyle = "#1B4332";
    ctx.font = "700 18px sans-serif";
    ctx.fillText("PETFINDER.MY · PAWPULSE AI VERIFIED DIGITAL CARE CERTIFICATE", 64, 86);

    ctx.fillStyle = "#18231D";
    ctx.font = "700 40px Georgia, serif";
    ctx.fillText(`Thank you, ${receipt.donor_name}`, 64, 152);

    ctx.fillStyle = "#4A554E";
    ctx.font = "400 21px sans-serif";
    ctx.fillText(`You funded "${receipt.care_pack_label}" for rescue ${receipt.pet_name}`, 64, 202);
    ctx.fillText(`cared for by ${receipt.shelter_name}.`, 64, 236);

    ctx.fillStyle = "#EDF3EF";
    ctx.fillRect(64, 272, W - 128, 108);
    ctx.fillStyle = "#1B4332";
    ctx.font = "700 32px monospace";
    ctx.fillText(`Total Shelter Impact: RM ${receipt.total_impact_rm.toFixed(2)}`, 92, 322);
    ctx.font = "500 18px sans-serif";
    ctx.fillStyle = "#3A4E42";
    ctx.fillText(`Your Gift: RM ${receipt.user_amount_rm.toFixed(2)}   ·   Corporate 1:1 CSR Match: RM ${receipt.csr_match_rm.toFixed(2)}   ·   ${receipt.payment_method}`, 92, 358);

    ctx.fillStyle = "#6C7670";
    ctx.font = "500 12.5px monospace";
    ctx.fillText(`Receipt: ${receipt.receipt_id}  |  HMAC: ${receipt.webhook_hmac_sha256}  |  Zero-GPU Canvas ($0.00)`, 64, 444);
  }

  $("btn-download-cert").addEventListener("click", () => {
    const link = document.createElement("a");
    link.download = `pawpulse-care-certificate.png`;
    link.href = $("cert-canvas").toDataURL("image/png");
    link.click();
  });

  /* ---- TAB 2: PAWSCORE PHOTO STUDIO ---- */
  $("photo-file-input").addEventListener("change", (e) => {
    const f = e.target.files[0];
    if (!f) return;
    uploadedFileObj = f;
    selectedSamplePhoto = null;
    $("studio-preview").src = URL.createObjectURL(f);
    runStudioAnalysis();
  });

  document.querySelectorAll(".sample-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      uploadedFileObj = null;
      selectedSamplePhoto = btn.dataset.sample;
      $("studio-species").value = btn.dataset.sp;
      $("studio-age").value = btn.dataset.age;
      $("studio-preview").src = `/static/pets/${selectedSamplePhoto}`;
      runStudioAnalysis();
    });
  });

  $("btn-run-studio").addEventListener("click", runStudioAnalysis);

  async function runStudioAnalysis() {
    const fd = new FormData();
    fd.append("species_type", $("studio-species").value);
    fd.append("age_months", $("studio-age").value);
    if (uploadedFileObj) {
      fd.append("file", uploadedFileObj);
    } else {
      fd.append("sample_name", selectedSamplePhoto || "shadow.jpg");
    }

    const res = await fetch("/api/analyze/photo", { method: "POST", body: fd }).then((r) => r.json());
    if (res.detail) {
      $("studio-results-body").innerHTML = `<div class="status-pill block">${res.detail}</div>`;
      return;
    }

    const ps = res.pawscore_result;
    const diag = ps.diagnostics;
    $("studio-meta").textContent = `Source: ${res.source_label} (${res.dimensions}) · Inferred Coat: ${res.inferred_coat_color} · CPU Time: ${res.total_pipeline_ms} ms · dHash: ${res.dhash}`;

    const diagRows = [
      ["Focus & Sharpness", diag.sharpness_pct],
      ["Daylight Exposure Balance", diag.exposure_pct],
      ["Subject Framing & Close-Up", diag.framing_pct],
      ["Clean Background (Low Clutter)", diag.clean_background_pct],
      ["Eye Clarity & Catchlight", diag.eye_clarity_pct],
      ["Color Warmth", diag.warmth_pct],
    ];

    $("studio-results-body").innerHTML = `
      <div class="score-banner">
        <div>
          <div style="font-size:12px; font-weight:700; text-transform:uppercase; color:var(--brand-pine);">Calibrated PawScore</div>
          <div class="score-big">${ps.pawscore} <span style="font-size:20px;">/ 100 · Grade ${ps.grade}</span></div>
          <div style="font-size:12.5px; color:var(--ink-secondary); margin-top:4px;">
            90% Conformal Interval: <span class="mono">[${ps.conformal_90_interval[0]}, ${ps.conformal_90_interval[1]}]</span> · Confidence: <span class="mono">${ps.confidence_score}%</span>
          </div>
        </div>
        <div style="text-align:right;">
          <div style="font-size:12px; color:var(--ink-muted);">Potential After Tips</div>
          <div class="mono" style="font-size:24px; color:var(--accent-terra);">${ps.potential_score_after_tips}</div>
        </div>
      </div>

      <div class="bar-list">
        ${diagRows
          .map(
            ([lbl, val]) => `
          <div>
            <div class="bar-item-head"><span>${lbl}</span><span class="mono">${val}%</span></div>
            <div class="bar-track"><div class="bar-fill ${val < 48 ? "terra" : ""}" style="width:${Math.max(4, Math.min(100, val))}%"></div></div>
          </div>`
          )
          .join("")}
      </div>

      <h4 style="margin:0 0 8px; font-size:14px;">Counterfactual Photo Coaching (Shelter &amp; Owner Uplift)</h4>
      <div class="tip-list">
        ${ps.coaching_tips
          .map(
            (t) => `
          <div class="tip-item">
            <div class="tip-item-title">
              <span>${t.title}</span>
              ${t.expected_pawscore_gain > 0 ? `<span class="tip-gain">+${t.expected_pawscore_gain} PawScore</span>` : `<span class="tip-gain">Optimal</span>`}
            </div>
            <p>${t.rationale}</p>
          </div>`
          )
          .join("")}
      </div>

      <h4 style="margin:0 0 10px; font-size:14px;">Your Top 3 Rescue Twins Needing Support on PetFinder.my</h4>
      <div class="twin-list">
        ${res.rescue_twins
          .map(
            (tw) => `
          <div class="twin-card">
            <img src="${tw.image_url}" alt="${tw.Name}" />
            <div class="twin-card-body">
              <div style="display:flex; justify-content:space-between; align-items:center;">
                <strong>${tw.Name}</strong>
                <span class="mono" style="font-size:11.5px; color:var(--brand-pine);">${tw.twin_match_pct}% match</span>
              </div>
              <div style="font-size:11.5px; color:var(--ink-muted);">${tw.ShelterName} · Waiting ${tw.DaysWaiting}d</div>
              <button type="button" class="btn btn-primary btn-sm btn-sponsor-twin" data-pet-id="${tw.PetID}" style="margin-top:auto;">Sponsor RM 15</button>
            </div>
          </div>`
          )
          .join("")}
      </div>
    `;

    $("studio-results-body").querySelectorAll(".btn-sponsor-twin").forEach((b) => {
      b.addEventListener("click", () => {
        const pet = catalogPets.find((x) => x.PetID === b.dataset.petId);
        if (pet) openDonateModal(pet);
      });
    });
  }

  /* ---- TAB 3: FRESH LISTING URGENCY ESTIMATOR ---- */
  $("estimator-form").addEventListener("submit", (e) => {
    e.preventDefault();
    runEstimator();
  });

  async function runEstimator() {
    const payload = {
      Name: $("est-name").value,
      Type: Number($("est-type").value),
      Age: Number($("est-age").value),
      Breed1: Number($("est-breed").value),
      Color1: Number($("est-color").value),
      MaturitySize: Number($("est-maturity").value),
      Health: Number($("est-health").value),
      State: Number($("est-state").value),
      Vaccinated: Number($("est-vacc").value),
      Sterilized: Number($("est-steril").value),
      PhotoAmt: Number($("est-photos").value),
      Pawpularity: Number($("est-paw").value),
      Description: $("est-desc").value,
    };

    const res = await fetch("/api/predict/urgency", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }).then((r) => r.json());

    const ask = res.recommended_ask;
    const cb = res.care_breakdown_rm;
    $("estimator-results-body").innerHTML = `
      <div class="score-banner">
        <div>
          <div style="font-size:12px; font-weight:700; text-transform:uppercase; color:var(--brand-pine);">Predicted 90+ Day Stall Risk</div>
          <div class="score-big">${res.long_stay_pct}%</div>
          <div style="font-size:12.5px; color:var(--ink-secondary); margin-top:4px;">
            90% Conformal CI: <span class="mono">[${res.conformal_90_interval[0]}%, ${res.conformal_90_interval[1]}%]</span> · Confidence: <span class="mono">${res.confidence_score}%</span>
          </div>
        </div>
        <div style="text-align:right;">
          <div style="font-size:12px; color:var(--ink-muted);">Urgency Tier (${res.inference_ms} ms)</div>
          <div class="mono" style="font-size:18px; color:var(--accent-terra);">${res.urgency_tier}</div>
          <div style="font-size:12px; color:var(--ink-secondary);">Est. wait: ~${res.estimated_wait_days} days</div>
        </div>
      </div>

      <div class="ml-readout" style="margin-bottom:16px;">
        <div class="ml-readout-row"><span>Forecasted Monthly Shelter Care Cost</span><span class="mono">RM ${res.monthly_care_rm} / month</span></div>
        <div class="ml-readout-row"><span>Breakdown (Food / Medical / Vax-Spay / Senior)</span><span class="mono">RM ${cb.food_and_litter} / ${cb.medical_treatment} / ${cb.preventive_vax_spay} / ${cb.senior_support}</span></div>
        <div class="ml-readout-row"><span>Optimal Personalized Ask Tier (T-Learner Uplift)</span><span class="mono" style="color:var(--brand-pine);">RM ${ask.optimal_tier_rm}${ask.csr_match_rm ? ` (+RM ${ask.csr_match_rm} CSR Match)` : ""} · +${ask.incremental_uplift_pp}pp uplift</span></div>
      </div>

      <h4 style="margin:0 0 8px; font-size:14px;">Top Local Feature Drivers (Tree-Path Attribution)</h4>
      <div class="bar-list">
        ${res.top_drivers
          .map((d) => {
            const pct = Math.min(100, Math.max(8, Math.abs(d.contribution) * 140));
            const inc = d.direction === "increases_risk";
            return `
            <div>
              <div class="bar-item-head">
                <span>${d.label}</span>
                <span class="mono" style="color:${inc ? "var(--accent-terra)" : "var(--brand-pine)"};">${inc ? "+" : ""}${d.contribution} (${inc ? "raises stall risk" : "speeds adoption"})</span>
              </div>
              <div class="bar-track"><div class="bar-fill ${inc ? "terra" : ""}" style="width:${pct}%"></div></div>
            </div>`;
          })
          .join("")}
      </div>

      <h4 style="margin:14px 0 8px; font-size:14px;">Contextual Ask-Tier Expected Fundraising Comparison</h4>
      <div class="table-wrap">
        <table class="bench-table">
          <thead><tr><th>Digital Tier</th><th>CSR 1:1 Match</th><th>Pred. Conv.</th><th>Expected Raised / Visit</th></tr></thead>
          <tbody>
            ${ask.all_tiers
              .map(
                (t) => `
              <tr class="${t.tier_rm === ask.optimal_tier_rm ? "ours" : ""}">
                <td class="mono">RM ${t.tier_rm}</td>
                <td class="mono">RM ${t.csr_match_rm}</td>
                <td class="mono">${t.predicted_conversion_pct}%</td>
                <td class="mono">RM ${t.expected_raised_rm.toFixed(2)}</td>
              </tr>`
              )
              .join("")}
          </tbody>
        </table>
      </div>

      ${res.adoption_page_kit ? `
      <div style="margin-top:16px; padding-top:14px; border-top:1px solid var(--border-subtle);">
        <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:8px;">
          <h4 style="margin:0; font-size:14px;">Bilingual Adoption Page Builder (Zero-LLM · $0.00 Compute)</h4>
          <span class="status-pill allow">Listing Score ${res.adoption_page_kit.completeness_score}/100</span>
        </div>
        <div class="ml-readout" style="margin-bottom:10px;">
          <div style="font-size:11.5px; font-weight:700; color:var(--brand-pine); margin-bottom:3px;">ENGLISH ADOPTION BIO</div>
          <div style="font-size:12.5px; color:var(--ink-primary); margin-bottom:8px;">${res.adoption_page_kit.english_adoption_bio}</div>
          <div style="font-size:11.5px; font-weight:700; color:var(--brand-pine); margin-bottom:3px;">BAHASA MELAYU ADOPTION BIO</div>
          <div style="font-size:12.5px; color:var(--ink-primary);">${res.adoption_page_kit.malay_adoption_bio}</div>
        </div>
        <div class="tip-list" style="margin-bottom:0;">
          ${res.adoption_page_kit.optimization_checklist.slice(0, 2).map((c) => `
            <div class="tip-item">
              <div class="tip-item-title"><span>${c.item}</span><span class="tip-gain">${c.impact}</span></div>
            </div>`).join("")}
        </div>
      </div>` : ""}
    `;
  }

  /* ---- TAB 4: WIDGET PRESETS ---- */
  const widgetPresets = {
    kopi: { petName: "Kopi", type: 1, age: 84, health: 2, color1: 2, maturity: 3, pawpularity: 64, shelter: "SPCA Selangor Partner Rescue" },
    shadow: { petName: "Shadow", type: 1, age: 42, health: 2, color1: 1, maturity: 3, pawpularity: 39, shelter: "Klang Valley Rescuers" },
    oyen: { petName: "Oyen", type: 2, age: 36, health: 1, color1: 3, maturity: 2, pawpularity: 74, shelter: "KL Street Cat Sanctuary" },
  };

  document.querySelectorAll(".widget-preset").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".widget-preset").forEach((b) => b.classList.toggle("active", b === btn));
      const p = widgetPresets[btn.dataset.preset];
      const w = $("pawpulse-widget");
      Object.entries(p).forEach(([k, v]) => (w.dataset[k] = String(v)));
      if (window.PawPulseWidget) window.PawPulseWidget.renderWidget(w);
    });
  });

  function updateWidgetFootprint() {
    if (window.PawPulseClientModel) {
      const kb = (window.PawPulseClientModel.modelBytes / 1024).toFixed(1);
      $("widget-footprint-info").innerHTML = `
        <div class="ml-readout-row"><span>Client-Side Model Artifact Size</span><span class="mono">${kb} KB (gzipped ~${(kb * 0.28).toFixed(1)} KB)</span></div>
        <div class="ml-readout-row"><span>Server GPU / LLM API Calls Required</span><span class="mono" style="color:var(--brand-pine);">0 calls ($0.00 / 1,000 users)</span></div>
      `;
    }
  }

  /* ---- TAB 5: ECONOMICS, BENCHMARKS & ANTI-ABUSE ---- */
  $("econ-mau-slider").addEventListener("input", (e) => {
    const mau = Number(e.target.value);
    $("econ-mau-label").textContent = mau.toLocaleString();
    renderEconomics(mau);
  });

  function renderEconomics(mau) {
    if (!benchData || !benchData.unit_economics) return;
    const ue = benchData.unit_economics;
    const scale = mau / 1000.0;
    const grossRm = ue.expected_gross_raised_rm_per_1k * scale;
    const netRm = ue.net_to_shelters_rm_per_1k * scale;
    const pawCostUsd = ue.cost_breakdown_usd.total_monthly_cost_usd * scale;
    const llmCostUsd = ue.cloud_llm_alternative_cost_usd.total_monthly_cost_usd * scale;
    const savedUsd = llmCostUsd - pawCostUsd;
    $("econ-cards").innerHTML = `
      <div class="metric-tile highlight">
        <div class="metric-label">Expected Net to Shelters / Month</div>
        <div class="metric-value">RM ${Math.round(netRm).toLocaleString()}</div>
        <div class="metric-note">Gross RM ${Math.round(grossRm).toLocaleString()} minus 1.8% DuitNow/FPX &amp; compute</div>
      </div>
      <div class="metric-tile">
        <div class="metric-label">PawPulse Hosting + ML Compute</div>
        <div class="metric-value">$${pawCostUsd.toFixed(2)}</div>
        <div class="metric-note">RM ${(pawCostUsd * 4.45).toFixed(2)} / month total compute</div>
      </div>
      <div class="metric-tile">
        <div class="metric-label">Typical Cloud LLM + Diffusion Wrapper</div>
        <div class="metric-value" style="color:var(--status-danger);">$${llmCostUsd.toFixed(0)}</div>
        <div class="metric-note">RM ${Math.round(llmCostUsd * 4.45).toLocaleString()} / month API bill</div>
      </div>
      <div class="metric-tile">
        <div class="metric-label">Shelter Compute Savings vs LLM Chain</div>
        <div class="metric-value" style="color:var(--brand-pine);">$${savedUsd.toFixed(0)}/mo</div>
        <div class="metric-note">${ue.cost_reduction_factor}x lower cost · funds ${Math.round((savedUsd * 4.45) / 15)} extra meal packs!</div>
      </div>
    `;
  }

  const abusePresets = {
    legit: { req_per_min: 1.8, dup_hash_count: 0, dwell_ms: 21400, payload_entropy: 0.78, ip_subnet_sessions: 1, unverified_match_attempts: 0, ua_headless_score: 0.04, pledge_amt_rm: 35 },
    clickbot: { req_per_min: 68.0, dup_hash_count: 2, dwell_ms: 290, payload_entropy: 0.19, ip_subnet_sessions: 19, unverified_match_attempts: 6, ua_headless_score: 0.88, pledge_amt_rm: 5 },
    dupspam: { req_per_min: 24.0, dup_hash_count: 18, dwell_ms: 820, payload_entropy: 0.24, ip_subnet_sessions: 9, unverified_match_attempts: 3, ua_headless_score: 0.67, pledge_amt_rm: 15 },
    csrdrain: { req_per_min: 19.5, dup_hash_count: 4, dwell_ms: 610, payload_entropy: 0.31, ip_subnet_sessions: 14, unverified_match_attempts: 11, ua_headless_score: 0.84, pledge_amt_rm: 50 },
  };

  document.querySelectorAll(".abuse-preset").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".abuse-preset").forEach((b) => b.classList.toggle("active", b === btn));
      runAbusePreset(btn.dataset.preset);
    });
  });

  async function runAbusePreset(key) {
    const p = abusePresets[key];
    const res = await fetch("/api/abuse/simulate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(p),
    }).then((r) => r.json());

    $("abuse-sim-output").innerHTML = `
      <div class="ml-readout-row">
        <span>Real-Time Decision (${res.inference_ms} ms)</span>
        <span class="status-pill ${res.blocked ? "block" : "allow"}">${res.decision}</span>
      </div>
      <div class="ml-readout-row"><span>Predicted Abuse Probability</span><span class="mono">${res.abuse_risk_pct}% (Block Threshold: ${res.threshold_pct}%)</span></div>
      <div class="ml-readout-row"><span>Telemetry Input</span><span class="mono">${p.req_per_min} req/m · ${p.dwell_ms}ms dwell · ${p.dup_hash_count} dHash dups · ${p.unverified_match_attempts} match probes</span></div>
      <div class="ml-readout-row"><span>Corporate CSR Pool Protected</span><span class="mono" style="color:var(--brand-pine);">RM ${res.estimated_csr_pool_saved_rm.toFixed(2)} saved</span></div>
    `;
  }

  function renderBenchmarkTable(ben) {
    if (!ben || !ben.comparison_table) return;
    $("bench-tbody").innerHTML = ben.comparison_table
      .map((r, idx) => {
        const isOurs = idx === ben.comparison_table.length - 1;
        return `
        <tr class="${isOurs ? "ours" : ""}">
          <td>${r.model_name}</td>
          <td class="mono">${r.roc_auc.toFixed(4)}</td>
          <td class="mono">${r.qwk_adoption_speed.toFixed(4)}</td>
          <td class="mono">${r.ece.toFixed(4)}</td>
          <td class="mono">${(r.selective_acc_50pct * 100).toFixed(1)}%</td>
          <td class="mono">${r.latency_p50_ms} ms</td>
          <td class="mono">$${r.cost_usd_per_1k_users.toFixed(2)}</td>
          <td class="mono">RM ${Math.round(r.expected_rm_per_1k_users).toLocaleString()}</td>
          <td class="mono">${r.net_compute_margin_pct.toFixed(2)}%</td>
        </tr>`;
      })
      .join("");
  }

  loadInitialData();
})();
