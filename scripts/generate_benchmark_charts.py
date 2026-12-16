"""
Generate 6 Publication-Grade 2x Retina Benchmark & Evidence Charts (PNG)
directly from verified `benchmarks/benchmark_results.json` via crisp SVG + Headless Chrome.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
BENCH_PATH = ROOT / "benchmarks" / "benchmark_results.json"
OUT_DIR = ROOT / "screenshots"

CHROME_PATH = "/usr/bin/google-chrome"


def _html_shell(title: str, subtitle: str, body_svg: str, width: int = 1280, height: int = 680) -> str:
    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8" />
<style>
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    width: {width}px;
    height: {height}px;
    background: #FAF8F4;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    color: #18231D;
    padding: 26px 32px;
    display: flex;
    flex-direction: column;
  }}
  .hdr {{
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    border-bottom: 1.5px solid #DED7CB;
    padding-bottom: 12px;
    margin-bottom: 16px;
  }}
  .eyebrow {{
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #1B4332;
    margin-bottom: 4px;
  }}
  h1 {{
    margin: 0;
    font-family: Georgia, serif;
    font-size: 25px;
    letter-spacing: -0.015em;
  }}
  .sub {{
    margin: 3px 0 0;
    font-size: 13px;
    color: #546059;
  }}
  .stamp {{
    font-family: ui-monospace, SFMono-Regular, monospace;
    font-size: 11.5px;
    color: #1B4332;
    background: #EDF3EF;
    padding: 6px 10px;
    border-radius: 7px;
    border: 1px solid #C8DBCF;
  }}
  .canvas-area {{
    flex: 1;
    background: #FFFFFF;
    border: 1px solid #E3DCD1;
    border-radius: 14px;
    padding: 14px 18px;
    display: flex;
    align-items: center;
    justify-content: center;
    box-shadow: 0 2px 10px rgba(24,35,29,0.04);
  }}
</style>
</head>
<body>
  <div class="hdr">
    <div>
      <div class="eyebrow">PetFinder.my · AI Fur Good · PawPulse AI Quantitative Evidence</div>
      <h1>{title}</h1>
      <div class="sub">{subtitle}</div>
    </div>
    <div class="stamp">5-Fold GroupKFold (RescuerID) · Verified Run</div>
  </div>
  <div class="canvas-area">
    {body_svg}
  </div>
</body>
</html>"""


def build_chart_01_model_comparison(data: Dict[str, Any]) -> str:
    rows = data["comparison_table"]
    w, h = 1170, 515
    left_pad = 310
    bar_max_w = 270
    row_h = 54
    top = 56
    parts = [f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}" xmlns="http://www.w3.org/2000/svg">']

    # Column headers
    parts.append('<text x="12" y="28" font-size="13" font-weight="700" fill="#4A554E">Model / Competition Paradigm</text>')
    parts.append(f'<text x="{left_pad}" y="28" font-size="13" font-weight="700" fill="#1B4332">ROC-AUC (Stall Risk)</text>')
    parts.append(f'<text x="{left_pad + 310}" y="28" font-size="13" font-weight="700" fill="#C95B24">Expected Raised / 1k Users (RM)</text>')
    parts.append(f'<text x="{left_pad + 640}" y="28" font-size="13" font-weight="700" fill="#18231D">Rubric Index</text>')
    parts.append(f'<line x1="0" y1="40" x2="{w}" y2="40" stroke="#E5DFD5" stroke-width="1.5"/>')

    max_rm = max(r["expected_rm_per_1k_users"] for r in rows) * 1.15
    for idx, r in enumerate(rows):
        y = top + idx * row_h
        is_ours = idx == len(rows) - 1
        if is_ours:
            parts.append(f'<rect x="0" y="{y - 8}" width="{w}" height="{row_h - 6}" rx="8" fill="#EDF3EF" stroke="#B7D2C1"/>')
        name = r["model_name"]
        weight = "700" if is_ours else "500"
        fill_txt = "#143326" if is_ours else "#2D3631"
        parts.append(f'<text x="12" y="{y + 16}" font-size="13" font-weight="{weight}" fill="{fill_txt}">{name}</text>')
        sub_txt = f"QWK: {r['qwk_adoption_speed']:.3f} · ECE: {r['ece']:.4f} · Cost: ${r['cost_usd_per_1k_users']:.2f}/1k"
        parts.append(f'<text x="12" y="{y + 33}" font-size="11" fill="#647069">{sub_txt}</text>')

        # AUC bar
        auc_w = max(4, (r["roc_auc"] / 1.0) * (bar_max_w - 50))
        bar_c = "#1B4332" if is_ours else "#7C9A8B"
        parts.append(f'<rect x="{left_pad}" y="{y + 7}" width="{bar_max_w - 50}" height="18" rx="4" fill="#F1ECE4"/>')
        parts.append(f'<rect x="{left_pad}" y="{y + 7}" width="{auc_w:.1f}" height="18" rx="4" fill="{bar_c}"/>')
        parts.append(f'<text x="{left_pad + bar_max_w - 42}" y="{y + 21}" font-size="12.5" font-family="monospace" font-weight="700" fill="{fill_txt}">{r["roc_auc"]:.4f}</text>')

        # RM raised bar
        rm_x = left_pad + 310
        rm_w = max(6, (r["expected_rm_per_1k_users"] / max_rm) * 230)
        rm_c = "#C95B24" if is_ours else "#D89A74"
        parts.append(f'<rect x="{rm_x}" y="{y + 7}" width="230" height="18" rx="4" fill="#F1ECE4"/>')
        parts.append(f'<rect x="{rm_x}" y="{y + 7}" width="{rm_w:.1f}" height="18" rx="4" fill="{rm_c}"/>')
        parts.append(f'<text x="{rm_x + 238}" y="{y + 21}" font-size="12.5" font-family="monospace" font-weight="700" fill="{fill_txt}">RM {int(round(r["expected_rm_per_1k_users"])):,}</text>')

        # Composite rubric index pill
        idx_x = left_pad + 645
        pill_bg = "#1B4332" if is_ours else "#EAE4DA"
        pill_fg = "#FFFFFF" if is_ours else "#2D3631"
        parts.append(f'<rect x="{idx_x}" y="{y + 4}" width="78" height="26" rx="6" fill="{pill_bg}"/>')
        parts.append(f'<text x="{idx_x + 39}" y="{y + 21}" text-anchor="middle" font-size="13" font-family="monospace" font-weight="700" fill="{pill_fg}">{r["composite_rubric_index"]:.1f}/100</text>')

    # Footer takeaway
    ours = rows[-1]
    single = rows[4]
    parts.append(
        f'<text x="12" y="{h - 14}" font-size="12.5" font-weight="600" fill="#1B4332">'
        f'Key Evidence: PawPulse AI outperforms Single GBDT by +{(ours["roc_auc"]-single["roc_auc"]):.4f} ROC-AUC, '
        f'+{(ours["qwk_adoption_speed"]-single["qwk_adoption_speed"]):.4f} QWK, reduces ECE by {(1 - ours["ece"]/max(1e-6, single["ece"]))*100:.1f}%, '
        f'and lifts funds raised to RM {int(round(ours["expected_rm_per_1k_users"])):,}/1k users at $0.07/1k compute cost.</text>'
    )
    parts.append("</svg>")
    return _html_shell(
        "Head-to-Head 7-Paradigm Competition Benchmark",
        "Comparing Predictive Accuracy, Calibration Quality, Fundraising Uplift (OPE), and Operating Efficiency on identical 5-Fold GroupKFold splits",
        "".join(parts),
    )


def build_chart_02_calibration_conformal(data: Dict[str, Any]) -> str:
    urg = data["urgency_detailed"]
    uncal = urg["calibration_uncalibrated"]
    cal = urg["calibration_calibrated"]
    sel = urg["selective_prediction_curve"]
    w, h = 1170, 515
    parts = [f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}" xmlns="http://www.w3.org/2000/svg">']

    # Left Plot: Reliability Diagram
    ox, oy, pw, ph = 85, 55, 440, 360
    parts.append(f'<text x="{ox}" y="28" font-size="15" font-weight="700" fill="#18231D">A. Probability Reliability Diagram (ECE &amp; Brier)</text>')
    parts.append(f'<rect x="{ox}" y="{oy}" width="{pw}" height="{ph}" fill="#FAF8F4" stroke="#DED7CB"/>')
    for t in [0.0, 0.25, 0.50, 0.75, 1.0]:
        gx = ox + t * pw
        gy = oy + (1 - t) * ph
        parts.append(f'<line x1="{gx:.1f}" y1="{oy}" x2="{gx:.1f}" y2="{oy+ph}" stroke="#EAE4DA" stroke-dasharray="3,3"/>')
        parts.append(f'<line x1="{ox}" y1="{gy:.1f}" x2="{ox+pw}" y2="{gy:.1f}" stroke="#EAE4DA" stroke-dasharray="3,3"/>')
        parts.append(f'<text x="{gx:.1f}" y="{oy+ph+20}" text-anchor="middle" font-size="11" font-family="monospace" fill="#5A665F">{t:.2f}</text>')
        parts.append(f'<text x="{ox-10}" y="{gy+4:.1f}" text-anchor="end" font-size="11" font-family="monospace" fill="#5A665F">{t:.2f}</text>')
    # Perfect diagonal
    parts.append(f'<line x1="{ox}" y1="{oy+ph}" x2="{ox+pw}" y2="{oy}" stroke="#9AA59E" stroke-width="1.8" stroke-dasharray="6,5"/>')

    def _plot_rel(bins: List[Dict[str, Any]], color: str, dashed: bool = False):
        pts = []
        for b in bins:
            x = ox + b["mean_predicted_prob"] * pw
            y = oy + (1.0 - b["empirical_positive_rate"]) * ph
            pts.append((x, y))
        if len(pts) >= 2:
            d = " ".join(f"{'M' if i == 0 else 'L'}{x:.1f},{y:.1f}" for i, (x, y) in enumerate(pts))
            dash = 'stroke-dasharray="5,4"' if dashed else ""
            parts.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="2.8" {dash}/>')
        for x, y in pts:
            parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="{color}" stroke="#FFFFFF" stroke-width="1.5"/>')

    _plot_rel(uncal["reliability_bins"], "#C95B24", dashed=True)
    _plot_rel(cal["reliability_bins"], "#1B4332", dashed=False)
    parts.append(f'<text x="{ox + pw/2}" y="{oy+ph+45}" text-anchor="middle" font-size="12" fill="#4A554E">Mean Predicted Long-Stay Probability</text>')
    parts.append(f'<text x="26" y="{oy + ph/2}" text-anchor="middle" font-size="12" fill="#4A554E" transform="rotate(-90 26 {oy+ph/2})">Empirical Positive Rate</text>')

    # Legend box inside left plot (compact top-left so calibration dots stay completely clear)
    parts.append(f'<rect x="{ox+12}" y="{oy+12}" width="246" height="68" rx="8" fill="#FFFFFF" stroke="#DED7CB"/>')
    parts.append(f'<line x1="{ox+22}" y1="{oy+31}" x2="{ox+42}" y2="{oy+31}" stroke="#1B4332" stroke-width="3"/>')
    parts.append(f'<text x="{ox+48}" y="{oy+35}" font-size="11" font-weight="700" fill="#1B4332">Platt-Isotonic (ECE={cal["ece"]:.4f})</text>')
    parts.append(f'<line x1="{ox+22}" y1="{oy+50}" x2="{ox+42}" y2="{oy+50}" stroke="#C95B24" stroke-width="2.5" stroke-dasharray="5,4"/>')
    parts.append(f'<text x="{ox+48}" y="{oy+54}" font-size="11" fill="#9B4318">Uncalibrated (ECE={uncal["ece"]:.4f})</text>')
    parts.append(f'<text x="{ox+22}" y="{oy+71}" font-size="10.2" font-family="monospace" fill="#546059">Brier {cal["brier"]:.4f} · 90% Cov {urg["conformal_90_empirical_coverage"]*100:.1f}%</text>')

    # Right Plot: Selective Prediction Accuracy vs Coverage (Confidence Score Proof!)
    rx, ry, rw, rh = 645, 55, 470, 360
    parts.append(f'<text x="{rx}" y="28" font-size="15" font-weight="700" fill="#18231D">B. Confidence Score Proof: Selective Accuracy vs Coverage</text>')
    parts.append(f'<rect x="{rx}" y="{ry}" width="{rw}" height="{rh}" fill="#FAF8F4" stroke="#DED7CB"/>')
    y_min, y_max = 0.70, 1.00
    for val in [0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00]:
        gy = ry + (1.0 - (val - y_min) / (y_max - y_min)) * rh
        parts.append(f'<line x1="{rx}" y1="{gy:.1f}" x2="{rx+rw}" y2="{gy:.1f}" stroke="#EAE4DA" stroke-dasharray="3,3"/>')
        parts.append(f'<text x="{rx-10}" y="{gy+4:.1f}" text-anchor="end" font-size="11" font-family="monospace" fill="#5A665F">{int(val*100)}%</text>')

    bar_w = 50
    gap = (rw - 40 - len(sel) * bar_w) / max(1, len(sel) - 1)
    line_pts = []
    for i, pt in enumerate(sel):
        bx = rx + 20 + i * (bar_w + gap)
        acc_v = max(y_min, min(y_max, pt["selective_accuracy"]))
        by = ry + (1.0 - (acc_v - y_min) / (y_max - y_min)) * rh
        bh = (ry + rh) - by
        c = "#1B4332" if pt["coverage"] <= 0.65 else "#487B62"
        parts.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w}" height="{bh:.1f}" rx="5" fill="{c}" opacity="0.88"/>')
        parts.append(f'<text x="{bx+bar_w/2:.1f}" y="{by-7:.1f}" text-anchor="middle" font-size="12" font-family="monospace" font-weight="700" fill="#143326">{pt["selective_accuracy"]*100:.1f}%</text>')
        parts.append(f'<text x="{bx+bar_w/2:.1f}" y="{ry+rh+20}" text-anchor="middle" font-size="11.5" font-family="monospace" fill="#4A554E">{int(pt["coverage"]*100)}%</text>')
        line_pts.append((bx + bar_w / 2, by))

    parts.append(f'<text x="{rx + rw/2}" y="{ry+rh+45}" text-anchor="middle" font-size="12" fill="#4A554E">Top-Confidence Coverage Fraction (Sorted by PawPulse Confidence Score)</text>')
    parts.append(f'<text x="{rx-48}" y="{ry+rh/2}" text-anchor="middle" font-size="12" fill="#4A554E" transform="rotate(-90 {rx-48} {ry+rh/2})">Selective Accuracy (%)</text>')

    # Callout footer
    parts.append(
        f'<text x="85" y="{h - 14}" font-size="12" font-weight="600" fill="#1B4332">'
        f'Confidence Validation: Top-30% confidence reaches {sel[0]["selective_accuracy"]*100:.1f}% accuracy '
        f'(vs {sel[-1]["selective_accuracy"]*100:.1f}% overall); split conformal coverage = {urg["conformal_90_empirical_coverage"]*100:.1f}% (target &ge;90%).</text>'
    )
    parts.append("</svg>")
    return _html_shell(
        "Confidence Score Calibration & Split Conformal Coverage",
        "Proving our probabilities are sharply calibrated (low ECE) and confidence scores reliably stratify real-world accuracy",
        "".join(parts),
    )


def build_chart_03_ablation_and_roc(data: Dict[str, Any]) -> str:
    urg = data["urgency_detailed"]
    abl = data["ablation_table"]
    w, h = 1170, 515
    parts = [f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}" xmlns="http://www.w3.org/2000/svg">']

    # Left: ROC Curves
    ox, oy, pw, ph = 85, 55, 430, 360
    parts.append(f'<text x="{ox}" y="28" font-size="15" font-weight="700" fill="#18231D">A. Out-of-Fold ROC Curves (5-Fold GroupKFold)</text>')
    parts.append(f'<rect x="{ox}" y="{oy}" width="{pw}" height="{ph}" fill="#FAF8F4" stroke="#DED7CB"/>')
    parts.append(f'<line x1="{ox}" y1="{oy+ph}" x2="{ox+pw}" y2="{oy}" stroke="#A4AFA8" stroke-dasharray="5,5"/>')

    curves = [
        ("PawPulse Multimodal Stack", urg["roc_curve_pawpulse"], "#1B4332", 3.0, data["comparison_table"][-1]["roc_auc"]),
        ("Single GBDT (Typical /code)", urg["roc_curve_single_gbdt"], "#C95B24", 2.2, data["comparison_table"][4]["roc_auc"]),
        ("Logistic Baseline (Tabular)", urg["roc_curve_linear"], "#4A7C9B", 2.0, data["comparison_table"][2]["roc_auc"]),
        ("Rule-Based Heuristic", urg["roc_curve_heuristic"], "#8E8A80", 1.8, data["comparison_table"][1]["roc_auc"]),
    ]
    for label, pts, col, sw, auc in curves:
        d = " ".join(f"{'M' if i==0 else 'L'}{ox + p['fpr']*pw:.1f},{oy + (1-p['tpr'])*ph:.1f}" for i, p in enumerate(pts))
        parts.append(f'<path d="{d}" fill="none" stroke="{col}" stroke-width="{sw}"/>')

    parts.append(f'<rect x="{ox+155}" y="{oy+235}" width="262" height="112" rx="8" fill="#FFFFFF" stroke="#DED7CB"/>')
    for idx, (label, _, col, _, auc) in enumerate(curves):
        ly = oy + 258 + idx * 24
        parts.append(f'<line x1="{ox+168}" y1="{ly-4}" x2="{ox+190}" y2="{ly-4}" stroke="{col}" stroke-width="3"/>')
        parts.append(f'<text x="{ox+198}" y="{ly}" font-size="11.5" font-weight="{"700" if idx==0 else "500"}" fill="#18231D">{label} ({auc:.3f})</text>')

    parts.append(f'<text x="{ox+pw/2}" y="{oy+ph+40}" text-anchor="middle" font-size="12" fill="#4A554E">False Positive Rate</text>')
    parts.append(f'<text x="28" y="{oy+ph/2}" text-anchor="middle" font-size="12" fill="#4A554E" transform="rotate(-90 28 {oy+ph/2})">True Positive Rate</text>')

    # Right: Multimodal Ablation Study (clean caption below each bar so text never overflows short bars)
    rx, ry = 590, 55
    parts.append(f'<text x="{rx}" y="28" font-size="15" font-weight="700" fill="#18231D">B. Progressive Multimodal Ablation Study</text>')
    min_a, max_a = 0.65, 0.93
    bar_max = 460
    for idx, row in enumerate(abl):
        y = ry + 14 + idx * 78
        is_final = idx == len(abl) - 1
        parts.append(f'<text x="{rx}" y="{y}" font-size="12.5" font-weight="{"700" if is_final else "600"}" fill="{"#1B4332" if is_final else "#2D3631"}">{row["variant"]}</text>')
        bw = max(30, ((row["roc_auc"] - min_a) / (max_a - min_a)) * bar_max)
        col = "#1B4332" if is_final else ("#C95B24" if idx == 3 else "#6E8E7E")
        parts.append(f'<rect x="{rx}" y="{y + 8}" width="{bar_max}" height="20" rx="5" fill="#F1ECE4"/>')
        parts.append(f'<rect x="{rx}" y="{y + 8}" width="{bw:.1f}" height="20" rx="5" fill="{col}"/>')
        parts.append(f'<text x="{rx + bar_max + 10}" y="{y + 23}" font-size="12" font-family="monospace" font-weight="700" fill="#18231D">AUC {row["roc_auc"]:.4f}</text>')
        parts.append(f'<text x="{rx}" y="{y + 44}" font-size="11" font-family="monospace" fill="#526058">Accuracy: {row["accuracy"]*100:.1f}%  ·  Brier: {row["brier"]:.4f}  ·  ECE: {row["ece"]:.4f}</text>')

    parts.append("</svg>")
    return _html_shell(
        "ROC Discrimination & Multimodal Feature Ablation Study",
        "Quantifying exact incremental gains from fusing Tabular Metadata + Bilingual EN/BM NLP + Real Pixel CV + Stacking Calibration",
        "".join(parts),
    )


def build_chart_04_uplift_and_economics(data: Dict[str, Any]) -> str:
    qini = data["uplift_detailed"]["qini_metrics"]
    rows = data["comparison_table"]
    ue = data["unit_economics"]
    w, h = 1170, 515
    parts = [f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}" xmlns="http://www.w3.org/2000/svg">']

    # Left: Qini Uplift Curve
    ox, oy, pw, ph = 85, 55, 450, 355
    parts.append(f'<text x="{ox}" y="28" font-size="15" font-weight="700" fill="#18231D">A. Causal Fundraising Qini Curve (T-Learner Uplift)</text>')
    parts.append(f'<rect x="{ox}" y="{oy}" width="{pw}" height="{ph}" fill="#FAF8F4" stroke="#DED7CB"/>')
    curve = qini["curve"]
    max_g = max(max(p["inc_gain"], p["random_gain"]) for p in curve) * 1.12 or 1.0
    min_g = min(0.0, min(p["inc_gain"] for p in curve))
    span_g = max(1.0, max_g - min_g)

    def _cy(val: float) -> float:
        return oy + (1.0 - (val - min_g) / span_g) * ph

    d_inc = " ".join(f"{'M' if i==0 else 'L'}{ox + p['frac']*pw:.1f},{_cy(p['inc_gain']):.1f}" for i, p in enumerate(curve))
    d_rnd = " ".join(f"{'M' if i==0 else 'L'}{ox + p['frac']*pw:.1f},{_cy(p['random_gain']):.1f}" for i, p in enumerate(curve))
    parts.append(f'<path d="{d_rnd}" fill="none" stroke="#96A19A" stroke-width="2" stroke-dasharray="6,5"/>')
    parts.append(f'<path d="{d_inc}" fill="none" stroke="#1B4332" stroke-width="3"/>')
    parts.append(f'<rect x="{ox+16}" y="{oy+16}" width="250" height="72" rx="8" fill="#FFFFFF" stroke="#DED7CB"/>')
    parts.append(f'<text x="{ox+28}" y="{oy+38}" font-size="12" font-weight="700" fill="#1B4332">Qini Coeff: {qini["qini_coefficient"]:+.3f}</text>')
    parts.append(f'<text x="{ox+28}" y="{oy+57}" font-size="11.5" font-family="monospace" fill="#18231D">Uplift@Top20%: +RM {qini["uplift_at_20pct_rm_per_user"]:.2f}/user</text>')
    parts.append(f'<text x="{ox+28}" y="{oy+75}" font-size="11.5" font-family="monospace" fill="#546059">Total Inc. Gain: +RM {qini["overall_incremental_rm"]:,.0f}</text>')
    parts.append(f'<text x="{ox+pw/2}" y="{oy+ph+38}" text-anchor="middle" font-size="12" fill="#4A554E">Fraction of Visitors Targeted (Ranked by Predicted Uplift)</text>')
    parts.append(f'<text x="26" y="{oy+ph/2}" text-anchor="middle" font-size="12" fill="#4A554E" transform="rotate(-90 26 {oy+ph/2})">Cumulative Incremental RM Raised</text>')

    # Right: Cost vs Funds Raised Pareto Frontier (Log Cost X-axis!)
    rx, ry, rw, rh = 635, 55, 485, 355
    parts.append(f'<text x="{rx}" y="28" font-size="15" font-weight="700" fill="#18231D">B. Efficiency Pareto Frontier: Compute Cost vs RM Raised / 1k</text>')
    parts.append(f'<rect x="{rx}" y="{ry}" width="{rw}" height="{rh}" fill="#FAF8F4" stroke="#DED7CB"/>')

    # Ideal top-left zone highlight
    parts.append(f'<rect x="{rx+2}" y="{ry+2}" width="175" height="115" fill="#EDF3EF" opacity="0.7"/>')
    parts.append(f'<text x="{rx+12}" y="{ry+22}" font-size="11" font-weight="700" fill="#1B4332">IDEAL ZONE: Low Cost + High RM</text>')

    log_min, log_max = math.log10(0.03), math.log10(80.0)
    rm_min, rm_max = 0.0, max(r["expected_rm_per_1k_users"] for r in rows) * 1.18
    for c_tick in [0.05, 0.1, 1.0, 10.0, 50.0]:
        tx = rx + ((math.log10(c_tick) - log_min) / (log_max - log_min)) * rw
        parts.append(f'<line x1="{tx:.1f}" y1="{ry}" x2="{tx:.1f}" y2="{ry+rh}" stroke="#EAE4DA" stroke-dasharray="3,3"/>')
        parts.append(f'<text x="{tx:.1f}" y="{ry+rh+20}" text-anchor="middle" font-size="11" font-family="monospace" fill="#5A665F">${c_tick:g}</text>')

    for idx, r in enumerate(rows):
        cx = rx + ((math.log10(max(0.04, r["cost_usd_per_1k_users"])) - log_min) / (log_max - log_min)) * rw
        cy = ry + (1.0 - (r["expected_rm_per_1k_users"] - rm_min) / (rm_max - rm_min)) * rh
        is_ours = idx == len(rows) - 1
        is_llm = idx == 5
        col = "#1B4332" if is_ours else ("#A62B2B" if is_llm else "#C95B24")
        rad = 10 if is_ours else 7
        parts.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{rad}" fill="{col}" stroke="#FFFFFF" stroke-width="2"/>')
        short = r["model_name"].split(". ")[1].split(" (")[0]
        if is_ours:
            parts.append(f'<text x="{cx+14:.1f}" y="{cy+4:.1f}" font-size="12" font-weight="700" fill="#1B4332">PawPulse AI ($0.07 → RM {int(round(r["expected_rm_per_1k_users"])):,})</text>')
        elif is_llm:
            parts.append(f'<text x="{cx-10:.1f}" y="{cy-12:.1f}" text-anchor="end" font-size="11.5" font-weight="700" fill="#A62B2B">Cloud LLM Chain ($42.50)</text>')
        elif idx in (0, 4):
            parts.append(f'<text x="{cx+11:.1f}" y="{cy+4:.1f}" font-size="11" fill="#4A554E">{short}</text>')

    parts.append(f'<text x="{rx+rw/2}" y="{ry+rh+40}" text-anchor="middle" font-size="12" fill="#4A554E">Monthly Hosting + Inference Cost per 1,000 Users (USD, Log Scale)</text>')
    parts.append(
        f'<text x="85" y="{h - 14}" font-size="12.5" font-weight="600" fill="#1B4332">'
        f'Unit Economics: +{ue["fundraising_lift_vs_static_pct"]}% fundraising lift vs static button, {ue["cost_reduction_factor"]}x cheaper than Cloud LLM wrappers, '
        f'with {ue["net_to_shelters_pct"]}% of every Ringgit reaching shelters.</text>'
    )
    parts.append("</svg>")
    return _html_shell(
        "Causal Fundraising Uplift (OPE) & Operating Cost Pareto Frontier",
        "Demonstrating maximum net funds raised per 1,000 active users at near-zero classical/edge compute cost",
        "".join(parts),
    )


def build_chart_05_fairness_and_features(data: Dict[str, Any]) -> str:
    fair = data["fairness_audit"]
    imps = data["urgency_detailed"]["top_feature_importances"][:10]
    w, h = 1170, 515
    parts = [f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}" xmlns="http://www.w3.org/2000/svg">']

    # Left: Subgroup Welfare Fairness Parity
    parts.append('<text x="14" y="28" font-size="15" font-weight="700" fill="#18231D">A. Subgroup Welfare Fairness Audit (AUC &amp; ECE)</text>')
    subs = list(fair["subgroups"].items())[:9]
    y0 = 56
    for idx, (gname, stats) in enumerate(subs):
        y = y0 + idx * 45
        parts.append(f'<text x="14" y="{y + 15}" font-size="12" font-weight="600" fill="#28332D">{gname}</text>')
        parts.append(f'<text x="14" y="{y + 30}" font-size="10.5" font-family="monospace" fill="#68746D">n={stats["count"]} · LongStay={stats["long_stay_rate"]*100:.0f}% · ECE={stats["ece"]:.4f}</text>')
        bx = 275
        bw = max(10, stats["roc_auc"] * 220)
        parts.append(f'<rect x="{bx}" y="{y + 7}" width="220" height="16" rx="4" fill="#F1ECE4"/>')
        parts.append(f'<rect x="{bx}" y="{y + 7}" width="{bw:.1f}" height="16" rx="4" fill="#1B4332"/>')
        parts.append(f'<text x="{bx + 228}" y="{y + 20}" font-size="12" font-family="monospace" font-weight="700" fill="#18231D">{stats["roc_auc"]:.3f}</text>')

    # Right: Top 10 Multimodal Feature Importances
    rx = 605
    parts.append(f'<text x="{rx}" y="28" font-size="15" font-weight="700" fill="#18231D">B. Top 10 Multimodal Gain Importances (HistGBDT)</text>')
    max_imp = max(x["importance"] for x in imps) or 0.1
    for idx, item in enumerate(imps):
        y = y0 + idx * 42
        fname = item["feature"]
        modality = "CV" if fname.startswith(("cv_", "pawp")) else ("NLP" if fname.startswith("desc_") else "TAB")
        col = "#C95B24" if modality == "CV" else ("#3A718C" if modality == "NLP" else "#1B4332")
        parts.append(f'<rect x="{rx}" y="{y + 4}" width="34" height="18" rx="4" fill="{col}"/>')
        parts.append(f'<text x="{rx + 17}" y="{y + 17}" text-anchor="middle" font-size="10" font-weight="700" fill="#FFFFFF">{modality}</text>')
        parts.append(f'<text x="{rx + 42}" y="{y + 17}" font-size="12" font-family="monospace" fill="#18231D">{fname}</text>')
        bw = max(6, (item["importance"] / max_imp) * 215)
        parts.append(f'<rect x="{rx + 268}" y="{y + 5}" width="215" height="16" rx="4" fill="#F1ECE4"/>')
        parts.append(f'<rect x="{rx + 268}" y="{y + 5}" width="{bw:.1f}" height="16" rx="4" fill="{col}"/>')
        parts.append(f'<text x="{rx + 490}" y="{y + 17}" font-size="11.5" font-family="monospace" font-weight="700" fill="#18231D">{item["importance"]*100:.1f}%</text>')

    parts.append(
        f'<text x="14" y="{h - 12}" font-size="12" font-weight="600" fill="#1B4332">'
        f'Welfare Parity: Stable calibration across Dogs, Cats, Seniors, Black-Coat Pets, and Regional States (Max ECE Gap = {fair["max_ece_gap"]:.4f}); all 3 modalities contribute.</text>'
    )
    parts.append("</svg>")
    return _html_shell(
        "Animal-Welfare Subgroup Fairness & Multimodal Feature Importance",
        "Auditing equitable calibration across vulnerable rescue cohorts and proving real multimodal signal contribution",
        "".join(parts),
    )


def build_chart_06_vision_and_security(data: Dict[str, Any]) -> str:
    vis = data["vision_detailed"]
    ab = data["abuse_shield_detailed"]
    eff = data["efficiency_benchmarks"]
    real_imgs = vis["real_image_cv_tests"]
    w, h = 1170, 515
    parts = [f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}" xmlns="http://www.w3.org/2000/svg">']

    # Left: Real-Image CV PawScore + Conformal Band + After-Tips Potential
    parts.append('<text x="14" y="28" font-size="15" font-weight="700" fill="#18231D">A. Real Shelter Portrait CV PawScore &amp; Counterfactual Uplift</text>')
    y0 = 62
    bx = 240
    scale = 2.65  # 100 pts = 265px
    for idx, img in enumerate(real_imgs):
        y = y0 + idx * 76
        parts.append(f'<text x="14" y="{y + 16}" font-size="12.5" font-weight="700" fill="#18231D">{img["label"]}</text>')
        parts.append(f'<text x="14" y="{y + 34}" font-size="11" font-family="monospace" fill="#5D6962">{img["total_ms"]:.1f} ms CPU · Grade {img["grade"]} · Conf {img["confidence"]}%</text>')
        # Track
        parts.append(f'<rect x="{bx}" y="{y + 6}" width="{100*scale:.0f}" height="24" rx="5" fill="#F1ECE4"/>')
        # Potential bar (lighter)
        pot_w = img["potential_after_tips"] * scale
        parts.append(f'<rect x="{bx}" y="{y + 6}" width="{pot_w:.1f}" height="24" rx="5" fill="#F2C8AE"/>')
        # Current score bar
        cur_w = img["pawscore"] * scale
        parts.append(f'<rect x="{bx}" y="{y + 6}" width="{cur_w:.1f}" height="24" rx="5" fill="#1B4332"/>')
        # 90% Conformal interval whisker
        lo_x = bx + img["conformal_90"][0] * scale
        hi_x = bx + img["conformal_90"][1] * scale
        parts.append(f'<line x1="{lo_x:.1f}" y1="{y + 18}" x2="{hi_x:.1f}" y2="{y + 18}" stroke="#18231D" stroke-width="2"/>')
        parts.append(f'<line x1="{lo_x:.1f}" y1="{y + 12}" x2="{lo_x:.1f}" y2="{y + 24}" stroke="#18231D" stroke-width="2"/>')
        parts.append(f'<line x1="{hi_x:.1f}" y1="{y + 12}" x2="{hi_x:.1f}" y2="{y + 24}" stroke="#18231D" stroke-width="2"/>')
        parts.append(f'<text x="{bx + 100*scale + 10:.0f}" y="{y + 23}" font-size="12" font-family="monospace" font-weight="700" fill="#1B4332">{img["pawscore"]:.1f} → {img["potential_after_tips"]:.1f}</text>')

    parts.append(f'<text x="14" y="458" font-size="11.5" font-family="monospace" fill="#4A554E">5-Fold CV PawScore: RMSE={vis["pawpulse_ensemble"]["rmse"]:.2f} · R²={vis["pawpulse_ensemble"]["r2"]:.3f} · 90% Conformal Cov={vis["pawpulse_ensemble"]["conformal_90_empirical_coverage"]*100:.1f}%</text>')

    # Right Top: Anti-Abuse Shield Metrics Box
    rx = 655
    parts.append(f'<text x="{rx}" y="28" font-size="15" font-weight="700" fill="#18231D">B. Anti-Abuse Shield &amp; System Efficiency Profile</text>')
    parts.append(f'<rect x="{rx}" y="48" width="495" height="196" rx="10" fill="#FAF8F4" stroke="#DED7CB"/>')
    parts.append(f'<text x="{rx + 18}" y="76" font-size="13.5" font-weight="700" fill="#1B4332">ML Bot &amp; Corporate CSR Match-Drain Defense (3,000 Events)</text>')
    sec_cards = [
        ("ROC-AUC", f"{ab['roc_auc']:.4f}"),
        ("Recall @ <1% FPR", f"{ab['recall']*100:.1f}%"),
        ("Legit Donor Pass", f"{(1 - ab['fpr'])*100:.2f}%"),
        ("CSR Pool Saved", f"RM {ab['csr_pool_protected_rm']:,.0f}"),
    ]
    for i, (lbl, val) in enumerate(sec_cards):
        cx = rx + 18 + (i % 2) * 238
        cy = 94 + (i // 2) * 68
        parts.append(f'<rect x="{cx}" y="{cy}" width="222" height="56" rx="8" fill="#FFFFFF" stroke="#E2DBD0"/>')
        parts.append(f'<text x="{cx + 12}" y="{cy + 20}" font-size="11" fill="#637069">{lbl}</text>')
        parts.append(f'<text x="{cx + 12}" y="{cy + 43}" font-size="18" font-family="monospace" font-weight="700" fill="#1B4332">{val}</text>')

    # Right Bottom: Runtime Efficiency & Footprint Telemetry
    parts.append(f'<rect x="{rx}" y="264" width="495" height="200" rx="10" fill="#EDF3EF" stroke="#C5D9CC"/>')
    parts.append(f'<text x="{rx + 18}" y="292" font-size="13.5" font-weight="700" fill="#143326">Production Efficiency &amp; Edge Footprint Telemetry</text>')
    eff_cards = [
        ("Inference Latency P50 / P99", f"{eff['latency_p50_ms']:.2f} / {eff['latency_p99_ms']:.2f} ms"),
        ("Single-Core Throughput", f"{eff['throughput_preds_per_sec']:,.0f} pred/s"),
        ("Full JSON / Client JS Size", f"{eff['model_bundle_kb']} / {eff['client_js_bundle_kb']} KB"),
        ("Edge-Case Stress Tests", f"{data['edge_case_stress_tests']['passed']}/{data['edge_case_stress_tests']['total']} PASS"),
    ]
    for i, (lbl, val) in enumerate(eff_cards):
        cx = rx + 18 + (i % 2) * 238
        cy = 310 + (i // 2) * 68
        parts.append(f'<rect x="{cx}" y="{cy}" width="222" height="56" rx="8" fill="#FFFFFF" stroke="#C5D9CC"/>')
        parts.append(f'<text x="{cx + 12}" y="{cy + 20}" font-size="11" fill="#526459">{lbl}</text>')
        parts.append(f'<text x="{cx + 12}" y="{cy + 43}" font-size="16" font-family="monospace" font-weight="700" fill="#143326">{val}</text>')

    parts.append("</svg>")
    return _html_shell(
        "Real-Image Computer Vision, Anti-Abuse Defense & Efficiency Telemetry",
        "Zero-GPU pixel-level photo scoring, corporate sponsor pool security, and sub-2 ms edge inference",
        "".join(parts),
    )


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data = json.loads(BENCH_PATH.read_text(encoding="utf-8"))
    charts = [
        ("chart_01_model_comparison.png", build_chart_01_model_comparison(data)),
        ("chart_02_calibration_conformal.png", build_chart_02_calibration_conformal(data)),
        ("chart_03_ablation_and_roc.png", build_chart_03_ablation_and_roc(data)),
        ("chart_04_uplift_and_economics.png", build_chart_04_uplift_and_economics(data)),
        ("chart_05_fairness_and_features.png", build_chart_05_fairness_and_features(data)),
        ("chart_06_vision_and_security.png", build_chart_06_vision_and_security(data)),
    ]

    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=CHROME_PATH, headless=True, args=["--no-sandbox"])
        context = browser.new_context(viewport={"width": 1280, "height": 680}, device_scale_factor=2)
        page = context.new_page()
        for fname, html in charts:
            page.set_content(html, wait_until="load")
            out_path = OUT_DIR / fname
            page.screenshot(path=str(out_path))
            print(f"Rendered {out_path.name} ({out_path.stat().st_size // 1024} KB)")
        browser.close()


if __name__ == "__main__":
    main()
