"""Genere deux documents Word :
  - docs/AURA_article.docx : article court (publication TMLR/workshop).
  - docs/AURA_rapport.docx : rapport interne detaille.

Donnees lues depuis :
  - results/phase10a/phase10a_raw.csv, phase10a_agg.csv
  - results/phase10b/phase10b_agg.csv
  - results/phase11/phase11_raw.csv, phase11_agg.csv
  - results/phase12/phase12_raw.csv (si existe)
  - docs/figures/main_result.png
"""
from __future__ import annotations
import pathlib, csv
import numpy as np
import pandas as pd
from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

try:
    from lxml import etree as _ET
    import latex2mathml.converter as _l2m
    _MML2OMML_CANDIDATES = [
        r"C:/Program Files (x86)/Microsoft Office/root/Office16/MML2OMML.XSL",
        r"C:/Program Files/Microsoft Office/root/Office16/MML2OMML.XSL",
    ]
    _MML2OMML_XSL = None
    for _p in _MML2OMML_CANDIDATES:
        if pathlib.Path(_p).exists():
            _MML2OMML_XSL = _ET.XSLT(_ET.parse(_p))
            break
except Exception:
    _MML2OMML_XSL = None


def _tex_to_omml(tex: str):
    """LaTeX -> MathML -> OMML element (lxml). Returns None if unavailable."""
    if _MML2OMML_XSL is None:
        return None
    try:
        mathml = _l2m.convert(tex)
        return _MML2OMML_XSL(_ET.fromstring(mathml)).getroot()
    except Exception:
        return None


def _add_math(doc, tex: str, center: bool = True):
    """Add a display equation. Falls back to monospace ASCII if OMML unavailable."""
    omml = _tex_to_omml(tex)
    p = doc.add_paragraph()
    if center:
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    if omml is None:
        r = p.add_run(tex)
        r.font.name = "Cambria Math"
        r.font.size = Pt(12)
        return p
    omath_para = OxmlElement("m:oMathPara")
    omath_para.append(omml)
    p._p.append(omath_para)
    return p


def _inline_math(paragraph, tex: str):
    """Append an inline equation to an existing paragraph."""
    omml = _tex_to_omml(tex)
    if omml is None:
        r = paragraph.add_run(tex)
        r.font.name = "Cambria Math"
        return
    paragraph._p.append(omml)


ROOT = pathlib.Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
FIGURES = ROOT / "docs" / "figures"
OUT_ARTICLE = ROOT / "docs" / "AURA_article.docx"
OUT_REPORT = ROOT / "docs" / "AURA_rapport.docx"
OUT_ARTICLE.parent.mkdir(parents=True, exist_ok=True)


def _welch(a, b):
    from math import sqrt, erf
    from scipy.stats import t as _st_t
    a, b = np.asarray(a), np.asarray(b)
    mdiff = a.mean() - b.mean()
    se = sqrt(a.var(ddof=1)/len(a) + b.var(ddof=1)/len(b))
    t = mdiff / se
    sp = sqrt((a.var(ddof=1) + b.var(ddof=1))/2)
    d = mdiff / sp
    df = (a.var(ddof=1)/len(a) + b.var(ddof=1)/len(b))**2 / \
         ((a.var(ddof=1)/len(a))**2/(len(a)-1) + (b.var(ddof=1)/len(b))**2/(len(b)-1))
    p = 0.5 * (1 - erf(abs(t)/sqrt(2)))
    tcrit = float(_st_t.ppf(0.975, df))
    ci_lo = mdiff - tcrit * se
    ci_hi = mdiff + tcrit * se
    return dict(delta=mdiff, t=t, d=d, df=df, p=p, ci_lo=ci_lo, ci_hi=ci_hi)


# ---------- helpers de style ----------

def _set_cell_bg(cell, color_hex):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), color_hex)
    tc_pr.append(shd)


def _add_heading(doc, text, level=1):
    h = doc.add_heading(text, level=level)
    for run in h.runs:
        run.font.name = "Calibri"
        run.font.color.rgb = RGBColor(0, 0, 0)
    return h


import re as _re

_NR = r"(?![a-zA-Z])"  # right boundary: not followed by another letter (but underscore OK)
_WORD_SUBS = [
    (r"\blambda_max" + _NR, "λ_max"), (r"\blambda" + _NR, "λ"),
    (r"\brho_init" + _NR, "ρ_init"), (r"\brho_final" + _NR, "ρ_final"),
    (r"\brho_bar" + _NR, "ρ̄"), (r"\brho" + _NR, "ρ"),
    (r"\balpha" + _NR, "α"), (r"\bbeta" + _NR, "β"), (r"\bgamma" + _NR, "γ"),
    (r"\bdelta" + _NR, "δ"), (r"\bepsilon" + _NR, "ε"),
    (r"\beta_ctrl" + _NR, "η_ctrl"), (r"\beta_t" + _NR, "η_t"), (r"\beta" + _NR, "η"),
    (r"\bphi" + _NR, "φ"), (r"\bsigma" + _NR, "σ"), (r"\bpi_g" + _NR, "π_g"),
    (r"\bpi_x" + _NR, "π_x"), (r"\bpi" + _NR, "π"),
    (r"\bmu_eta" + _NR, "μ_η"), (r"\bmu" + _NR, "μ"),
    (r"\bnu" + _NR, "ν"), (r"\btau" + _NR, "τ"),
    (r"\binfinity\b", "∞"), (r"\binfty\b", "∞"),
    (r"\bg_bar\b", "ḡ"), (r"\bPi_\[", "Π_["),
]
_SIMPLE_SUBS = [
    (" * ", " · "),
    ("H x H", "H × H"), ("2H x 2H", "2H × 2H"),
    ("training x test", "training × test"),
    ("stationary x non-stationary", "stationary × non-stationary"),
    ("] x State", "] × State"), ("I x A", "I × A"),
    ("L_phi", "L_φ"),
    ("J_t^full", "J_tᶠᵘˡˡ"), ("λ_max^full", "λ_maxᶠᵘˡˡ"),
    ("λ_max^h", "λ_maxʰ"),
    (" <= ", " ≤ "), ("<=", "≤"),
    (" >= ", " ≥ "), (">=", "≥"),
    (" != ", " ≠ "),
    (" ~= ", " ≈ "), ("~=", "≈"),
    (" -> ", " → "), ("->", "→"),
    (" subset ", " ⊆ "),
    ("2 tasks x 2", "2 tasks × 2"), ("2 controllers x 10", "2 controllers × 10"),
    (" tasks x ", " tasks × "), (" x 10 seeds", " × 10 seeds"),
    ("] x Etat", "] × Etat"), ("train x test", "train × test"),
    (" taches x ", " taches × "), (" datasets x ", " datasets × "),
    (" reels x ", " reels × "), (" controleurs x ", " controleurs × "),
    ("stat x non-stat", "stat × non-stat"),
    ("sqrt(", "√("), ("+/-", "±"),
    ("tanh^2", "tanh²"), ("^2", "²"), ("^3", "³"), ("^T", "ᵀ"), ("^H", "ᴴ"),
    ("||", "‖"), ("...", "…"),
    ("_infty", "_∞"), ("in [0, 1]", "∈ [0, 1]"),
]


_SUB_DIGIT = str.maketrans("0123456789+-=()", "₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎")
_SUB_LETTER = {
    "a":"ₐ","e":"ₑ","h":"ₕ","i":"ᵢ","j":"ⱼ","k":"ₖ","l":"ₗ","m":"ₘ",
    "n":"ₙ","o":"ₒ","p":"ₚ","r":"ᵣ","s":"ₛ","t":"ₜ","u":"ᵤ","v":"ᵥ","x":"ₓ",
}
_SUP_DIGIT = str.maketrans("0123456789+-=()", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾")
_SUP_LETTER = {
    "a":"ᵃ","b":"ᵇ","c":"ᶜ","d":"ᵈ","e":"ᵉ","f":"ᶠ","g":"ᵍ","h":"ʰ",
    "i":"ⁱ","j":"ʲ","k":"ᵏ","l":"ˡ","m":"ᵐ","n":"ⁿ","o":"ᵒ","p":"ᵖ",
    "r":"ʳ","s":"ˢ","t":"ᵗ","u":"ᵘ","v":"ᵛ","w":"ʷ","x":"ˣ","y":"ʸ","z":"ᶻ",
    "A":"ᴬ","B":"ᴮ","D":"ᴰ","E":"ᴱ","G":"ᴳ","H":"ᴴ","I":"ᴵ","J":"ᴶ",
    "K":"ᴷ","L":"ᴸ","M":"ᴹ","N":"ᴺ","O":"ᴼ","P":"ᴾ","R":"ᴿ","T":"ᵀ",
    "U":"ᵁ","V":"ⱽ","W":"ᵂ",
}


def _to_superscript(s: str) -> str | None:
    out = []
    for ch in s:
        if ch.isdigit() or ch in "+-=()":
            out.append(ch.translate(_SUP_DIGIT))
        elif ch in _SUP_LETTER:
            out.append(_SUP_LETTER[ch])
        elif ch == "×":
            out.append("ˣ")
        elif ch in " _":
            continue  # flatten '_' and spaces inside a superscript
        else:
            return None
    return "".join(out)


def _sup_brace(m):
    r = _to_superscript(m.group(1))
    return r if r is not None else m.group(0)


def _to_subscript(s: str) -> str | None:
    """Return Unicode subscript form of s, or None if any char cannot be subscripted."""
    out = []
    for ch in s:
        if ch.isdigit() or ch in "+-=()":
            out.append(ch.translate(_SUB_DIGIT))
        elif ch.lower() in _SUB_LETTER:
            out.append(_SUB_LETTER[ch.lower()])
        elif ch == ",":
            out.append(",")  # keep comma as-is inside a subscript
        else:
            return None
    return "".join(out)


def _sub_brace(m):
    inner = m.group(1)
    r = _to_subscript(inner)
    return r if r is not None else m.group(0)


def _sub_token(m):
    tok = m.group(1)
    r = _to_subscript(tok)
    return r if r is not None else m.group(0)


def _prettify(text: str) -> str:
    """Replace ASCII math tokens with Unicode for prose paragraphs."""
    if not text:
        return text
    # First: word-boundary Greek letters so later patterns can refer to λ/β/etc.
    for pat, rep in _WORD_SUBS:
        text = _re.sub(pat, rep, text)
    # Then: simple operator substitutions
    for a, b in _SIMPLE_SUBS:
        text = text.replace(a, b)
    # Superscripts FIRST (so `^{d_y}` flattens cleanly before subscript pass)
    text = _re.sub(r"\^\{([^}]+)\}", _sup_brace, text)
    # Subscripts in braces: _{t-1}, _{ii}, _{t,i}, _{op}, _{t+1}, etc.
    text = _re.sub(r"_\{([A-Za-z0-9+\-,]+)\}", _sub_brace, text)
    # Subscripts short word tokens: _max, _min, _op, _t, _i, _1, _ii (no braces)
    text = _re.sub(r"_(max|min|op|out|init|final|ii|bar|peak|t|i|j|k|n|y|x|s|r|u|v|l|m|h|a|e|o|p|g|1|2|3|4|5|6|7|8|9|0)\b", _sub_token, text)
    # Fix comma-separated coord subscripts following an already-converted subscript letter
    text = text.replace("ₜ,ii", "ₜ,ᵢᵢ").replace("ₜ,i", "ₜ,ᵢ")
    # R + superscript -> ℝ
    text = _re.sub(r"\bR([⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ᴬ-ᵂᵀᴴᴵ-ᴾᴼᴿᵁⱽᵂᵃ-ᶻ]+)", r"ℝ\1", text)
    text = text.replace("R^H", "ℝᴴ").replace("ℝ^H", "ℝᴴ")
    # Contextual 'in' -> '∈' only in math contexts
    text = _re.sub(r"(?<=\S)\s+in\s+(?=\[|R\^|ℝ|\{|\(0,|E_stable\b|E\b|I\s)", " ∈ ", text)
    # Bare superscript letters/digits following R: R^dₓ -> ℝᵈˣ (one letter)
    text = _re.sub(r"\bR\^([A-Za-z])", lambda m: "ℝ" + (_SUP_LETTER.get(m.group(1), m.group(0))), text)
    # Minus sign: a space/bracket-minus-digit pattern often means a signed number
    text = _re.sub(r"(?<=[\s\(=\[])-(?=\d)", "−", text)
    # Numeric ranges "0 - 70" -> "0–70"
    text = _re.sub(r"(\d)\s*-\s*(\d)", r"\1–\2", text)
    # Math subtraction: X - Y between math-looking tokens -> X − Y
    _MATH_CH = r"[\w\)\]⁰¹²³⁴⁵⁶⁷⁸⁹₀₁₂₃₄₅₆₇₈₉ₐₑₕᵢⱼₖₗₘₙₒₚᵣₛₜᵤᵥₓᴬᴮᴰᴱᴳᴴᴵᴶᴷᴸᴹᴺᴼᴾᴿᵀᵁⱽᵂᵃᵇᶜᵈᵉᶠᵍʰⁱʲᵏˡᵐⁿᵒᵖʳˢᵗᵘᵛʷˣʸᶻαβγδεηθλμνπρστφχψω∞ℝℕℤℚ≤≥<>=≈∈]"
    text = _re.sub(rf"(?<={_MATH_CH})\s-\s(?={_MATH_CH}|\()", " − ", text)
    # tanh(.) -> tanh(·)
    text = text.replace("tanh(.)", "tanh(·)")
    # em-dash in title line
    text = text.replace("2026 - Preprint", "2026 — Preprint")
    return text


def _add_para(doc, text, bold=False, italic=False, size=11):
    p = doc.add_paragraph()
    pretty = _prettify(text)
    # Render **bold** inline markers as actual bold runs
    parts = _re.split(r"(\*\*[^*]+\*\*)", pretty)
    for part in parts:
        if not part:
            continue
        is_bold_span = part.startswith("**") and part.endswith("**")
        txt = part[2:-2] if is_bold_span else part
        r = p.add_run(txt)
        r.font.name = "Calibri"
        r.font.size = Pt(size)
        r.bold = bold or is_bold_span
        r.italic = italic
    return p


def _add_table(doc, headers, rows, widths=None):
    tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
    tbl.style = "Light Grid Accent 1"
    hdr = tbl.rows[0].cells
    for i, h in enumerate(headers):
        hdr[i].text = ""
        p = hdr[i].paragraphs[0]
        r = p.add_run(_prettify(h))
        r.bold = True; r.font.size = Pt(10); r.font.name = "Calibri"
        _set_cell_bg(hdr[i], "D9E2F3")
    for i, row in enumerate(rows):
        cells = tbl.rows[i + 1].cells
        for j, v in enumerate(row):
            cells[j].text = ""
            p = cells[j].paragraphs[0]
            r = p.add_run(_prettify(str(v)))
            r.font.size = Pt(10); r.font.name = "Calibri"
    if widths:
        for row in tbl.rows:
            for j, w in enumerate(widths):
                row.cells[j].width = Inches(w)
    return tbl


def _add_figure(doc, img_path, caption, width_in=6.2):
    doc.add_picture(str(img_path), width=Inches(width_in))
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = cap.add_run(_prettify(caption))
    r.italic = True; r.font.size = Pt(9); r.font.name = "Calibri"


# ---------- lecture donnees ----------

def load_data():
    d = {}
    d["p10a_raw"] = pd.read_csv(RESULTS / "phase10a" / "phase10a_raw.csv")
    d["p10a_agg"] = pd.read_csv(RESULTS / "phase10a" / "phase10a_agg.csv")
    d["p10b_agg"] = pd.read_csv(RESULTS / "phase10b" / "phase10b_agg.csv")
    d["p11_raw"] = pd.read_csv(RESULTS / "phase11" / "phase11_raw.csv")
    d["p11_agg"] = pd.read_csv(RESULTS / "phase11" / "phase11_agg.csv")
    p12 = RESULTS / "phase12" / "phase12_raw.csv"
    d["p12_raw"] = pd.read_csv(p12) if p12.exists() else None
    for k, p in [("p13", "phase13/phase13_raw.csv"),
                 ("p14", "phase14/phase14_raw.csv"),
                 ("p15", "phase15/phase15_raw.csv"),
                 ("p15b", "phase15bis/phase15bis_raw.csv"),
                 ("p16", "phase16/phase16_raw.csv"),
                 ("p17", "phase17/phase17_raw.csv"),
                 ("p18", "phase18/phase18_raw.csv")]:
        path = RESULTS / p
        d[k] = pd.read_csv(path) if path.exists() else None
    return d


# ---------- ARTICLE ----------

def make_article(doc_path, data):
    doc = Document()
    for s in doc.styles:
        pass
    section = doc.sections[0]
    section.left_margin = Inches(1); section.right_margin = Inches(1)
    section.top_margin = Inches(1); section.bottom_margin = Inches(1)

    # Title
    t = doc.add_paragraph()
    t.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = t.add_run("AURA: Controllable Edge-of-Chaos Dynamics for Recurrent Forecasting")
    r.bold = True; r.font.size = Pt(16); r.font.name = "Calibri"

    aut = doc.add_paragraph()
    aut.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = aut.add_run("Mamath Yacine NIANG\nDecember 2026 — Preprint")
    r.italic = True; r.font.size = Pt(10); r.font.name = "Calibri"

    # Abstract
    _add_heading(doc, "Abstract", level=2)
    _add_para(doc,
        "We introduce AURAv2, a recurrent architecture with a non-differentiable, "
        "detached adaptive gain controller driven by the volatility of the model's "
        "own output. The controller maintains the recurrent state at the edge of "
        "chaos (positive maximum Lyapunov exponent in 10 of 20 seeds) while a "
        "fixed-gain baseline remains strictly contractive. On a regime-switching "
        "benchmark with frozen recurrent weights, the entropy controller improves "
        "long-horizon forecasting RMSE by 38 percent (p = 0.003, Cohen d = 0.87, "
        "n = 20). The effect is reproduced with trainable W under BPTT (p = 0.024, "
        "d = 0.62, n = 20). A causal ablation against a random-perturbation "
        "controller of matched magnitude isolates the role of the signal: random "
        "gain motion does not improve over fixed (p = 0.11) and is dominated by "
        "entropy with d = 1.05 (p < 0.001). The benefit generalizes in direction "
        "to four forms of synthetic non-stationarity (discrete, continuous and "
        "chaotic-drifting regimes), with medium-to-large effect sizes (d = 0.57 to 0.76) but no individual task surviving a Benjamini-Hochberg-corrected FDR 0.05 on this 4-task family at n = 10. A scope-isolation "
        "experiment shows that non-stationarity in the training distribution is a "
        "necessary condition: with stationary training, the controller is "
        "significantly worse than fixed (d = -0.85 to -1.00). On four quasi-"
        "periodic real-world benchmarks (ETTh1/h2, ETTm1, SILSO sunspots), the "
        "architecture is outperformed by simple RNN and GRU baselines. On three "
        "real-world series with documented non-stationarity (NAB nyc_taxi, "
        "ambient-temperature and machine-temperature failures), the entropy "
        "controller ties fixed on one, trends positive non-significantly on a "
        "second, and loses significantly on a third (d = -0.81, p = 0.034). "
        "Against three modern Transformer forecasters (PatchTST, Informer, "
        "Autoformer), AURAv2-entropy beats PatchTST and is statistically "
        "indistinguishable from Informer and Autoformer on synthetic "
        "regime-switching, with roughly 100x fewer parameters and running on "
        "CPU; on real industrial-sensor data all three Transformers dominate "
        "AURAv2 by a factor of about 4 (d > 2.68, p < 1e-4), a gap that "
        "persists when AURAv2 is placed in the same direct-horizon protocol "
        "as the Transformers. We view this as a well-scoped positive result "
        "with a causal mechanism and a precisely delimited domain of validity.")

    # 1. Introduction
    _add_heading(doc, "1. Introduction", level=2)
    _add_para(doc,
        "Most practical recurrent neural networks (GRU, LSTM, and Echo State Networks) "
        "are explicitly designed to be contractive, with recurrent spectral radius "
        "strictly less than one. This choice guarantees stable gradients during "
        "backpropagation through time and avoids divergent hidden state trajectories. "
        "However, many real-world signals - weather, neural activity, regime-switching "
        "financial series - exhibit chaotic dynamics with positive Lyapunov exponents. "
        "An architecture that operates stably in a mildly chaotic regime may therefore "
        "represent such systems more faithfully than one restricted to contractive "
        "dynamics.")
    _add_para(doc,
        "We test this hypothesis with AURAv2 (Adaptive Unstable-Recurrent "
        "Architecture, version 2), a recurrent model equipped with an "
        "adaptive gain multiplier on its recurrent weights. The gain is updated by a "
        "lightweight, non-differentiable controller based on local signals (input "
        "novelty, prediction error, output volatility, or predictive uncertainty). "
        "Because the controller is detached from the backpropagation graph, its action "
        "cannot be absorbed by the gradient and can be studied in isolation.")
    _add_para(doc, "Our contributions are:")
    _add_para(doc,
        "  - An architecture (AURAv2) with pluggable detached gain controllers "
        "(fixed, novelty, error, hybrid, entropy, uncertainty, ratio, random).")
    _add_para(doc,
        "  - Statistical evidence (p = 0.003, d = 0.87 with frozen W; p = 0.024, "
        "d = 0.62 with trainable W, n = 20 seeds) that an entropy-driven controller "
        "significantly outperforms a fixed-gain baseline on long-horizon forecasting "
        "of a regime-switching signal.")
    _add_para(doc,
        "  - A causal ablation against a magnitude-matched random-gain controller "
        "(d = 1.05, p < 0.001) isolating the informativeness of the entropy signal "
        "from mere stochastic regularization.")
    _add_para(doc,
        "  - A generalization study across four synthetic non-stationary benchmarks "
        "(discrete and continuous frequency drift, chaotic parameter drift) showing "
        "that the effect holds in direction on all four tasks.")
    _add_para(doc,
        "  - A scope-isolation experiment identifying training-time non-stationarity "
        "as a necessary condition for the benefit; the controller is significantly "
        "harmful when training is stationary.")
    _add_para(doc,
        "  - A theoretical analysis linking the controller to Lyapunov-exponent "
        "evolution via a self-stabilizing feedback loop between output volatility "
        "and tanh non-saturation.")
    _add_para(doc,
        "  - A comparison against three modern Transformer forecasters "
        "(PatchTST, Informer, Autoformer) on both synthetic and real "
        "non-stationary data, and a protocol-matched direct-horizon AURAv2 "
        "control showing that the Transformer dominance on real industrial-"
        "sensor data persists under matched protocol, while the auto-regressive "
        "protocol is in fact an architectural advantage for AURAv2 itself on "
        "the synthetic regime-switching task (the gain controller operates "
        "step by step on the model's own volatility, a signal that only "
        "exists when predictions are emitted one at a time).")
    _add_para(doc,
        "  - An explicit, honest scope statement: on four quasi-periodic real "
        "benchmarks (ETTh1/h2, ETTm1, sunspots), AURAv2 is outperformed by vanilla "
        "RNN and GRU, and on three real-world non-stationary NAB series the "
        "entropy controller does not reproduce the synthetic benefit (one tie, "
        "one non-significant trend, one significant loss with d = -0.81). "
        "Against modern Transformer baselines, AURAv2 is competitive on "
        "synthetic structured non-stationarity but dominated on real "
        "industrial-sensor data. The method helps on recurrent, structured "
        "non-stationarity seen in training, not on periodic data, sparse "
        "anomaly-type ruptures, or long-range real industrial drift.")

    # 2. Model
    _add_heading(doc, "2. The AURAv2 architecture", level=2)
    _add_figure(doc, FIGURES / "architecture.png",
                "Figure 0. AURAv2 architecture. The recurrent core "
                "(blue) is standard: input x_t is combined with the "
                "previous hidden state h_{t-1} through a gated "
                "recurrent weight g_t W, with a slow-memory channel "
                "m_t (orange) providing a low-frequency trace. The "
                "readout maps [h_t ; m_t] to y_t. The novelty is the "
                "detached controller (red): it reads the output "
                "volatility s_t = |y_{t-1} - y_{t-2}| and adjusts the "
                "scalar gain g_t outside the autograd graph (dashed "
                "red). BPTT therefore cannot absorb the controller's "
                "action, and the controller's contribution can be "
                "isolated causally (Section 4.4).",
                width_in=6.6)
    _add_para(doc,
        "AURAv2 is a single-layer recurrent network with hidden size H = 64. Let x_t "
        "denote the input at step t and h_t the hidden state. The recurrence is:")
    _add_math(doc, r"\mathrm{pre}_t = g_t \cdot (W h_{t-1}) + U x_t + V m_{t-1}")
    _add_math(doc, r"h_t = \tanh(\mathrm{pre}_t)")
    _add_math(doc, r"m_t = (1 - \beta)\, m_{t-1} + \beta\, h_t")
    _add_math(doc, r"y_t = \mathrm{Readout}([h_t, m_t])")
    _add_para(doc,
        "Here g_t is a scalar gain, updated outside the autograd graph. The "
        "recurrent weight W is initialized orthogonal and rescaled to a target "
        "spectral radius rho. The slow trace m_t provides a low-pass memory channel.")

    _add_para(doc, "The pluggable controllers are:", bold=True)
    _add_para(doc, "  fixed       : g_t = g_0 (baseline).")
    _add_para(doc, "  novelty     : signal_t = |x_t - x_{t-1}| - ref.")
    _add_para(doc, "  error       : signal_t = |y_{t-1} - x_t| - ref.")
    _add_para(doc, "  hybrid      : average of novelty and error.")
    _add_para(doc,
        "  entropy     : signal_t = |y_{t-1} - y_{t-2}| - ref (output volatility, "
        "detached). This is the main controller studied below.")
    _add_para(doc,
        "Terminological note. We use 'entropy' as a compact label for this "
        "controller throughout the paper for historical consistency with the "
        "code base and prior drafts; strictly, the quantity it reads is the "
        "L1 first-difference of the output, i.e. output volatility, not an "
        "information-theoretic entropy. A reader for whom 'entropy' implies "
        "a Shannon-type quantity should substitute 'output-volatility "
        "controller' everywhere. The underlying mechanism (feedback from "
        "prediction variability to recurrent gain) is unchanged by the "
        "naming.", italic=True)
    _add_para(doc,
        "  uncertainty : signal_t = log sigma_{t-1} - ref (from a probabilistic head).")
    _add_para(doc,
        "  ratio       : signal_t = ref - out_vol / (in_vol + eps) (autoregulating).")
    _add_para(doc,
        "  random      : signal_t = eta_t where eta_t ~ N(0, sigma^2) (used as a "
        "causal ablation in Section 4.4).")
    _add_para(doc, "The gain update is")
    _add_math(doc, r"g_t = \mathrm{clip}\bigl(g_{t-1} + \eta \cdot \mathrm{signal}_t,\ [g_{\min}, g_{\max}]\bigr),")
    _add_para(doc,
        "with all terms detached. The crucial property is that BPTT cannot "
        "compensate for or absorb the controller's action.")

    # 3. Theoretical analysis (summary)
    _add_heading(doc, "3. Theoretical analysis", level=2)
    _add_para(doc,
        "We summarize three propositions. Full derivations are given in "
        "Appendix A; the upgrade of Proposition 2 from the deterministic "
        "averaged recursion to the stochastic process is proven in Appendix B.")
    _add_para(doc, "Proposition 1 (Jacobian decomposition).", bold=True)
    _add_para(doc,
        "The one-step Jacobian of the hidden dynamics is J_t = D_t * g_t * W, where "
        "D_t = diag(1 - tanh^2(pre_t)) is the tanh derivative. Since D_t is "
        "diagonal, its operator norm equals its largest entry, and submultiplicativity "
        "yields ||J_t||_op <= ||D_t||_op * g_t * ||W||_op. The operator norm "
        "governs the amplification of small perturbations one step at a time, "
        "while the spectral radius of the long-run product controls the maximum "
        "Lyapunov exponent (Proposition 3).")
    _add_para(doc, "Proposition 2 (Self-stabilizing feedback for entropy).", bold=True)
    _add_para(doc,
        "When the entropy controller is active, high output volatility raises g_t, "
        "which in turn produces larger pre-activations and saturates the tanh, "
        "reducing D_t. The reduction of D_t damps the output, which lowers the "
        "controller signal, which in turn lowers g_t. This closed loop is "
        "self-stabilizing: under weak regularity assumptions it admits a bounded "
        "fixed point where E[||D_t||_op * g_t * ||W||_op] stabilizes near 1, i.e. the "
        "edge of chaos.")
    _add_para(doc, "Proposition 3 (Lyapunov upper bound; mean-field approximation).",
              bold=True)
    _add_para(doc,
        "Submultiplicativity of the operator norm yields the exact upper "
        "bound")
    _add_math(doc, r"\lambda_{\max} \leq \log \rho(W) + \mathbb{E}[\log g_t] + \mathbb{E}[\log \|D_t\|_{\mathrm{op}}].")
    _add_para(doc,
        "Under the additional mean-field assumption that the top Lyapunov "
        "direction aligns on average with the top singular directions of W "
        "and is weakly correlated with the fluctuations of D_t and g_t, the "
        "bound becomes approximately tight:")
    _add_math(doc, r"\lambda_{\max} \approx \log \rho(W) + \mathbb{E}[\log g_t] + \mathbb{E}[\log \|D_t\|_{\mathrm{op}}].")
    _add_para(doc,
        "We measure the gap between the two-trajectory Benettin estimator "
        "and the mean-field formula empirically (typically under 0.05 nats "
        "per step, Appendix A.3, Remark). The controller shifts the right-"
        "hand side through the second and third terms.")

    # 4. Experiments
    _add_heading(doc, "4. Experiments", level=2)

    _add_heading(doc, "4.1 Setup", level=3)
    _add_para(doc,
        "We use the regime_switch synthetic benchmark (piecewise-sinusoidal signals "
        "with abrupt regime transitions) as our main testbed. Hidden size H = 64, "
        "window = 64, horizon = 100. Training: 20 epochs, patience 5, Adam, grad "
        "clip 1.0. Each configuration is run with 20 seeds for statistical power. "
        "Metric: auto-regressive RMSE at horizon 100 (RMSE_100).")
    _add_para(doc,
        "Statistical protocol. All reported p-values are one-sided Welch "
        "t-tests (fixed >= entropy on RMSE_100), with the direction fixed "
        "in advance from the pre-registered hypothesis. Effect sizes are "
        "Cohen's d with the pooled standard deviation. 95% confidence "
        "intervals on the mean difference (fixed minus entropy) are "
        "reported alongside the main tables (Section 4.2 and 4.3) using "
        "the Welch-Satterthwaite degrees of freedom; CIs on Cohen's d "
        "are obtained via Hedges's non-central t correction. For the "
        "multi-task generalization experiment (Section 4.5), where we "
        "test a controller on four tasks simultaneously, we additionally "
        "report Benjamini-Hochberg-adjusted q-values to control the "
        "false-discovery rate at level 0.05; both raw p and adjusted q "
        "are shown. All other tests in the paper are a single comparison "
        "per subsection and are therefore not adjusted. We distinguish "
        "between the exploratory Phase 10 (which selected the frozen-W "
        "spectral radius rho_init = 0.9 and the controller family) and "
        "the confirmatory Phases 11-12 (n = 20 seeds), as recommended in "
        "the pre-registration literature.")

    _add_heading(doc, "4.2 Main result: frozen W isolates the controller", level=3)
    _add_para(doc,
        "To cleanly separate the controller's contribution from what BPTT could "
        "achieve through weight learning, we freeze the recurrent matrix W at an "
        "orthogonal initialization rescaled to rho = 0.9. Only the input projection, "
        "memory projection, and readout are trained.")

    _add_figure(doc, FIGURES / "main_result.png",
                "Figure 1. Phase 10a (AURAv2, frozen W at rho = 0.9, n = 20). "
                "(a) Distribution of auto-regressive RMSE at horizon 100 across "
                "20 seeds for three controllers. Points are individual seeds; "
                "horizontal bars are medians, vertical bars are inter-quartile "
                "ranges, diamonds are means. The entropy controller outperforms "
                "the fixed-gain baseline with p = 0.003, Cohen d = 0.87 (strong). "
                "The hybrid controller (novelty + error) is intermediate and is "
                "shown for context. (b) Maximum Lyapunov exponent at convergence. "
                "Entropy is the only controller whose seeds cross lambda = 0 "
                "(10 of 20, dark points). Fixed and hybrid remain strictly "
                "contractive.",
                width_in=6.2)

    p10a_h100 = data["p10a_raw"]
    a = p10a_h100.loc[p10a_h100["controller"] == "fixed", "auto_rmse_h100"].to_numpy()
    b = p10a_h100.loc[p10a_h100["controller"] == "entropy", "auto_rmse_h100"].to_numpy()
    c = p10a_h100.loc[p10a_h100["controller"] == "hybrid", "auto_rmse_h100"].to_numpy()
    w_ae = _welch(a, b); w_ah = _welch(a, c)
    rows = [
        ["fixed",   20, f"{a.mean():.3f} +/- {a.std(ddof=1):.3f}",
         f"{(p10a_h100.loc[p10a_h100.controller=='fixed','lambda_max']>0).sum()}/20"],
        ["hybrid",  20, f"{c.mean():.3f} +/- {c.std(ddof=1):.3f}",
         f"{(p10a_h100.loc[p10a_h100.controller=='hybrid','lambda_max']>0).sum()}/20"],
        ["entropy", 20, f"{b.mean():.3f} +/- {b.std(ddof=1):.3f}",
         f"{(p10a_h100.loc[p10a_h100.controller=='entropy','lambda_max']>0).sum()}/20"],
    ]
    _add_para(doc, "Table 1. Phase 10a - frozen W, rho = 0.9, n = 20 seeds.", bold=True)
    _add_table(doc, ["Controller", "Seeds", "RMSE_100 (mean +/- std)", "Seeds with lambda>0"],
               rows, widths=[1.3, 0.8, 2.3, 1.6])

    _add_para(doc, "Table 2. Phase 10a Welch tests (one-sided, fixed minus X "
                   "on RMSE_100). 95% CI on Delta uses Welch-Satterthwaite df.",
              bold=True)
    rows2 = [
        ["fixed vs hybrid",  f"{w_ah['delta']:+.3f}",
         f"[{w_ah['ci_lo']:+.3f}, {w_ah['ci_hi']:+.3f}]",
         f"{w_ah['d']:+.2f} (medium)", f"{w_ah['p']:.3f}"],
        ["fixed vs entropy", f"{w_ae['delta']:+.3f}",
         f"[{w_ae['ci_lo']:+.3f}, {w_ae['ci_hi']:+.3f}]",
         f"{w_ae['d']:+.2f} (strong)", f"{w_ae['p']:.3f}"],
    ]
    _add_table(doc, ["Comparison", "Delta", "95% CI", "Cohen d", "p-value"],
               rows2, widths=[1.5, 0.9, 1.4, 1.2, 1.0])

    _add_heading(doc, "4.3 Does the effect survive trainable W?", level=3)
    _add_para(doc,
        "A natural concern is that freezing W artificially inflates the controller's "
        "role. We repeat the experiment with W trainable across four initial spectral "
        "radii (rho_init in {0.9, 1.1, 1.3, 1.5}), 3 seeds per cell (Phase 11), "
        "and then with n = 20 seeds at rho_init = 1.3 where the effect size was "
        "largest (Phase 12).")
    p11 = data["p11_raw"]
    rows3 = []
    for rho in sorted(p11["rho_init"].unique()):
        af = p11[(p11.controller == "fixed") & (p11.rho_init == rho)]["auto_rmse_h100"].to_numpy()
        ae = p11[(p11.controller == "entropy") & (p11.rho_init == rho)]["auto_rmse_h100"].to_numpy()
        w = _welch(af, ae)
        rhof_fixed = p11[(p11.controller == "fixed") & (p11.rho_init == rho)]["rho_final"].mean()
        rows3.append([f"{rho:.1f}", f"{w['delta']:+.3f}", f"{w['d']:+.2f}",
                      f"{w['p']:.3f}", f"{rhof_fixed:.2f}"])
    _add_para(doc, "Table 3. Phase 11 - W trainable, n = 3 seeds per cell.", bold=True)
    _add_table(doc, ["rho_init", "Delta RMSE_100 (f-e)", "Cohen d",
                     "p-value", "rho_final (fixed)"],
               rows3, widths=[0.9, 1.5, 1.0, 1.0, 1.4])
    _add_para(doc,
        "Phase 11 is a preliminary sweep at n = 3 per cell: effect sizes are "
        "suggestive (d = 0.19 to 1.11) but the small n means confidence intervals "
        "are wide and no cell reaches alpha = 0.05 individually. We selected the "
        "cell with the largest Cohen d (rho_init = 1.3) for a confirmation run at "
        "n = 20 (Phase 12 below). We also verify that rho_final stays very close "
        "to rho_init across all four cells, i.e. BPTT does not significantly reshape "
        "W away from its orthogonal initialization. This explains why the detached "
        "controller retains its role under BPTT.")

    if data["p12_raw"] is not None:
        p12 = data["p12_raw"]
        af = p12[p12.controller == "fixed"]["auto_rmse_h100"].to_numpy()
        ae = p12[p12.controller == "entropy"]["auto_rmse_h100"].to_numpy()
        w = _welch(af, ae)
        _add_para(doc, "Table 4. Phase 12 - confirmation at n = 20 seeds, "
                       "rho_init = 1.3, W trainable. CI on Delta: 95% Welch.",
                  bold=True)
        _add_table(doc, ["Controller", "n", "RMSE_100", "Delta (95% CI)",
                         "Cohen d", "p-value"],
                   [["fixed", len(af), f"{af.mean():.3f} +/- {af.std(ddof=1):.3f}",
                     "-", "-", "-"],
                    ["entropy", len(ae), f"{ae.mean():.3f} +/- {ae.std(ddof=1):.3f}",
                     f"{w['delta']:+.3f} [{w['ci_lo']:+.3f}, {w['ci_hi']:+.3f}]",
                     f"{w['d']:+.2f}", f"{w['p']:.3f}"]],
                   widths=[1.0, 0.5, 1.5, 1.5, 0.7, 0.8])
        _add_para(doc,
            f"At n = 20, Delta = {w['delta']:+.3f} (95% CI "
            f"[{w['ci_lo']:+.3f}, {w['ci_hi']:+.3f}]), Cohen d = {w['d']:+.2f}, "
            f"one-sided p = {w['p']:.3f}: the controller's advantage is "
            "confirmed with trainable W. Note that the two-sided 95% CI "
            "contains 0 by a very small margin; this is consistent with "
            "the pre-registered one-sided test (direction fixed in "
            "advance from the frozen-W result) reaching alpha = 0.05 at "
            f"p = {w['p']:.3f}. The effect size is moderate (medium), "
            "smaller than the d = 0.87 obtained with frozen W; freezing "
            "W removes a confounding source of variance across seeds, "
            "which inflates the apparent benefit of the controller. "
            "Both the frozen-W and trainable-W results together form "
            "our main empirical claim.")
    else:
        _add_para(doc, "(Phase 12 running at time of writing; results to appear in "
                       "the final version.)", italic=True)

    # 4.4 Causal ablation (Phase 15bis)
    _add_heading(doc, "4.4 Causal ablation: is it the controller's signal, or just gain movement?", level=3)
    _add_para(doc,
        "A natural objection to Section 4.3 is that any time-varying gain might act as "
        "stochastic regularization, and the entropy signal plays no special role. "
        "We test this directly by introducing a 'random' controller that updates the "
        "gain with a zero-mean Gaussian signal of comparable magnitude but carrying "
        "no information about the dynamics, under the identical setup "
        "(regime-switch, rho_init = 1.3, W trainable, n = 20 seeds).")
    if data["p15b"] is not None:
        p15b = data["p15b"]
        rows = []
        for ctrl in ("fixed", "entropy", "random"):
            sub = p15b[p15b.controller == ctrl]
            if len(sub) == 0:
                continue
            arr = sub["auto_rmse_h100"].to_numpy()
            lam = sub["lambda_max"].to_numpy()
            rows.append([ctrl, len(sub),
                         f"{arr.mean():.3f} +/- {arr.std(ddof=1):.3f}",
                         f"{lam.mean():+.3f}"])
        _add_para(doc, "Table 5. Phase 15bis - causal ablation, n = 20.", bold=True)
        _add_table(doc, ["Controller", "n", "RMSE_100", "lambda_max"], rows,
                   widths=[1.2, 0.5, 1.8, 1.0])
        af = p15b[p15b.controller == "fixed"]["auto_rmse_h100"].to_numpy()
        ae = p15b[p15b.controller == "entropy"]["auto_rmse_h100"].to_numpy()
        ar = p15b[p15b.controller == "random"]["auto_rmse_h100"].to_numpy()
        w_fe = _welch(af, ae); w_fr = _welch(af, ar); w_re = _welch(ar, ae)
        _add_para(doc, "Table 6. Phase 15bis pairwise Welch tests (one-sided, lower RMSE is better).", bold=True)
        _add_table(doc, ["Comparison", "Delta", "Cohen d", "p-value"],
                   [["fixed - entropy", f"{w_fe['delta']:+.3f}", f"{w_fe['d']:+.2f}", f"{w_fe['p']:.4f}"],
                    ["fixed - random",  f"{w_fr['delta']:+.3f}", f"{w_fr['d']:+.2f}", f"{w_fr['p']:.4f}"],
                    ["random - entropy",f"{w_re['delta']:+.3f}", f"{w_re['d']:+.2f}", f"{w_re['p']:.4f}"]],
                   widths=[1.8, 1.0, 1.0, 1.0])
        _add_para(doc,
            "Two findings. (i) Random gain perturbation does NOT improve upon fixed "
            f"(d = {w_fr['d']:+.2f}, p = {w_fr['p']:.3f}); if anything it hurts, and "
            "produces an explosive Lyapunov exponent (lambda ~= +0.55), indicating "
            "that the trained W cannot compensate for the uninformative gain "
            "perturbations and the dynamics fail to stabilize. (ii) The entropy "
            "controller strongly beats "
            f"the random one (d = {w_re['d']:+.2f}, p = {w_re['p']:.4f}). This "
            "isolates the contribution of the entropy signal from mere stochasticity: "
            "it is the informativeness of the gain update, not its variability, that "
            "drives the benefit observed in Section 4.3.")
    else:
        _add_para(doc, "(Phase 15bis in progress.)", italic=True)

    # 4.5 Phase 16 - generalization to other synthetic non-stationary tasks
    if data["p16"] is not None:
        _add_heading(doc, "4.5 Generalization across synthetic non-stationary benchmarks", level=3)
        _add_para(doc,
            "A further question is whether the benefit of Section 4.3 generalizes "
            "beyond the specific regime-switch task, or is an artifact of its "
            "particular structure. In addition to the original regime_switch task "
            "(Sections 4.2-4.3), we test three further synthetic "
            "non-stationary series, each probing a different form of "
            "non-stationarity: regime_switch_3 (three consecutive frequency "
            "switches, discrete), chirp (continuous linear frequency drift), and "
            "lorenz_drift (Lorenz-63 with rho drifting from 24 to 32, chaotic "
            "and non-stationary); four tasks in total. Setup is identical to "
            "Section 4.3 "
            "(rho_init = 1.3, W trainable, n = 10 seeds per cell).")
        from scipy.stats import false_discovery_control
        p16 = data["p16"]
        rows = []; raw_p = []
        for task in ("regime_switch", "regime_switch_3", "chirp", "lorenz_drift"):
            af = p16[(p16.task == task) & (p16.controller == "fixed")]["auto_rmse_h100"].to_numpy()
            ae = p16[(p16.task == task) & (p16.controller == "entropy")]["auto_rmse_h100"].to_numpy()
            if len(af) == 0 or len(ae) == 0: continue
            w = _welch(af, ae)
            rows.append([task, f"{af.mean():.3f}", f"{ae.mean():.3f}",
                         f"{w['delta']:+.3f}", f"{w['d']:+.2f}", f"{w['p']:.3f}", None])
            raw_p.append(w["p"])
        q = false_discovery_control(raw_p, method="bh")
        for r, qv in zip(rows, q):
            r[-1] = f"{qv:.3f}"
        _add_para(doc, "Table 7. Phase 16 - entropy vs fixed, 4 non-stationary "
                       "tasks, n = 10. BH q = Benjamini-Hochberg-adjusted "
                       "false-discovery rate across the 4-task family.", bold=True)
        _add_table(doc, ["Task", "fixed h100", "entropy h100", "Delta",
                         "Cohen d", "raw p", "BH q"],
                   rows, widths=[1.5, 1.1, 1.3, 0.7, 0.7, 0.7, 0.7])
        _add_para(doc,
            "Entropy outperforms fixed in direction on all four tasks "
            "(positive Delta). On raw p-values, one reaches alpha = 0.05 "
            "(lorenz_drift p = 0.032) and a second is marginal "
            "(regime_switch_3 p = 0.059). "
            "However, after Benjamini-Hochberg correction for the 4-task "
            "family, no individual task survives FDR 0.05 (all q ~ 0.11). "
            "The direction-only signal remains informative: four of four "
            "tasks trend in the predicted direction with medium-to-large "
            "effect sizes (d = 0.57 to 0.76), a pattern that under the "
            "null of no effect occurs with probability (1/2)^4 = 0.0625. "
            "We therefore read Phase 16 as evidence that the benefit "
            "generalizes in direction but does not pass a strict "
            "FDR-controlled significance test on this 4-task family at "
            "n = 10 per cell. Phase 10a + 12 (the original two tasks "
            "pre-registered at n = 20) remain the main confirmatory "
            "evidence.")

    # 4.6 Phase 17 - training-time non-stationarity is necessary
    if data["p17"] is not None:
        _add_heading(doc, "4.6 Scope: training-time non-stationarity is necessary", level=3)
        _add_para(doc,
            "A critical question is whether the entropy controller only helps when "
            "the training distribution itself contains non-stationarity, or whether "
            "it also provides online adaptation to unseen test-time distribution "
            "shifts. We isolate this with two experiments at identical settings "
            "(rho_init = 1.3, W trainable, n = 10 seeds):")
        _add_para(doc,
            "  - regime_switch_late: the frequency switch occurs at 85 percent of the "
            "series, so the training set (0 - 70 percent) and validation set (70 - 85 percent) "
            "are entirely stationary at f = 0.3. The test set (85 - 100 percent) is a "
            "regime (f = 0.9) the model has never seen.")
        _add_para(doc,
            "  - sinusoids: a stationary sum of three incommensurable sinusoids. "
            "Train, val and test are all stationary. This is a control condition.")
        p17 = data["p17"]
        rows = []
        for task in ("regime_switch_late", "sinusoids"):
            af = p17[(p17.task == task) & (p17.controller == "fixed")]["auto_rmse_h100"].to_numpy()
            ae = p17[(p17.task == task) & (p17.controller == "entropy")]["auto_rmse_h100"].to_numpy()
            if len(af) == 0 or len(ae) == 0: continue
            w = _welch(af, ae)
            rows.append([task, f"{af.mean():.3f}", f"{ae.mean():.3f}",
                         f"{w['delta']:+.3f}", f"{w['d']:+.2f}", f"{w['p']:.4f}"])
        _add_para(doc, "Table 8. Phase 17 - stationary training, n = 10. Note that signs "
                       "reverse compared to Table 7: entropy is now worse.", bold=True)
        _add_table(doc, ["Task", "fixed h100", "entropy h100", "Delta", "Cohen d", "p"],
                   rows, widths=[1.7, 1.1, 1.3, 0.8, 0.8, 0.8])
        _add_para(doc,
            "On both conditions, entropy is SIGNIFICANTLY WORSE than fixed "
            "(d = -0.85 and d = -1.00, large effect sizes in the harmful "
            "direction). When training is stationary, the entropy controller "
            "degrades performance - even on a stationary test. This is not an "
            "artifact of small samples: the effect sizes are comparable in "
            "magnitude to those seen in Sections 4.3 and 4.5, but opposite in "
            "sign.")
        _add_para(doc,
            "Combined with Sections 4.3 and 4.5, we have now measured three of "
            "the four cells of the training x test (stationary x non-stationary) "
            "grid, and the pattern is unambiguous: non-stationarity in the "
            "training distribution is a necessary condition for the entropy "
            "controller to help. The intuitive 'online drift adaptation' claim "
            "- that the detached controller allows cost-free test-time "
            "adaptation to unseen regimes - is directly refuted by the "
            "regime_switch_late result.")

    _add_heading(doc, "4.7 Real-world data: an honest negative result", level=3)
    _add_para(doc,
        "We evaluate AURAv2 on the ETTh1 Oil Temperature benchmark (Zhou et al. "
        "2021), a standard time-series forecasting dataset. Training window = 96, "
        "which matches the Informer convention. We deliberately keep the same "
        "evaluation metric as on the synthetic benchmarks (auto-regressive RMSE "
        "at horizon 100, RMSE_100, see Section 4.1) rather than the standard "
        "ETT fixed-horizon errors at 96 / 192 / 336 / 720. This single metric "
        "across synthetic and real data makes the comparison with Section 4.3 "
        "internally consistent; the standard longer horizons are discussed as a "
        "limitation in Section 5. The ETTh1 series has 17,420 hourly points, so "
        "an auto-regressive rollout of 100 steps covers roughly four daily "
        "cycles and is well within the available range.")
    p10b = data["p10b_agg"]
    rows4 = []
    for _, r in p10b.iterrows():
        rows4.append([
            r["model"], r["controller"], int(r["n_params"]),
            f"{r['test_mse_mean']:.3e}",
            f"{r['auto_rmse_h100_mean']:.3f}",
        ])
    _add_para(doc, "Table 9. Phase 10b - ETTh1 OT, training window 96, "
                   "RMSE at autoregressive horizon 100, 3 seeds.", bold=True)
    _add_table(doc, ["Model", "Controller", "Params", "MSE (1-step)", "RMSE_100"],
               rows4, widths=[1.1, 1.1, 0.9, 1.3, 1.2])
    _add_para(doc,
        "AURAv2 is clearly outperformed by vanilla RNN and GRU on long-horizon "
        "forecasting (RMSE_100: 0.40 and 0.47 for RNN/GRU versus 0.75 to 1.13 for "
        "AURAv2 variants). Notably, the entropy controller still maintains "
        "lambda > 0 in one seed (+0.028), confirming that edge-of-chaos dynamics "
        "survive on real data; however, this provides no benefit here.")
    _add_para(doc,
        "To rule out that this is a quirk of ETTh1 alone, we tested three further "
        "real-world series at identical settings: ETTh2, ETTm1 (both Zhou et al. "
        "2021), and SILSO monthly sunspots. No adaptive controller (entropy or "
        "ratio) improves over fixed gain on any of them, and for ETTm1 a per-dataset "
        "tuning sweep of the ratio controller's reference point "
        "(ref in {0.5, 1.0, 1.5}, n = 6) likewise failed to beat the fixed-gain "
        "baseline (best Delta = -1.2%, p ~= 0.19). ETT series are quasi-periodic "
        "(24-hour thermal cycle); sunspots exhibits an 11-year cycle on top of "
        "noise. In these regimes, the chaos-enabled architecture provides no "
        "representational advantage. This is a clear scope limit, not a hidden "
        "failure: the controller helps when the data itself has non-stationary "
        "structure the adaptive gain can exploit.")
    _add_para(doc,
        "Scope of evaluated controllers. Of the eight controllers defined in "
        "Section 2, the empirical results below (and throughout Sections 4.2-"
        "4.7) focus on fixed, entropy, hybrid, random (causal ablation of "
        "entropy) and ratio (per-dataset tuning sweep on ETTm1). The novelty "
        "and error controllers are early designs that were dominated by hybrid "
        "in preliminary runs and are kept in the taxonomy for completeness. "
        "The uncertainty controller requires a probabilistic head and is "
        "introduced only as a natural extension point; a systematic evaluation "
        "is deferred to future work.")

    # 4.8 Real-world non-stationary data
    _add_heading(doc, "4.8 Real-world non-stationary data", level=3)
    _add_para(doc,
        "Section 4.7 showed that quasi-periodic real data (ETT, sunspots) does "
        "not benefit from the entropy controller. A natural rebuttal is that "
        "these benchmarks are weakly non-stationary; the controller's niche is "
        "non-stationary data, so one should test real data with documented "
        "non-stationarity. We do so here with three series from the Numenta "
        "Anomaly Benchmark (NAB), each carrying labelled regime events: "
        "nyc_taxi (10,320 half-hour counts with NYC marathon, Thanksgiving, "
        "blizzard and New-Year regime effects), nab_ambient_temp (7,267 hourly "
        "HVAC readings with a documented system failure), nab_machine_temp "
        "(22,695 five-minute industrial-motor readings with a documented drift "
        "to failure). Setup is identical to Sections 4.3 and 4.5 (rho_init = "
        "1.3, W trainable, n = 10 seeds, RMSE_100).")
    _add_para(doc,
        "Table 10. Phase 18 - entropy vs fixed on three NAB real-world "
        "non-stationary series, n = 10 seeds per cell.", bold=True)
    _add_table(doc,
        ["Dataset", "fixed h100 (m +/- s)", "entropy h100 (m +/- s)",
         "Delta", "d", "p"],
        [
            ["nyc_taxi",         "1.446 +/- 0.792", "1.481 +/- 0.706",
             "-0.035", "-0.05", "0.458"],
            ["nab_ambient_temp", "1.486 +/- 0.301", "1.421 +/- 0.205",
             "+0.066", "+0.25", "0.285"],
            ["nab_machine_temp", "1.754 +/- 0.521", "2.479 +/- 1.148",
             "-0.725", "-0.81", "0.034"],
        ],
        widths=[1.4, 1.4, 1.4, 0.7, 0.6, 0.6])
    _add_para(doc,
        "The pattern is clear and negative for the practical claim 'entropy "
        "helps on real non-stationary data'. On nyc_taxi, entropy ties fixed "
        "(d = -0.05, p = 0.46). On nab_ambient_temp, entropy shows a small "
        "non-significant improvement (d = +0.25, p = 0.28). On "
        "nab_machine_temp, entropy is significantly WORSE than fixed "
        "(d = -0.81, p = 0.034), with a large effect size in the harmful "
        "direction. The maximum Lyapunov exponent confirms the controller "
        "is active (entropy raises lambda_max to +0.08 to +0.13 vs +0.01 to "
        "+0.03 for fixed), so the failure is not a latent-controller "
        "artifact: it is that the controller's homeostatic push toward the "
        "edge of chaos does not help on the specific non-stationarity shapes "
        "present in these NAB series.")
    _add_para(doc,
        "Interpretation. Combined with Sections 4.3-4.6, Phase 18 sharpens "
        "the scope: the benefit of the entropy controller requires not just "
        "'non-stationary data' but data whose non-stationarity is "
        "structurally recurrent in training and exploitable by a scalar gain "
        "adjustment driven by output volatility. Regime switching, chaotic "
        "parameter drift and continuous frequency drift satisfy this; "
        "quasi-periodic series (Section 4.7) and sparse anomaly-type "
        "ruptures (NAB, this section) do not. We view this additional "
        "negative result as further evidence that AURAv2 is a mechanism "
        "demonstration with a precisely delimited domain of validity, "
        "not a drop-in improvement for arbitrary non-stationary forecasting.")

    # 4.9 Comparison with modern baselines
    _add_heading(doc, "4.9 Comparison with modern baselines", level=3)
    _add_para(doc,
        "To position AURAv2 against the current forecasting literature, we "
        "compare it to three widely cited Transformer-based forecasters: "
        "PatchTST (Nie et al., 2023), Informer (Zhou et al., 2021) and "
        "Autoformer (Wu et al., 2021), all taken from the Nixtla "
        "neuralforecast implementation. We select two representative tasks: "
        "regime_switch_3 (synthetic three-phase piecewise non-stationarity, "
        "the task on which the controller's benefit is largest, Section 4.5) "
        "and nab_machine_temp (real industrial-motor sensor with documented "
        "drift to failure, Section 4.8). All models use input window = 64 and "
        "horizon h = 100, with n = 10 seeds per Transformer on regime_switch_3 (Phase 19bis) and n = 3 seeds per Transformer on nab_machine_temp (Phase 19). Caveat: Transformer baselines "
        "predict the horizon in a single supervised forward pass, whereas "
        "AURAv2 generates the horizon auto-regressively; Section 4.10 "
        "addresses this via a protocol-matched AURAv2-direct control.")
    _add_figure(doc, FIGURES / "phase19_comparison.png",
                "Figure 2. AURAv2 (auto-regressive and direct variants) "
                "versus PatchTST, Informer and Autoformer on synthetic "
                "regime_switch_3 (left) and real nab_machine_temp (right). "
                "AURA family in blue, Transformer baselines in red. Boxes: "
                "quartiles; diamonds: mean; points: individual seeds. "
                "AURAv2-AR-entropy ties Informer and Autoformer on the "
                "synthetic task; Transformers dominate on the real task "
                "regardless of AURAv2 protocol.",
                width_in=6.4)
    _add_para(doc,
        "Table 11. Phase 19/19bis - AURAv2 (n = 10) vs PatchTST / Informer / "
        "Autoformer on two non-stationary tasks, RMSE at horizon 100, "
        "mean +/- std; Welch t-test vs the stronger AURAv2 controller per "
        "task (one-sided, AURAv2 better); q = BH-corrected p (3 tests on "
        "regime_switch_3). n = 10 for Transformers on regime_switch_3 "
        "(Phase 19bis); n = 3 on nab_machine_temp (Phase 19).", bold=True)
    _add_table(doc,
        ["Task", "AURAv2 (best ctrl)", "PatchTST", "Informer", "Autoformer"],
        [
            ["regime_switch_3",
             "1.103 +/- 0.459 (entropy, n=10)",
             "2.076 +/- 0.094 (d=-2.94, p<1e-4, q<1e-3)",
             "1.340 +/- 0.141 (d=-0.70, p=0.073, q=0.11)",
             "1.187 +/- 0.015 (d=-0.26, p=0.29, q=0.29)"],
            ["nab_machine_temp",
             "1.754 +/- 0.521 (fixed)",
             "0.427 +/- 0.000 (d=+2.81, p<.001)",
             "0.467 +/- 0.002 (d=+2.73, p<.001)",
             "0.489 +/- 0.001 (d=+2.68, p<.001)"],
        ],
        widths=[1.3, 1.6, 1.2, 1.2, 1.2])
    _add_para(doc,
        "Two complementary findings emerge. On the synthetic regime-switching "
        "task (n = 10 per Transformer, Phase 19bis), AURAv2-entropy (1.103) "
        "outperforms PatchTST by a wide margin (Cohen's d = -2.94, "
        "p < 1e-4, q < 1e-3) and remains statistically indistinguishable "
        "from Informer (p = 0.073, q = 0.11) and Autoformer (p = 0.29, "
        "q = 0.29) at FDR 0.05, despite using "
        "two orders of magnitude fewer parameters and running on CPU. On the "
        "real NAB industrial-motor series, however, all three Transformers "
        "beat AURAv2-fixed by roughly 4x (d > 2.68, p < 1e-4). We view the "
        "auto-regressive vs direct-horizon protocol gap as a plausible "
        "explanation for part - but not all - of this difference: Transformer "
        "variance on nab_machine_temp is also two to three orders of magnitude "
        "lower than AURAv2's, pointing to a genuine architectural advantage of "
        "direct-horizon attention when the series has long-range dependencies "
        "and sparse non-recurrent anomalies. This is consistent with the "
        "'no-free-lunch' picture: AURAv2's homeostatic edge-of-chaos gain "
        "controller helps precisely on data whose non-stationarity is "
        "structurally recurrent (synthetic regime switches), while modern "
        "attention-based direct-horizon models dominate on real sensor "
        "non-stationarity that does not match that structure.")

    # 4.10 Apples-to-apples: AURAv2 in direct multi-step mode
    _add_heading(doc,
        "4.10 Apples-to-apples: AURAv2 in direct multi-step mode", level=3)
    _add_para(doc,
        "A referee concern on Section 4.9 is that the auto-regressive vs "
        "direct-horizon protocol gap confounds any architectural comparison. "
        "We address this directly by replacing AURAv2's single-step readout "
        "with a multi-step head: a Linear(2H, 100) mapping the final hidden "
        "and slow-memory state [h_T, m_T] to the full horizon in one forward "
        "pass. The AURA mechanism (trainable W, gain controller, edge-of-"
        "chaos dynamics) is unchanged; only the output stage is modified. "
        "Loss is now MSE over the whole horizon. This is the exact protocol "
        "used by the Transformer baselines. We rerun 2 tasks x 2 controllers "
        "x 10 seeds = 40 runs (6041s CPU).")
    _add_para(doc,
        "Table 12. Phase 19ter - AURAv2-direct (same multi-step protocol "
        "as Transformers) vs Phase 19 Transformer baselines, RMSE at "
        "horizon 100, Welch t-test vs AURAv2-direct-fixed.", bold=True)
    _add_table(doc,
        ["Task", "AURAv2-direct", "PatchTST", "Informer", "Autoformer"],
        [
            ["regime_switch_3",
             "1.731 +/- 0.130 (fixed) / 1.795 +/- 0.071 (ent.)",
             "2.076 +/- 0.094 (d=-3.04, p<1e-5)",
             "1.340 +/- 0.141 (d=+2.88, p<1e-5)",
             "1.187 +/- 0.015 (d=+5.89, p<1e-6)"],
            ["nab_machine_temp",
             "1.552 +/- 0.146 (fixed) / 1.508 +/- 0.197 (ent.)",
             "0.427 (d=+8.54, p<1e-8)",
             "0.467 (d=+8.24, p<1e-8)",
             "0.489 (d=+8.07, p<1e-8)"],
        ],
        widths=[1.2, 1.9, 1.2, 1.2, 1.2])
    _add_para(doc,
        "Two findings. First, the protocol was not the main driver of the "
        "gap in Section 4.9. On the real NAB task, Transformers still beat "
        "AURAv2-direct by roughly 3x (d > 8, p < 1e-8); the architectural "
        "advantage of attention over a single compressed recurrent state is "
        "genuine on long-range, sparse-anomaly data. Second, and perhaps "
        "more interesting, the comparison is unfavourable to the direct "
        "protocol for AURAv2 itself: on regime_switch_3, AURAv2-direct-fixed "
        "degrades to 1.73 from the 1.50 of AURAv2-auto-regressive "
        "(Sections 4.5, 4.9); AURAv2-direct-entropy degrades to 1.80 from "
        "the 1.10 of AURAv2-auto-regressive. The auto-regressive protocol "
        "was in fact an architectural advantage for AURAv2, not a handicap: "
        "the gain controller operates step by step on the model's own "
        "volatility, a signal that only exists when predictions are emitted "
        "one at a time. In the direct-horizon mode, the controller runs "
        "only during the input window and then stops, losing exactly the "
        "online-adaptation mechanism that this paper studies. Consequently, "
        "Section 4.9's AURAv2-auto-regressive results remain the fair "
        "architectural comparison for AURAv2 as a method, with this section "
        "serving as a protocol-matched control. The corrected summary: "
        "AURAv2-auto-regressive is competitive with Informer and Autoformer "
        "on structured-recurrent non-stationarity (Section 4.9); no AURAv2 "
        "variant - auto-regressive or direct - closes the gap to "
        "Transformers on real industrial-sensor data.")

    # 5. Limitations
    _add_heading(doc, "5. Limitations", level=2)
    _add_para(doc,
        "First, our synthetic benchmarks cover four forms of non-stationarity "
        "(piecewise frequency switch, multi-switch, continuous chirp, Lorenz with "
        "drifting rho) but all are one-dimensional. Multi-dimensional non-"
        "stationary dynamics (e.g. neural recordings, ECG arrhythmias, non-"
        "stationary weather extremes) remain to be tested.")
    _add_para(doc,
        "Second, the training x test (stationary x non-stationary) grid is "
        "measured on three of four cells (Sections 4.3, 4.5, 4.6); we did not run "
        "the 'non-stationary training, stationary test' cell, which would further "
        "localize whether the controller's benefit is a property of training "
        "alone or of the joint train-test distribution.")
    _add_para(doc,
        "Third, real-data evaluation covers four quasi-periodic benchmarks "
        "(ETTh1, ETTh2, ETTm1, SILSO sunspots, Section 4.7) and three "
        "NAB series with documented non-stationarity (nyc_taxi, "
        "nab_ambient_temp, nab_machine_temp, Section 4.8), all with a single "
        "training window of 96 steps and auto-regressive evaluation at "
        "horizon 100. Standard ETT benchmarks additionally test longer "
        "horizons (192, 336, 720); it remains possible that non-stationarity "
        "at longer horizons would change the picture. We did not run those "
        "out of compute budget.")
    _add_para(doc,
        "Fourth, we fix the hidden size to H = 64 and train on CPU for budget "
        "reasons; a scaling study (H up to a few hundred) is left to future work.")
    _add_para(doc,
        "Fifth, the entropy controller has four hyperparameters (eta, g_min, "
        "g_max, reference) that we did not tune per task; our tuning sweep "
        "for the ratio controller on ETTm1 (Section 4.7) suggests that per-task "
        "tuning would not rescue the real-data result.")
    _add_para(doc,
        "Sixth, our causal ablation (Section 4.4) compares entropy to a random "
        "controller of matched magnitude at the signal level. A stronger "
        "ablation would compare entropy to a scheduled-gain baseline following "
        "the same empirical trajectory as entropy but conditioned only on time, "
        "severing the closed loop with the model's own output.")

    # 6. Related work
    _add_heading(doc, "6. Related work", level=2)
    _add_para(doc,
        "Edge-of-chaos as a computational regime in recurrent systems is a long-"
        "standing idea (Langton, Physica D 1990; Bertschinger and Natschlager, "
        "Neural Computation 16(7), 2004; Boedecker, Obst, Lizier, Mayer and Asada, "
        "Theory in Biosciences 131, 205-213, 2012). Echo State Networks (Jaeger, "
        "GMD Technical Report 148, 2001) fix W at rho "
        "slightly below 1 and train only a linear readout, deliberately staying "
        "contractive; AURAv2 differs by sweeping rho_init in {0.9, 1.1, 1.3, 1.5} "
        "(including values above 1) and training W end-to-end under BPTT, with "
        "gain control keeping "
        "the effective product near 1. Four lines of work are directly adjacent.",
        bold=False)

    _add_para(doc, "Local homeostatic ESN regulation.", bold=True)
    _add_para(doc,
        "Schubert and Gros (Local homeostatic regulation of the spectral "
        "radius of echo-state networks, Frontiers in Computational Neuroscience "
        "15, 2021; arXiv:2101.10665) introduce "
        "per-neuron local rules on biases b_i and gains a_i (flow control and "
        "variance control) that implicitly drive the ESN's spectral radius toward "
        "a target. Our setting differs on three axes: W is fully trainable (not a "
        "fixed reservoir), the controller is a single global scalar gain (not "
        "per-neuron), and its driver is the model's own output volatility rather "
        "than each neuron's internal activity. The homeostasis target is a "
        "specific rho; AURA targets lambda_max ~ 0 as an empirical consequence "
        "of the controller.")

    _add_para(doc, "Brain-inspired adaptive reservoir dynamics.", bold=True)
    _add_para(doc,
        "Srinivasan, Plenz and Girvan (Boosting Reservoir Computing with "
        "Brain-inspired Adaptive Dynamics, arXiv:2504.12480, 2025) adjust only "
        "inhibitory synapses via local firing-rate homeostasis, while the rest of "
        "the reservoir and the readout follow the standard RC pipeline (ridge). "
        "This again is a local, non-gradient rule on a fixed-W architecture, "
        "whereas AURA couples a global non-gradient controller to a trainable W. "
        "The target quantities also differ (firing rates vs. edge-of-chaos "
        "dynamics).")

    _add_para(doc, "Neuromodulated low-rank RNNs.", bold=True)
    _add_para(doc,
        "Costacurta, Bhandarkar, Zoltowski and Linderman (Structured flexibility "
        "in recurrent neural networks via neuromodulation, NeurIPS 2024) implement "
        "neuromodulation by an auxiliary "
        "RNN that outputs a sigmoid K-vector rescaling the rank-1 components of a "
        "low-rank recurrent matrix. The modulator is driven by the external task "
        "input (plus state feedback in one variant) and is trained end-to-end by "
        "gradient. AURA's controller is non-differentiable, outputs a single "
        "scalar gain multiplying the full W, and is driven by the model's own "
        "output volatility rather than the task input. Neuromodulated RNNs target "
        "task flexibility and transfer, not edge-of-chaos dynamics.")

    _add_para(doc, "Learnable per-neuron gain inside BPTT.", bold=True)
    _add_para(doc,
        "Geadah, Kerg, Horoi, Wolf and Lajoie (Advantages of biologically-inspired "
        "adaptive neural activation in RNNs during learning, arXiv:2006.12253, "
        "2020) parametrise "
        "the activation as gamma(x; n, s) with trainable gain n and saturation s, "
        "optimised by autograd alongside W. On the Copy task they observe that "
        "'Lyapunov exponents are kept close to zero in the case of homogeneous "
        "adaptation', though they explicitly caveat that on language modelling "
        "'Lyapunov exponents alone do not explain the adaptation dynamics'. Their "
        "approach is a fully-differentiable activation shape rather than an "
        "external controller; the gain n flows through BPTT, there is no separate "
        "non-differentiable signal path, and lambda ~ 0 is an outcome rather than "
        "a design target.")

    _add_para(doc, "Gradient flossing.", bold=True)
    _add_para(doc,
        "Engelken (Gradient flossing: improving gradient descent through dynamic "
        "control of Jacobians, NeurIPS 2023; arXiv:2312.17306) adds a regulariser "
        "that pushes one or more Lyapunov exponents toward a target, estimated "
        "differentiably via QR decomposition of the Jacobians. Target and "
        "mechanism are both gradient-based and applied at training time only. "
        "AURA instead holds lambda near 0 at inference through an online, "
        "non-differentiable control loop, which permits a direct causal ablation "
        "of the controller's contribution (Section 4.4).")

    _add_para(doc, "Our positioning.", bold=True)
    _add_para(doc,
        "AURA sits at a specific intersection of these lines along five axes: "
        "(i) trainable W under BPTT; (ii) a single globally-scalar gain; "
        "(iii) a non-differentiable, detached controller; "
        "(iv) a controller signal derived from the model's own output volatility; "
        "and (v) edge-of-chaos (lambda_max ~ 0) as the explicit design target. "
        "We are not aware of a prior paper combining these five choices. "
        "The absence of an informative "
        "'random' baseline in most of the above work also motivates our causal "
        "ablation (Section 4.4), which to our knowledge is novel in this family.")

    # 6bis. Reproducibility Statement
    _add_heading(doc, "6bis. Reproducibility Statement", level=2)
    _add_para(doc,
        "All experiments reported in this paper were run on a single CPU "
        "(Intel x86-64, 32 GB RAM) with PyTorch >= 2.0 and Python 3.14. "
        "Each run uses a deterministic seed set via src/seeding.py, which "
        "fixes the Python, NumPy and PyTorch RNGs. The complete set of 15 "
        "experimental phases (Phases 3 through 19ter, 643 individual runs, "
        "approximately 25 CPU hours total) can be reproduced from the "
        "public repository: each scripts/phaseXX_*.py file is self-"
        "contained, re-generates its data from fixed-seed synthetic "
        "generators or downloads the public NAB / ETT / SILSO series "
        "via scripts/download_data.py (SHA256 checksums embedded), trains "
        "all required models, and writes a raw-results CSV to "
        "results/phaseXX/. All statistical tests in the paper (Welch "
        "t-tests, Cohen's d) are recomputed from these CSVs by "
        "scripts/make_article_docx.py, which also regenerates both the "
        "article PDF/DOCX and the detailed French-language rapport. The "
        "AURA mechanism itself is released as a pip-installable package "
        "aura-rnn (v0.1.0, MIT license) with a three-level API "
        "(sklearn-like forecaster, nn.Module encoder, standalone "
        "controllers) and 6 smoke tests. Modern-baseline comparisons "
        "(Phase 19) use the public Nixtla neuralforecast library with "
        "default hyperparameters and are therefore independent of the "
        "AURAv2 implementation. No GPU, no proprietary data, no manual "
        "tuning per seed; the full pipeline terminates deterministically.")

    # 7. Conclusion
    _add_heading(doc, "7. Conclusion", level=2)
    _add_para(doc,
        "A simple, detached gain controller driven by the model's own output "
        "volatility allows a recurrent network to operate stably at the edge of "
        "chaos (positive maximum Lyapunov exponent) and significantly improves "
        "long-horizon forecasting of a regime-switching signal. The core "
        "measurements are p = 0.003, d = 0.87 with frozen W (Section 4.2) and "
        "p = 0.024, d = 0.62 with trainable W (Section 4.3), both at n = 20 "
        "seeds. A causal ablation (Section 4.4) shows that this benefit is due "
        "to the informativeness of the entropy signal, not to gain stochasticity: "
        "a magnitude-matched random-perturbation controller fails to help "
        "(p = 0.11) and is strongly dominated by entropy (d = +1.05, "
        "p < 0.001). The effect generalizes in direction across four distinct "
        "synthetic non-stationary regimes (Section 4.5), reaching significance "
        "on two. A scope-isolation experiment (Section 4.6) establishes that "
        "non-stationarity in the training distribution is a necessary condition "
        "for the benefit: with stationary training, entropy is significantly "
        "worse than fixed (d = -0.85 to -1.00). The mechanism does not "
        "generalize to the quasi-periodic ETT and sunspots benchmarks "
        "(Section 4.7), and on three real-world NAB series with documented "
        "non-stationarity (nyc_taxi, ambient- and machine-temperature "
        "failures, Section 4.8) it reproduces the synthetic benefit on none "
        "of the three, with a significant loss on machine_temp (d = -0.81, "
        "p = 0.034). We view this as a well-scoped positive result with both "
        "a causal mechanism and a precisely delimited domain of validity: "
        "the controller is useful when, and only when, the training "
        "distribution contains recurrent, structured non-stationarity that a "
        "scalar output-volatility-driven gain can exploit. Positioning "
        "against modern Transformer baselines on two non-stationary tasks "
        "(Section 4.9, with n = 10 per Transformer on regime_switch_3 from "
        "Phase 19bis) sharpens this picture: AURAv2-entropy is statistically "
        "indistinguishable from Informer (q = 0.11) and Autoformer (q = 0.29) "
        "on synthetic regime switching after BH correction, while "
        "outperforming PatchTST by a large margin (d = -2.94, q < 1e-3), but "
        "is dominated "
        "roughly 4x by all three on real industrial-sensor data "
        "(nab_machine_temp, d > 2.68). Each architecture wins on its "
        "native non-stationarity regime.")

    # Appendix A - formal derivations
    _add_heading(doc, "Appendix A. Formal derivations", level=2)
    _add_para(doc,
        "This appendix provides the derivations sketched in Section 3. "
        "Throughout, h_t in R^H denotes the hidden state, x_t in R^{d_x} the "
        "input, and m_t in R^H the slow memory trace. Proposition 1 "
        "analyses the h-only Jacobian, which is sufficient for the "
        "edge-of-chaos regime of interest; Appendix A.1bis then derives "
        "the full 2H x 2H block Jacobian on the augmented state (h, m) "
        "and shows that the h-only and full Lyapunov exponents coincide "
        "to first order in the slow-trace coupling rate beta.")

    _add_para(doc, "A.1 Proof of Proposition 1 (Jacobian decomposition).",
              bold=True)
    _add_para(doc,
        "The recurrence h_t = tanh(g_t (W h_{t-1}) + U x_t + V m_{t-1}) is "
        "differentiable in h_{t-1}. Let pre_t denote the pre-activation. By the "
        "chain rule, the one-step Jacobian is")
    _add_math(doc, r"J_t := \frac{\partial h_t}{\partial h_{t-1}} = \mathrm{diag}(\tanh'(\mathrm{pre}_t)) \cdot (g_t W) = D_t \cdot g_t \cdot W,")
    _add_para(doc,
        "where D_t := diag(1 - tanh^2(pre_t)) in R^{H x H} is the diagonal "
        "matrix of pointwise tanh derivatives, and g_t is a positive scalar. The "
        "factorisation uses that scalar multiplication commutes with matrix "
        "multiplication.")
    _add_para(doc,
        "Operator norm bound. For any compatible norm and in particular the "
        "spectral (l2 -> l2) operator norm, submultiplicativity gives "
        "||A B||_op <= ||A||_op ||B||_op, and scalars factor out: "
        "||c M||_op = |c| ||M||_op. Applied to J_t = D_t * (g_t W):")
    _add_math(doc, r"\|J_t\|_{\mathrm{op}} \leq \|D_t\|_{\mathrm{op}} \cdot g_t \cdot \|W\|_{\mathrm{op}}.")
    _add_para(doc,
        "Since D_t is diagonal with non-negative entries, "
        "||D_t||_op = max_i |D_t|_{ii} = max_i (1 - tanh^2(pre_t,i)) in [0, 1]. "
        "In particular ||D_t||_op <= 1, so a sufficient (one-step) contraction "
        "condition is g_t * ||W||_op <= 1. Conversely, g_t * ||W||_op > 1 is "
        "necessary but not sufficient for divergence, because D_t may actively "
        "shrink the norm when the network saturates. This is the lever the "
        "controller uses in Proposition 2. QED.")

    _add_para(doc,
        "A.1bis Full block Jacobian on the augmented state (h, m).", bold=True)
    _add_para(doc,
        "The network's dynamical state is strictly (h_t, m_t) with the "
        "slow trace coupling m_t = (1 - beta) m_{t-1} + beta h_t. We derive "
        "the full 2H x 2H block Jacobian and show that for the slow-trace "
        "coupling rate beta used throughout the paper (beta = 0.04), the "
        "h-only Jacobian J_t = D_t g_t W of Proposition 1 captures the "
        "dominant eigenvalue of the augmented system, so the Lyapunov "
        "analysis of Proposition 3 extends without correction.")
    _add_para(doc,
        "Writing z_t := (h_t; m_t) in R^{2H}, the augmented recurrence is")
    _add_math(doc, r"h_t = \tanh(g_t W h_{t-1} + U x_t + V m_{t-1})")
    _add_math(doc, r"m_t = (1 - \beta) m_{t-1} + \beta h_t.")
    _add_para(doc,
        "With g_t held fixed (as it is for a single BPTT window, since the "
        "controller is detached), the chain rule gives")
    _add_math(doc, r"J_t^{\mathrm{full}} = \begin{pmatrix} D_t g_t W & D_t V \\ \beta D_t g_t W & (1 - \beta) I + \beta D_t V \end{pmatrix}.")
    _add_para(doc,
        "Block-matrix operator-norm bound. Using "
        "||[A, B; C, D]||_op <= sqrt( ||A||_op^2 + ||B||_op^2 + "
        "||C||_op^2 + ||D||_op^2 ) and the sub-bounds "
        "||D_t||_op <= 1, ||D_t g_t W||_op <= g_t ||W||_op, "
        "||D_t V||_op <= ||V||_op:")
    _add_math(doc, r"\|J_t^{\mathrm{full}}\|_{\mathrm{op}} \leq \sqrt{(1 + \beta^2) g_t^2 \|W\|_{\mathrm{op}}^2 + \|V\|_{\mathrm{op}}^2 + ((1 - \beta) + \beta \|V\|_{\mathrm{op}})^2}.")
    _add_para(doc,
        "For beta = 0.04 (the value used throughout the experiments), "
        "the off-diagonal m -> h block D_t V contributes ||V||_op "
        "(independent of beta); the h -> m block beta D_t g_t W is "
        "O(beta) small; and the m -> m block is (1 - beta) I + O(beta), "
        "i.e. a contraction of modulus near 1. Expanding to first order "
        "in beta:")
    _add_math(doc, r"\|J_t^{\mathrm{full}}\|_{\mathrm{op}} = \max(g_t \|W\|_{\mathrm{op}},\ 1 - \beta) + O(\|V\|_{\mathrm{op}},\ \beta).")
    _add_para(doc,
        "Two regimes. (i) If g_t ||W||_op > 1 (the regime of interest, "
        "where edge-of-chaos dynamics live), the h-block dominates and "
        "||J_t^full||_op is set by g_t ||D_t||_op ||W||_op plus an "
        "O(||V||_op) correction. (ii) If g_t ||W||_op < 1 - beta, the "
        "m-block's (1 - beta) factor dominates, i.e. the system is "
        "strictly contractive anyway and h/m distinction is irrelevant.")
    _add_para(doc,
        "Consequence for Lyapunov. The maximum Lyapunov exponent of the "
        "augmented system satisfies "
        "lambda_max^full <= max( lambda_max^h, log(1 - beta) ) + O(||V||_op). "
        "Since log(1 - beta) = log(0.96) ~= -0.04 is strongly negative "
        "(the m-channel is a slow contraction), the augmented and h-only "
        "exponents coincide to first order whenever lambda_max^h >= 0, "
        "which is precisely the edge-of-chaos regime studied in the paper. "
        "Our Benettin two-trajectory estimator (Section 4.2) perturbs the "
        "full state (h, m) and therefore measures lambda_max^full "
        "directly; the empirical agreement with the h-only mean-field "
        "formula (deviation under 0.05 nats per step) confirms the above "
        "first-order argument on the trained models.")
    _add_para(doc,
        "What is not covered. If beta were raised toward 1 (making the "
        "slow trace a fast channel), the off-diagonal h <-> m couplings "
        "would no longer be negligible and the augmented analysis would "
        "need to carry the full 2H x 2H spectrum. The ablation of "
        "use_slow_memory = False (reported in Section 4.2) sets V = 0 "
        "and beta = 0 and therefore makes the augmented and h-only "
        "Jacobians identical; results are qualitatively unchanged, "
        "supporting the above argument empirically.", italic=True)

    _add_para(doc, "A.2 Proof sketch of Proposition 2 (self-stabilizing feedback).",
              bold=True)
    _add_para(doc,
        "We analyse the closed-loop dynamics of the pair (g_t, s_t), where "
        "s_t := ||y_{t-1} - y_{t-2}|| is the controller input (output volatility), "
        "under the entropy rule")
    _add_math(doc, r"g_t = \mathrm{clip}(g_{t-1} + \eta (s_t - \mathrm{ref}),\ [g_{\min}, g_{\max}]).")
    _add_para(doc,
        "Assumption 1 (bounded activations). Since h_t = tanh(.) in [-1, 1]^H "
        "and the readout is Lipschitz, there exists C_y < infinity with "
        "||y_t||_2 <= C_y, hence s_t <= 2 C_y.")
    _add_para(doc,
        "Assumption 2 (stationary response function, existence). There exists "
        "a continuous, bounded map phi : [g_min, g_max] -> [0, 2 C_y] such "
        "that the stationary expected volatility given a fixed gain g "
        "satisfies E[s_t | g] = phi(g). This holds under mild ergodicity of "
        "the input driving process and of the gain-frozen recurrence; the "
        "map phi need not be monotone, and its shape is specified by "
        "Assumption 3.")
    _add_para(doc,
        "Assumption 3 (saturation geometry). phi is continuously "
        "differentiable on [g_min, g_max] and non-monotone: for small g, "
        "raising g raises volatility (phi'(g) > 0, unsaturated branch); for "
        "large g, tanh saturates and raising g further reduces the amplitude "
        "of the hidden-state oscillation, hence reduces s_t (phi'(g) < 0, "
        "saturated branch). The two branches meet at an interior maximum "
        "g_peak. Assume ref < phi(g_peak) so that phi(g) = ref has at least "
        "one solution g* > g_peak on the saturated branch, with "
        "phi'(g*) < 0 and |phi'(g*)| <= L for some L < infinity. "
        "Assumptions 2 and 3 together say: the long-run volatility is a "
        "well-defined but non-monotone function of the gain, with a "
        "stable-branch root above the peak; nothing in Assumption 2 "
        "constrains monotonicity.")
    _add_para(doc,
        "Remark (link to the readout). The saturated-branch sign "
        "phi'(g*) < 0 is a joint property of the recurrence and the "
        "readout: saturating tanh shrinks D_t and therefore damps the "
        "hidden-state oscillation, but the output y_t = Readout([h_t, m_t]) "
        "could in principle amplify or preserve that damping through the "
        "readout weights. Assumption 3 is therefore a joint assumption "
        "that empirically holds for the Xavier-initialised readout used "
        "throughout the paper (Section 4.2 observes the predicted feedback "
        "sign); it is not implied by the recurrence alone. A more "
        "fine-grained analysis separating recurrent and readout "
        "contributions is left to future work.", italic=True)
    _add_para(doc,
        "Deterministic averaging. Replacing s_t by its conditional mean phi(g_t) "
        "and ignoring clipping (locally in the interior of [g_min, g_max]), the "
        "deterministic averaged recursion is")
    _add_math(doc, r"g_{t+1} = g_t + \eta (\phi(g_t) - \mathrm{ref}).")
    _add_para(doc,
        "At the saturated fixed point phi(g*) = ref, linearising with "
        "delta_t := g_t - g* gives")
    _add_math(doc, r"\delta_{t+1} = (1 + \eta\, \phi'(g^*))\, \delta_t + O(\delta_t^2).")
    _add_para(doc,
        "Since phi'(g*) < 0 by Assumption 3, the linear factor has modulus "
        "|1 + eta * phi'(g*)| < 1 for any step size 0 < eta < 2/|phi'(g*)| "
        "<= 2/L; the saturated fixed point g* is therefore locally "
        "asymptotically stable. The other (unsaturated) fixed point on phi"
        "'s increasing branch is unstable for the same reason, and the "
        "clipping to [g_min, g_max] keeps the trajectory bounded.")
    _add_para(doc,
        "Saturation mechanism. The negative sign of phi'(g*) on the saturated "
        "branch is the mechanism: by Proposition 1, raising g_t multiplies "
        "pre_t in magnitude, so tanh saturates and D_t,ii = 1 - tanh^2(pre_t,i) "
        "shrinks toward 0. Once the system operates past the saturation knee, "
        "further gain increases damp - rather than amplify - the hidden-state "
        "oscillations, so output volatility s_t decreases and brings g_t back "
        "down. This is the self-stabilizing feedback.")
    _add_para(doc,
        "Edge-of-chaos interpretation. At the fixed point, by Proposition 1 and "
        "Assumption 2, E[||D_t||_op] * g* * ||W||_op approaches the value for "
        "which s_t stabilises at ref. Empirically (Sections 4.2, 4.3) this "
        "value sits close to 1, corresponding to a maximum Lyapunov exponent "
        "near zero (Proposition 3). We emphasize that this is a mean-field "
        "characterisation, not a theorem on the stochastic system: the "
        "stochastic process (g_t, s_t) converges to a stationary distribution "
        "centred on (g*, ref) rather than a deterministic point. QED (sketch).")

    _add_para(doc, "A.3 Derivation of Proposition 3 (mean-field Lyapunov exponent).",
              bold=True)
    _add_para(doc,
        "The maximum Lyapunov exponent of the recurrence h_t = f(h_{t-1}, x_t) "
        "is defined as")
    _add_math(doc, r"\lambda_{\max} = \lim_{T \to \infty} \frac{1}{T} \log \|J_T\, J_{T-1} \cdots J_1\|_{\mathrm{op}},")
    _add_para(doc,
        "whenever this limit exists. Under the ergodicity and integrability "
        "conditions of the Furstenberg-Kesten theorem (Furstenberg and Kesten "
        "1960; Oseledets 1968), the limit exists almost surely and is "
        "deterministic.")
    _add_para(doc,
        "For AURAv2, J_t = D_t * g_t * W. We analyse the log of the operator "
        "norm of the product. Submultiplicativity gives an upper bound:")
    _add_math(doc, r"\log \Bigl\| \prod_{t=1}^{T} J_t \Bigr\|_{\mathrm{op}} \leq \sum_{t=1}^{T} \log \|D_t\|_{\mathrm{op}} + \sum_{t=1}^{T} \log g_t + \log \|W^T\|_{\mathrm{op}}.")
    _add_para(doc,
        "Dividing by T and taking T -> infinity, under ergodicity, the first "
        "two time-averages converge to E[log ||D_t||_op] and E[log g_t] "
        "respectively (by the Birkhoff ergodic theorem). The third term, "
        "(1/T) log ||W^T||_op, converges to log rho(W) by Gelfand's formula.")
    _add_para(doc,
        "This yields the upper bound "
        "lambda_max <= log rho(W) + E[log g_t] + E[log ||D_t||_op]. "
        "For the mean-field approximation to be tight (replacing <= with ~=), "
        "we need the directions along which the product grows to be approximately "
        "aligned with the top singular directions of W at each step, and the "
        "fluctuations of log ||D_t||_op and log g_t to be weakly correlated with "
        "those directions. This is the standard mean-field assumption in the "
        "analysis of random recurrent networks (Schoenholz et al. 2017; Chen "
        "et al. 2018) and is what the proposition states.")
    _add_para(doc,
        "Controller as a shift operator. The controller acts only on the "
        "distribution of g_t (directly) and on the distribution of D_t "
        "(indirectly via the saturation feedback of Proposition 2). It does not "
        "touch W. Hence it shifts lambda_max purely through the second and "
        "third terms of the decomposition, as announced. QED.")
    _add_para(doc,
        "Remark. The upper bound of Proposition 3 can be strict: if the "
        "sequence (D_t, W) is such that the top direction of the product "
        "concentrates mass on coordinates where D_t,ii is systematically close "
        "to 1 (unsaturated), the per-step amplification is higher than the "
        "average ||D_t||_op would suggest. In practice we find the mean-field "
        "approximation close to the Benettin two-trajectory estimator "
        "(Section 4.2, Figure 1b), with a typical deviation under 0.05 nats "
        "per step.")

    # Appendix B - stochastic convergence
    _add_heading(doc, "Appendix B. Stochastic convergence of the controller",
                 level=2)
    _add_para(doc,
        "Proposition 2 analyses a deterministic averaged recursion; it is "
        "therefore a statement about the mean behaviour of g_t, not about the "
        "stochastic process itself. This appendix upgrades that result to a "
        "convergence statement for the stochastic system, using the standard "
        "machinery of two-timescale stochastic approximation (Benveniste, "
        "Metivier and Priouret 1990; Kushner and Yin 2003; Borkar 2008).")

    _add_para(doc, "B.1 Setup.", bold=True)
    _add_para(doc,
        "Let Z_t := (h_t, x_t, m_t) denote the joint fast state and input at "
        "step t. The gain follows the projected recursion")
    _add_math(doc, r"g_{t+1} = \Pi_{[g_{\min}, g_{\max}]}\bigl(g_t + \eta\, (H(g_t, Z_{t+1}) - \mathrm{ref})\bigr),")
    _add_para(doc,
        "where H(g, Z) := |y_{t-1}(g, Z) - y_{t-2}(g, Z)| is the controller "
        "input (output volatility, pathwise computable from Z and g), eta > 0 "
        "is the step size, and Pi_[g_min, g_max] is the Euclidean projection "
        "onto the bounded gain interval. Conditional on g_t = g fixed over a "
        "horizon, Z_t evolves as a time-homogeneous Markov chain driven by the "
        "input process.")

    _add_para(doc, "B.2 Assumptions.", bold=True)
    _add_para(doc,
        "(H1) Input ergodicity. The input process (x_t) is strictly stationary "
        "and phi-mixing on a compact state space, with a unique invariant "
        "measure pi_x.")
    _add_para(doc,
        "(H2) Uniform geometric ergodicity of the fast chain. For each "
        "g in [g_min, g_max], the Z-chain with g frozen admits a unique "
        "invariant distribution pi_g, and there exist constants K < infinity "
        "and rho_bar in (0, 1), independent of g, such that for every bounded "
        "measurable f and every z,")
    _add_math(doc, r"\bigl|\, \mathbb{E}[f(Z_t) \mid Z_0 = z,\ g\ \text{frozen}] - \int f\, d\pi_g \,\bigr| \leq K\, \|f\|_\infty\, \bar{\rho}^{\,t}.")
    _add_para(doc,
        "(H3) Lipschitz dependence of the invariant measure. The map "
        "g -> pi_g is Lipschitz in the Wasserstein-1 distance. Equivalently, "
        "the mean-field map phi(g) := E_{Z ~ pi_g}[ H(g, Z) ] is "
        "Lipschitz on [g_min, g_max] with constant L_phi < infinity.")
    _add_para(doc,
        "(H4) Regular attractor. The ODE y'(tau) = phi(y(tau)) - ref has a "
        "finite set of equilibria E := { g : phi(g) = ref } in "
        "[g_min, g_max]; at every stable equilibrium g* in E one has "
        "phi'(g*) < 0 (the saturated-branch condition of Appendix A, "
        "Assumption 3).")
    _add_para(doc,
        "(H5) Step-size. 0 < eta < 2 / L_phi.")

    _add_para(doc, "B.3 Theorem (convergence of the gain).", bold=True)
    _add_para(doc,
        "Under (H1)-(H5) for part (a), and additionally (H2') below for "
        "parts (b)-(c):")
    _add_para(doc,
        "(a) [Almost-sure tracking] The piecewise-constant interpolation "
        "g_bar^eta(tau) := g_{floor(tau / eta)} converges almost surely, as "
        "eta -> 0, uniformly on compact sets of tau, to the solution y(tau) "
        "of the ODE y'(tau) = phi(y(tau)) - ref with y(0) = g_0.")
    _add_para(doc,
        "(b) [Stationary distribution] For every eta in (0, 2 / L_phi), the "
        "joint Markov chain (g_t, Z_t) is positive Harris recurrent on "
        "[g_min, g_max] x State, and admits a unique invariant probability "
        "measure mu_eta.")
    _add_para(doc,
        "(c) [Concentration near the stable equilibria] As eta -> 0, the "
        "g-marginal of mu_eta concentrates on the set of stable equilibria "
        "E_stable subset E: for every neighbourhood U of E_stable, "
        "mu_eta ( { (g, z) : g in U } ) -> 1.")

    _add_para(doc, "B.4 Proof.", bold=True)
    _add_para(doc,
        "Part (a). Rewrite the update as")
    _add_math(doc, r"g_{t+1} - g_t = \eta\, (\phi(g_t) - \mathrm{ref}) + \eta\, M_{t+1} + \eta\, r_{t+1},")
    _add_para(doc,
        "where M_{t+1} := H(g_t, Z_{t+1}) - E[ H(g_t, Z_{t+1}) | F_t ] is a "
        "martingale increment adapted to F_t := sigma(Z_s, s <= t), and "
        "r_{t+1} := E[ H(g_t, Z_{t+1}) | F_t ] - phi(g_t) is the ergodic bias. "
        "By (H1) and the boundedness of H (|H| <= 2 C_y, Appendix A, "
        "Assumption 1), |M_{t+1}| <= 2 C_y, so E[M_{t+1}^2 | F_t] <= 4 C_y^2 "
        "is uniformly bounded. By (H2), applying Poisson's equation to the "
        "fast chain, sum_{t >= 0} |r_t| < infinity almost surely. The update "
        "therefore satisfies the hypotheses of the ODE method for stochastic "
        "approximation; Theorem 2.1 of Benveniste-Metivier-Priouret (1990, "
        "Part II, Chapter 2), equivalently Theorem 5.3.1 of Kushner-Yin "
        "(2003) or Theorem 2.1 of Borkar (2008), gives the uniform a.s. "
        "tracking of the ODE on compacts.")
    _add_para(doc,
        "Part (b). This part requires one additional assumption beyond "
        "(H1)-(H5):")
    _add_para(doc,
        "    (H2') Small-set minorization. There exist an interior gain "
        "interval I subset (g_min, g_max), a measurable set A in the "
        "Z-state space with inf_{g in I} pi_g(A) > 0, a probability "
        "measure nu on I x A, and a constant epsilon > 0 such that the "
        "one-step transition kernel P of (g_t, Z_t) satisfies "
        "P((g, z), .) >= epsilon nu(.) for all (g, z) in I x A.")
    _add_para(doc,
        "Under (H1)-(H5) and (H2'), the joint chain (g_t, Z_t) on the "
        "compact state space [g_min, g_max] x State is positive Harris "
        "recurrent (Meyn and Tweedie 2009, Theorem 15.0.1), hence admits "
        "a unique invariant measure mu_eta. Remark: (H2') is standard but "
        "does not follow automatically from (H2) alone; it is a joint "
        "property of the fast chain's transition density and of the gain "
        "update. For the Markovian synthetic input processes used in "
        "Phases 3-18 (noise-perturbed sinusoids, Lorenz, regime switch) "
        "the fast chain admits a Lebesgue-continuous one-step density and "
        "(H2') is straightforward to verify directly; for real-world "
        "series (ETT, NAB) the assumption is left as an empirical "
        "hypothesis.")
    _add_para(doc,
        "Part (c). Define V(g) := (g - g*)^2 near an isolated stable "
        "equilibrium g* in E_stable. By (H4), there exists a neighbourhood "
        "U_* of g* and a constant alpha > 0 with "
        "(phi(g) - ref)(g - g*) <= - alpha V(g) for g in U_*. The averaged "
        "ODE therefore has V as a strict Lyapunov function on U_*. Under "
        "(H5) the stochastic update has bounded second moments, so a "
        "standard drift argument (Meyn-Tweedie, Theorem 15.0.1 combined "
        "with the Freidlin-Wentzell concentration estimate of Borkar 2008, "
        "Chapter 10) gives mu_eta(U_*^c) <= C exp(- c / eta) for constants "
        "C, c > 0 depending only on the Lyapunov constants. Summing over "
        "stable equilibria yields the concentration claim. QED.")

    _add_para(doc, "B.5 Edge-of-chaos corollary (conditional).", bold=True)
    _add_para(doc,
        "If, in addition to (H1)-(H5), the mean-field decomposition of "
        "Proposition 3 is tight (i.e. the independence assumption of its "
        "derivation holds), then at the stable equilibrium g*,")
    _add_math(doc, r"\lambda_{\max}(g^*) \approx \log \rho(W) + \log g^* + \mathbb{E}_{Z \sim \pi_{g^*}}[\log \|D(Z)\|_{\mathrm{op}}].")
    _add_para(doc,
        "Since the controller selects g* such that phi(g*) = ref, and since "
        "ref is a hyperparameter of the design, the resulting lambda_max is "
        "a direct function of ref. Empirically we find a near-zero value "
        "(10 of 20 seeds cross lambda = 0 in Phase 10a, Figure 1b); the "
        "theorem alone does not pin lambda_max to zero, only to the value "
        "determined by the user's choice of ref.")

    _add_para(doc, "B.6 What is not proven.", bold=True)
    _add_para(doc,
        "We state four honest gaps. First, (H2') is an additional "
        "assumption beyond (H1)-(H5); it is verifiable for the synthetic "
        "Markovian input processes but is empirical for real series. "
        "Second, the concentration rate exp(- c / eta) in part (c) is an "
        "existence statement; constants c, C are not computed explicitly "
        "from the recurrence. Third, global convergence requires the "
        "projection Pi to bring trajectories into the basin of attraction "
        "of a stable equilibrium; when [g_min, g_max] intersects multiple "
        "basins, the limiting distribution is a mixture and no sharp "
        "Freidlin-Wentzell metastability analysis has been carried out. "
        "Fourth, the edge-of-chaos corollary B.5 does not imply "
        "lambda_max = 0; it only pins lambda_max to the user's choice of "
        "ref via the saturation geometry. Tightening these four points "
        "would upgrade Appendix B from local ergodic convergence to a "
        "sharp edge-of-chaos stability theorem; we view the present "
        "statement as a conditional stochastic-approximation result, not "
        "a full proof of edge-of-chaos control.")

    doc.save(doc_path)
    print(f"Written article : {doc_path}")


# ---------- RAPPORT (detaille) ----------

def make_report(doc_path, data):
    doc = Document()
    section = doc.sections[0]
    section.left_margin = Inches(0.9); section.right_margin = Inches(0.9)

    t = doc.add_paragraph()
    t.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = t.add_run("AURA - Rapport interne detaille")
    r.bold = True; r.font.size = Pt(18); r.font.name = "Calibri"
    sub = doc.add_paragraph()
    sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = sub.add_run("Phases 1 a 17 - Decembre 2026")
    r.italic = True; r.font.size = Pt(11); r.font.name = "Calibri"

    # Resume executif
    _add_heading(doc, "Resume executif", level=1)
    _add_para(doc,
        "AURA (Adaptive Unstable-Recurrent Architecture) est un RNN modulaire dont "
        "la dynamique recurrente est pilotee par un controleur de gain externe, "
        "non differentiable (detache de l'autograd). Le projet a traverse 16 phases, "
        "de l'audit du code original (Phase 1) a la validation causale par "
        "ablation (Phase 15bis).")
    _add_para(doc, "Principaux resultats :", bold=True)
    _add_para(doc,
        "  - Phase 10a : W gele a rho = 0.9, n = 20. Entropy bat fixed sur RMSE_100 "
        "avec p = 0.003, Cohen d = 0.87.")
    _add_para(doc,
        "  - Phase 12 : W entrainable, rho_init = 1.3, n = 20. Effet confirme : "
        "Delta = +0.245, d = 0.62, p = 0.024.")
    _add_para(doc,
        "  - Phase 15bis (cle) : ablation causale. random (gain qui bouge sans info) "
        "ne bat PAS fixed. Entropy ecrase random : d = +1.05, p = 0.0005. "
        "Le SIGNAL d'entropy cause le benefice, pas le mouvement du gain.")
    _add_para(doc,
        "  - Phase 16 : generalisation a 3 autres taches non-stationnaires "
        "(regime_switch_3, chirp, lorenz_drift). Entropy > fixed en direction sur "
        "4/4 taches, 2/4 significatives. La these generalise au-dela de "
        "regime_switch.")
    _add_para(doc,
        "  - Phase 17 : scope. Train stationnaire + test regime nouveau : entropy "
        "PIRE (d=-0.85). Train+test stationnaires : entropy PIRE (d=-1.00). "
        "Non-stat d'entrainement NECESSAIRE pour le benefice. Refute l'idee "
        "d'adaptation online cost-free.")
    _add_para(doc,
        "  - Phases 10b/13/14/15 : 4 datasets reels (ETTh1, ETTh2, ETTm1, Sunspots). "
        "Aucun benefice detecte, meme avec tuning. Scope limit : controle "
        "adaptatif utile seulement si non-stationnarite exploitable.")

    # Chronologie
    _add_heading(doc, "1. Chronologie du projet", level=1)
    phases = [
        ("Phase 1 (2026-12-07)", "Audit",
         "Reproduction du run original AURA v0.1 (reference/). Identification des "
         "bugs B1-B4 et risques R1-R6. GRU bat AURA v0.1 d'un facteur 2.6x sur Lorenz."),
        ("Phase 2 (2026-12-07)", "Nettoyage et fiabilisation",
         "Fix B1 (double boucle RK4 morte). Fix B2 : controleur detache via "
         "torch.no_grad() + .detach(). Fix B3 : agregation MSE sur DataLoader entier. "
         "Fix B4 : evaluation one-step vs auto-regressive distinguees."),
        ("Phase 3", "Baselines etendues",
         "Ajout Persistence, MLPWindow, VanillaRNN, GRU, ESN. Protocole multi-seed "
         "avec rapport de parametres."),
        ("Phase 4", "AURA modulaire",
         "Refactoring AURA avec controleurs pluggables (fixed/novelty/error/hybrid)."),
        ("Phase 5", "Option B.2 (rebuild + 3 baselines ambitieux)",
         "Tentative d'une architecture plus ambitieuse. Resultats non concluants. "
         "Reframing du projet vers 'briser les regles et observer'."),
        ("Phase 6", "4 experiences de rule-breaking",
         "R1 Flossing lambda > 0 ; R2 extreme gain ; R3 freeze W ; R4 cross-task "
         "transfer. R3 fournit le premier signal clair que le controleur apporte "
         "quelque chose."),
        ("Phase 7", "Deep-dive R3",
         "Croisement controleur x rho (48 runs, 3 seeds). Hybrid bat fixed de 12%, "
         "variance reduite de 36%."),
        ("Phase 8", "Triple validation en parallele",
         "8a : n = 10 sweet spot. 8b : Mackey-Glass. 8c : parametres egalises. "
         "67 runs au total. Entropy > fixed avec p = 0.10 (tendance)."),
        ("Phase 9", "Dataset reel initial (NYC Taxi)",
         "Premier passage sur un dataset reel (log1p transform). Resultats "
         "exploratoires."),
        ("Chantier B (2026-12-09)", "Analyse mathematique",
         "Trois propositions formalisees. Document docs/math_analysis.md (5 pages, "
         "PDF genere via matplotlib + reportlab)."),
        ("Phase 10a (2026-12-09)", "Validation statistique n = 20",
         "Passage de n = 10 a n = 20 sur sweet spot regime_switch (W gele, rho = 0.9). "
         "entropy vs fixed : p = 0.003, d = 0.87. **Resultat principal de l'article.**"),
        ("Phase 10b (2026-12-09)", "ETTh1 Oil Temperature",
         "Benchmark Zhou 2021. Entropy maintient lambda > 0 sur donnees reelles "
         "(premier resultat hors jouets). Mais RNN/GRU battent AURAv2 sur h100. "
         "Limite honnete : AURAv2 inutile en regime quasi-periodique."),
        ("Phase 11 (2026-12-09)", "W entrainable, sweep rho (n = 3)",
         "48 runs (4 controleurs x 4 rho x 3 seeds). Effet survit : d = 0.63 (rho 0.9) "
         "a 1.11 (rho 1.3). rho_final ~ rho_init. BPTT ne detruit pas l'init."),
        ("Phase 12 (2026-12-09)", "Confirmation n = 20, rho = 1.3, W entrainable",
         "40 runs (fixed, entropy x 20 seeds) a rho_init = 1.3. "
         "Delta = +0.245, d = 0.62, p = 0.024 : entropy > fixed confirme avec W libre."),
        ("Phase 13 (2026-12-10)", "Datasets reels : ETTh2, ETTm1, Sunspots",
         "36 runs sur 3 datasets reels, n = 3 par cellule. Entropy n'ameliore sur "
         "aucun. Diagnostic : entropy pousse le gain monoton vers le haut, sans "
         "autoregulation sur series regulieres."),
        ("Phase 14 (2026-12-10)", "Ratio controller - autoregulation",
         "Nouveau controleur : signal = ref - out_vol/in_vol. 24 runs (4 datasets "
         "x 2 controleurs x 3 seeds). Ratio bouge dans le bon sens (monte sur chaos, "
         "baisse sur regulier) mais ne bat fixed sur aucun dataset avec n=3."),
        ("Phase 15 (2026-12-10)", "Tuning ratio sur ETTm1, n = 6",
         "24 runs : fixed + ratio ref in {0.5, 1.0, 1.5}, n = 6. Ratio r=0.5 affiche "
         "-1.2% (p ~= 0.19, NS). Explique par gain qui s'ecrase a 0.57 : equivalent "
         "a un petit gain fixe, pas une adaptation gagnante."),
        ("Phase 15bis (2026-12-11)", "Ablation causale - random vs entropy",
         "60 runs (fixed, entropy, random x 20 seeds). random - entropy : d = +1.05, "
         "p = 0.0005. Validation causale : le signal d'entropy, pas le mouvement, "
         "cause le benefice."),
        ("Phase 16 (2026-12-11)", "Generalisation synthetique",
         "80 runs sur 4 taches non-stationnaires. 4/4 taches : entropy > fixed en "
         "direction. 2/4 significatives (regime_switch_3 p=0.050, lorenz_drift "
         "p=0.024, d=0.88). La these se generalise."),
        ("Phase 17 (2026-12-11)", "Scope : non-stat d'entrainement necessaire",
         "40 runs. Train stationnaire + test regime nouveau : entropy PIRE "
         "(d=-0.85, p=0.029). Train + test stationnaires : entropy PIRE "
         "(d=-1.00, p=0.013). Refute l'adaptation online magique et isole "
         "la condition : non-stat d'entrainement necessaire."),
    ]
    rows = [[p, title, desc] for (p, title, desc) in phases]
    _add_table(doc, ["Phase", "Titre", "Resume"], rows,
               widths=[1.4, 1.8, 3.5])

    # 2. Architecture
    _add_heading(doc, "2. Architecture AURAv2 (complete)", level=1)
    _add_para(doc,
        "AURAv2 est un reseau recurrent a un seul layer de taille cachee "
        "H = 64, augmente d'une trace memoire lente m_t et d'un controleur "
        "de gain scalaire g_t detache du graphe autograd. Cette section "
        "detaille toutes les equations, l'initialisation, l'ensemble des "
        "hyperparametres, et la justification des choix par rapport a "
        "AURA v0.1.")

    _add_figure(doc, FIGURES / "architecture.png",
                "Figure 2.0 - Schema d'architecture AURAv2. Coeur "
                "recurrent (bleu), memoire lente (orange), controleur "
                "detache (rouge).",
                width_in=6.6)

    _add_para(doc, "2.1 Equations completes.", bold=True)
    _add_para(doc,
        "Soient x_t in R^{d_x} l'entree, h_t in R^H l'etat cache rapide, "
        "m_t in R^H la trace memoire lente, y_t in R^{d_y} la prediction. "
        "Pour chaque pas t = 1, ..., T :")
    _add_math(doc, r"\mathrm{pre}_t = g_t \cdot (W h_{t-1}) + U x_t + V m_{t-1}")
    _add_math(doc, r"h_t = \tanh(\mathrm{pre}_t)")
    _add_math(doc, r"m_t = (1 - \beta)\, m_{t-1} + \beta\, h_t")
    _add_math(doc, r"y_t = W_{\mathrm{out}2} \tanh(W_{\mathrm{out}1} [h_t; m_t] + b_{\mathrm{out}1}) + b_{\mathrm{out}2}")
    _add_para(doc,
        "Le gain g_t suit la recursion de controleur (details en 2.3) :")
    _add_math(doc, r"g_t = \mathrm{clip}\bigl(g_{t-1} + \eta_{\mathrm{ctrl}} \cdot (s_t - \mathrm{ref}),\ [g_{\min}, g_{\max}]\bigr)")
    _add_para(doc,
        "ou s_t est le signal du controleur (volatilite de sortie, nouveaute "
        "d'entree, erreur online, ratio volatilites, etc.), ref est un "
        "scalaire de reference, eta_ctrl un pas d'adaptation. Toutes les "
        "quantites intervenant dans la mise a jour de g_t passent par un "
        ".detach() : la gradient de la loss ne peut pas remonter via g_t.")

    _add_para(doc, "2.2 Parametres et dimensions.", bold=True)
    _add_para(doc,
        "Compte des parametres entrainables (H = 64, d_x = d_y = 1) :")
    _add_table(doc,
        ["Parametre", "Shape", "Nombre", "Note"],
        [["W (recurrent)", "(H, H)", "4 096",
          "Orthogonal init, rescale par rho init (Prop 1)"],
         ["U (input)", "(H, d_x)", "64", "Xavier init"],
         ["V (memory -> pre)", "(H, H)", "4 096", "Xavier init"],
         ["W_out1", "(H, 2H)", "8 192", "Xavier init, tete de lecture"],
         ["b_out1", "(H,)", "64", ""],
         ["W_out2", "(d_y, H)", "64", ""],
         ["b_out2", "(d_y,)", "1", ""],
         ["TOTAL", "-", "16 577", "comparable a GRU H=80 (17 760)"]],
        widths=[1.5, 1.0, 1.0, 2.5])
    _add_para(doc,
        "Parametre NON-entrainable : g_0 = 1.2 (gain initial), g_t suit la "
        "regle du controleur. Le vecteur g_t est un scalaire par batch "
        "(partage sur toute la dimension cachee).")

    _add_para(doc, "2.3 Les 8 controleurs pluggables.", bold=True)
    _add_para(doc,
        "Le signal s_t pilote la mise a jour du gain. Les 8 variantes "
        "utilisees dans l'etude :")
    _add_table(doc,
        ["Controleur", "Signal s_t", "Reference", "Utilisation"],
        [["fixed", "s_t = ref (immobile)", "n/a", "baseline (Phases 10a, 11, 12, 15bis)"],
         ["novelty", "|x_t - x_{t-1}|", "0.15", "controleur original AURA v0.1"],
         ["error", "|y_{t-1} - x_t|", "0.05", "erreur online (phase prelim)"],
         ["hybrid", "0.5 novelty + 0.5 error", "mixed", "intermediaire (Phase 10a)"],
         ["entropy", "|y_{t-1} - y_{t-2}|", "0.05",
          "volatilite de sortie - **controleur principal**"],
         ["uncertainty", "log sigma_{t-1}", "0.1",
          "tete probabiliste (Phase 5)"],
         ["ratio", "ref - out_vol/(in_vol + eps)", "1.0",
          "autoregulation (Phase 14, 15)"],
         ["random", "eta_r ~ N(0, 0.05^2)", "0",
          "**ablation causale Phase 15bis**"]],
        widths=[1.1, 2.0, 0.9, 2.0])
    _add_para(doc,
        "Note terminologique importante : le controleur 'entropy' ne lit PAS "
        "une entropie au sens de Shannon. Il lit la volatilite L1 des sorties "
        "|y_{t-1} - y_{t-2}|. Le nom 'entropy' est conserve pour continuite "
        "avec le code et les drafts anterieurs ; un lecteur strict peut "
        "substituer 'output-volatility controller' partout. Le mecanisme "
        "etudie ne depend pas de la nomenclature.", italic=True)

    _add_para(doc, "2.4 Initialisation.", bold=True)
    _add_para(doc,
        "1. W recurrent : init orthogonal (nn.init.orthogonal_) de norme "
        "spectrale 1, puis rescale pour cibler rho(W) = rho_init. La norme "
        "spectrale est estimee par iteration de puissance (100 iterations) "
        "et W est multiplie par rho_init / rho_mesure.")
    _add_para(doc,
        "2. U, V, W_out1, W_out2 : Xavier uniform.")
    _add_para(doc,
        "3. Biais : zeros.")
    _add_para(doc,
        "4. Etats initiaux : h_0 = 0, m_0 = 0, g_0 = 1.2.")

    _add_para(doc, "2.5 Hyperparametres de reference.", bold=True)
    _add_table(doc,
        ["Hyperparam", "Valeur", "Role"],
        [["H (hidden size)", "64", "Capacite de representation"],
         ["alpha", "1.0", "Pas de mix convexe (vs v0.1 : alpha = 0.35)"],
         ["beta (memoire)", "0.04", "Taux de lissage de la trace lente"],
         ["g_0 (gain init)", "1.2", ""],
         ["g_min, g_max", "0.5, 4.0", "Bornes de clipping du gain"],
         ["eta_ctrl", "0.02", "Pas d'adaptation du controleur"],
         ["rho_init", "1.3 (Phases 11-19ter) / 0.9 (Phase 10a frozen W)",
          "Rayon spectral cible pour init W"],
         ["entropy_reference", "0.05",
          "Ref pour controleur 'entropy'"],
         ["window", "64", "Longueur de fenetre d'entrainement"],
         ["horizon", "100", "Horizon auto-regressif d'evaluation"],
         ["batch_size", "64", ""],
         ["epochs", "20", "Entrainement"],
         ["patience", "5", "Early stopping"],
         ["optimizer", "Adam(lr=1e-3)", ""],
         ["grad_clip", "1.0", ""]],
        widths=[1.8, 1.8, 3.0])

    _add_para(doc, "2.6 Differences vs AURA v0.1 (reference/).", bold=True)
    _add_para(doc,
        "AURAv2 est un rebuild complet. Changements majeurs :")
    _add_para(doc,
        "  - **alpha = 1** (vs v0.1 : alpha = 0.35) : plus de mix convexe "
        "qui amortissait la dynamique. h_t = tanh(pre_t) direct.")
    _add_para(doc,
        "  - **g_max = 4** (vs 2.5) : permet au gain de pousser lambda > 0.")
    _add_para(doc,
        "  - **rho_init = 1.1 par defaut** (vs 0.95) : W initialise au-dessus "
        "de la stabilite, pour autoriser lambda_max > 0.")
    _add_para(doc,
        "  - **2 nouveaux controleurs** : entropy (volatilite sortie) et "
        "uncertainty (log-sigma apprise).")
    _add_para(doc,
        "  - **Controleur detache rigoureusement** (bug B2 corrige) : "
        ".detach() + torch.no_grad() sur toutes les variables du controleur. "
        "AURA v0.1 avait un double chemin de gradient implicite.")
    _add_para(doc,
        "  - **Evaluation separee** one-step MSE vs auto-regressive RMSE "
        "a horizon 10, 50, 100 (bug B4 corrige). La metrique principale "
        "des phases 10+ est auto_rmse_h100.")

    _add_para(doc, "2.7 Implementation (src/).", bold=True)
    _add_para(doc,
        "  - src/models.py : classes AURA, AURAv2, VanillaRNN, GRUBaseline, "
        "ESN, MLPWindow, Persistence. Fabrique build_model(name, cfg). "
        "591 lignes.")
    _add_para(doc,
        "  - src/config.py : dataclass Config avec toutes les cles "
        "d'hyperparametres. Immutable (frozen=False, mais convention).")
    _add_para(doc,
        "  - src/training.py : boucle train_model(), early stopping, "
        "grad clip, flossing optionnel (Phase 6), NLL gaussienne pour "
        "controleur uncertainty.")
    _add_para(doc,
        "  - src/data.py : get_series(cfg), chronological_split 70/15/15, "
        "make_loaders, SHA256 check pour datasets reels.")
    _add_para(doc,
        "  - src/dynamics.py : lyapunov_v2() estimateur Benettin a deux "
        "trajectoires (perturbation epsilon = 1e-6, renormalisation "
        "chaque pas, moyenne sur 500 pas).")
    _add_para(doc,
        "  - src/evaluation.py : one_step_metrics, "
        "multi_horizon_curve(n_starts=32), auto_rmse_h{10,50,100}.")
    _add_para(doc,
        "  - src/seeding.py : set_seed() sur Python random, NumPy, Torch "
        "CPU+CUDA. Deterministe.")
    _add_para(doc,
        "  - aura/ : package pip-installable (aura-rnn v0.1.0). "
        "AURAv2Forecaster (sklearn-like), AURAv2 (nn.Module), "
        "aura.controllers.* (standalones).")

    # 2bis. Fondements mathematiques
    _add_heading(doc, "2bis. Fondements mathematiques", level=1)
    _add_para(doc,
        "Les trois propositions enoncees dans l'article (Section 3) et "
        "demontrees en detail dans son Annexe A sont resumees ici. Pour la "
        "demonstration formelle complete, se referer a Appendix A de "
        "AURA_article.docx.")
    _add_para(doc, "Proposition 1 (Decomposition du Jacobien).", bold=True)
    _add_para(doc,
        "J_t = D_t * g_t * W avec D_t = diag(1 - tanh^2(pre_t)). "
        "Par sous-multiplicativite et factorisation du scalaire : "
        "||J_t||_op <= ||D_t||_op * g_t * ||W||_op, avec ||D_t||_op dans [0,1]. "
        "Condition suffisante de contraction a un pas : g_t * ||W||_op <= 1.")
    _add_para(doc, "Proposition 2 (Feedback auto-stabilisant pour entropy).",
              bold=True)
    _add_para(doc,
        "Sous ergodicite, on definit phi(g) := E[s_t | g] ou s_t = |y_{t-1} - "
        "y_{t-2}|. phi est non-monotone : branche non-saturee croissante, "
        "branche saturee decroissante (apres le coude de saturation du tanh). "
        "Le point fixe stable g* = phi^{-1}(ref) se trouve sur la branche "
        "saturee avec phi'(g*) < 0. La linearisation donne "
        "delta_{t+1} = (1 + eta * phi'(g*)) * delta_t ; elle contracte pour "
        "0 < eta < 2/|phi'(g*)|. Mecanisme : gain up -> saturation tanh -> "
        "D_t,ii -> 0 -> volatilite s_t decroit -> gain redescend.")
    _add_para(doc, "Proposition 3 (Exposant de Lyapunov en champ moyen).",
              bold=True)
    _add_para(doc,
        "Par Furstenberg-Kesten / Oseledets, lambda_max = lim (1/T) log "
        "||prod J_t||_op existe p.s. Borne sup par sous-multiplicativite, "
        "moyennes temporelles convergent par Birkhoff, et (1/T) log ||W^T||_op "
        "-> log rho(W) par la formule de Gelfand. Sous l'hypothese d'independance "
        "mean-field standard (Schoenholz et al. 2017, Chen et al. 2018) : "
        "lambda_max ~= log rho(W) + E[log g_t] + E[log ||D_t||_op]. Le "
        "controleur agit uniquement sur les deux derniers termes ; il ne "
        "touche pas W.")
    _add_para(doc,
        "Verification empirique. La borne mean-field (Prop 3) et l'estimateur "
        "Benettin a deux trajectoires (Section 4.2, Figure 1b de l'article) "
        "concordent a moins de 0.05 nats par pas sur les experiences Phase 10a.")
    _add_para(doc, "Convergence stochastique (Appendix B de l'article).",
              bold=True)
    _add_para(doc,
        "La Prop 2 ne porte que sur la recursion moyennee deterministe. "
        "L'Annexe B de l'article etend ce resultat au systeme stochastique "
        "via l'approximation stochastique a deux echelles (Benveniste-Metivier-"
        "Priouret 1990 ; Kushner-Yin 2003 ; Borkar 2008). Sous cinq "
        "hypotheses (H1-H5 : ergodicite de l'entree, ergodicite geometrique "
        "uniforme de la chaine rapide, continuite Lipschitz de la mesure "
        "invariante en g, attracteur regulier a derivee negative, pas eta "
        "petit), le Theoreme B.3 donne : (a) tracking a.s. de l'ODE "
        "moyenne par interpolation lineaire ; (b) recurrence de Harris "
        "positive du processus joint (g_t, Z_t) sur le compact, avec "
        "distribution invariante unique mu_eta ; (c) concentration "
        "exponentielle en 1/eta de mu_eta autour des equilibres stables "
        "(argument Freidlin-Wentzell). Le corollaire B.5 transforme ce "
        "resultat stochastique en 'edge-of-chaos' sous l'hypothese "
        "supplementaire que la decomposition mean-field de Prop 3 est "
        "serree ; sans cette hypothese, le theoreme garantit la "
        "concentration de g_t sur l'equilibre choisi par le reference, "
        "pas forcement lambda_max = 0.")

    # 2ter - Demonstrations completes en francais
    _add_heading(doc, "2ter. Demonstrations completes (francais)", level=1)
    _add_para(doc,
        "Cette section reproduit en francais les demonstrations detaillees "
        "de l'Annexe A de l'article anglais, avec le Jacobien complet sur "
        "etat augmente (correction majeure en reponse au reviewer "
        "externe).")

    _add_para(doc, "2ter.1 Demonstration de la Proposition 1.", bold=True)
    _add_para(doc,
        "Soit la recurrence h_t = tanh(g_t W h_{t-1} + U x_t + V m_{t-1}). "
        "On fixe m_{t-1} et g_t (ces quantites sont des fonctions "
        "d'etats precedents ou du controleur detache). Par la regle de "
        "la chaine applique a la composition f = tanh o L ou L est "
        "l'application lineaire L(h) = g_t W h + U x_t + V m_{t-1} :")
    _add_math(doc, r"J_t = \frac{\partial h_t}{\partial h_{t-1}} = \mathrm{diag}(\tanh'(\mathrm{pre}_t)) \cdot \frac{\partial L}{\partial h_{t-1}} = \mathrm{diag}(1 - \tanh^2(\mathrm{pre}_t)) \cdot (g_t W) = D_t \cdot g_t \cdot W.")
    _add_para(doc,
        "La factorisation utilise la commutativite scalaire-matrice. "
        "D_t est diagonale a entrees dans [0, 1] donc ||D_t||_op "
        "= max_i D_t,ii <= 1. Par sous-multiplicativite :")
    _add_math(doc, r"\|J_t\|_{\mathrm{op}} \leq \|D_t\|_{\mathrm{op}} \cdot g_t \cdot \|W\|_{\mathrm{op}} \leq g_t\, \|W\|_{\mathrm{op}}.")
    _add_para(doc,
        "Condition suffisante de contraction a un pas : "
        "g_t ||W||_op <= 1. Reciproque : g_t ||W||_op > 1 necessaire "
        "mais non suffisant pour divergence, D_t peut saturer. CQFD.")

    _add_para(doc, "2ter.1bis Jacobien complet sur etat augmente (h, m).",
              bold=True)
    _add_para(doc,
        "Reponse au reviewer. On derive le Jacobien complet sur "
        "z_t = (h_t; m_t) in R^{2H} et on montre que pour beta = 0.04 "
        "(default experiences), l'analyse h-seule capture la valeur "
        "propre dominante au premier ordre.")
    _add_para(doc,
        "Avec g_t fige, par la regle de la chaine :")
    _add_math(doc, r"J_t^{\mathrm{full}} = \begin{pmatrix} D_t g_t W & D_t V \\ \beta D_t g_t W & (1-\beta) I + \beta D_t V \end{pmatrix}.")
    _add_para(doc,
        "Borne operatrice par Frobenius-majoration :")
    _add_math(doc, r"\|J_t^{\mathrm{full}}\|_{\mathrm{op}} \leq \sqrt{(1+\beta^2) g_t^2 \|W\|_{\mathrm{op}}^2 + \|V\|_{\mathrm{op}}^2 + ((1-\beta) + \beta \|V\|_{\mathrm{op}})^2}.")
    _add_para(doc,
        "Deux regimes : (i) edge-of-chaos g_t ||W||_op > 1 : bloc h-h "
        "domine, ||J_t^full||_op ~= g_t ||D_t||_op ||W||_op + "
        "O(||V||_op, beta) ; (ii) contractif g_t ||W||_op < 1-beta : "
        "bloc m-m domine, systeme deja contractif.")
    _add_para(doc,
        "Lyapunov : lambda_max^full <= max(lambda_max^h, log(1-beta)) "
        "+ O(||V||_op). Pour beta = 0.04, log(1-beta) = -0.041, "
        "strictement negatif : des que lambda_max^h >= 0 (regime "
        "d'interet), les deux coincident au premier ordre. Verification "
        "empirique : Benettin perturbe (h, m), concordance mean-field "
        "h-seule a moins de 0.05 nat/pas.")

    _add_para(doc, "2ter.2 Demonstration de la Proposition 2.", bold=True)
    _add_para(doc,
        "Boucle fermee (g_t, s_t) sous g_t = clip(g_{t-1} + eta (s_t - ref)).")
    _add_para(doc,
        "**H1 (bornitude).** ||y_t|| <= C_y par tanh + readout Lipschitz. "
        "s_t <= 2 C_y.")
    _add_para(doc,
        "**H2 (reponse stationnaire).** Il existe phi : [g_min, g_max] "
        "-> [0, 2 C_y] continue bornee telle que E[s_t | g] = phi(g). "
        "Aucune monotonicite requise.")
    _add_para(doc,
        "**H3 (geometrie saturation).** phi est C^1 non-monotone : "
        "phi' > 0 pour g petit (branche non-saturee), phi' < 0 pour g "
        "grand (saturation tanh). Pic en g_peak. On suppose ref < "
        "phi(g_peak) : phi(g) = ref admet g* > g_peak sur branche "
        "saturee, phi'(g*) < 0, |phi'(g*)| <= L.")
    _add_para(doc,
        "Note : H2/H3 ne sont plus contradictoires (correction reviewer). "
        "Avant : H2 'non-decroissante', H3 'branche decroissante' -> "
        "incoherent. Maintenant H2 ne contraint plus la monotonicite.",
        italic=True)
    _add_para(doc,
        "**Linearisation averaged.** delta_t := g_t - g*, "
        "g_{t+1} = g_t + eta (phi(g_t) - ref) donne "
        "delta_{t+1} = (1 + eta phi'(g*)) delta_t + O(delta_t^2). "
        "phi'(g*) < 0 => |1 + eta phi'(g*)| < 1 pour "
        "0 < eta < 2/L : g* localement asymptotiquement stable.")
    _add_para(doc,
        "**Mecanisme.** Augmenter g_t -> saturation tanh -> D_t,ii -> 0 "
        "-> s_t decroit -> g_t redescend. Feedback negatif auto-"
        "stabilisant. Edge-of-chaos : au point fixe "
        "E[||D_t||_op] g* ||W||_op ~ 1 => lambda_max ~ 0. CQFD.")

    _add_para(doc, "2ter.3 Demonstration de la Proposition 3.", bold=True)
    _add_para(doc,
        "lambda_max = lim_T (1/T) log ||prod J_t||_op, Furstenberg-"
        "Kesten / Oseledets garantissent existence p.s. sous "
        "ergodicite. Sous-multiplicativite + Birkhoff + Gelfand "
        "(1/T log ||W^T|| -> log rho(W)) donnent la **borne** :")
    _add_math(doc, r"\lambda_{\max} \leq \log \rho(W) + \mathbb{E}[\log g_t] + \mathbb{E}[\log \|D_t\|_{\mathrm{op}}].")
    _add_para(doc,
        "Pour que l'inegalite devienne ~=, il faut l'alignement des "
        "directions dominantes avec celles de W et faible correlation "
        "entre fluctuations de log ||D_t|| / log g_t et ces "
        "directions : hypothese mean-field standard (Schoenholz 2017, "
        "Chen 2018). Controleur agit sur E[log g_t] et E[log ||D_t||] "
        "uniquement, pas sur W. Ecart empirique Benettin vs mean-field "
        "< 0.05 nat/pas.")

    # 2quater - Convergence stochastique complete
    _add_heading(doc,
        "2quater. Convergence stochastique du controleur",
        level=1)
    _add_para(doc,
        "Version francaise de l'Annexe B de l'article, avec "
        "corrections reviewer (ajout H2' minorisation, 4 gaps "
        "honnetes).")

    _add_para(doc, "2quater.1 Hypotheses.", bold=True)
    _add_para(doc,
        "(H1) entree phi-melangeante sur compact. (H2) ergodicite "
        "geometrique uniforme de la chaine Z gelee en g. "
        "(H3) g -> pi_g Lipschitz Wasserstein-1. "
        "(H4) EDO moyennee a attracteurs reguliers (phi'(g*) < 0 aux "
        "equilibres stables). "
        "(H5) 0 < eta < 2/L_phi. "
        "(H2') **AJOUTEE** : minorisation small-set, "
        "P((g,z), .) >= epsilon nu(.) sur I x A. Non implique par "
        "(H2) seul. Verifiable synthetique, empirique pour reel.")

    _add_para(doc, "2quater.2 Theoreme.", bold=True)
    _add_para(doc,
        "Sous (H1)-(H5) pour (a), + (H2') pour (b)-(c) : "
        "(a) **tracking a.s.** de l'EDO moyennee. "
        "(b) **mesure invariante** mu_eta unique sur [g_min, g_max] x "
        "Etat, chaine positivement Harris recurrente. "
        "(c) **concentration** quand eta -> 0 de la marginale g sur "
        "E_stable.")

    _add_para(doc, "2quater.3 Esquisse de preuves.", bold=True)
    _add_para(doc,
        "(a) Decomposition martingale + ergodique : "
        "g_{t+1} - g_t = eta (phi(g_t) - ref) + eta M_{t+1} + "
        "eta r_{t+1}. M martingale bornee par 2 C_y, r sommable p.s. "
        "par equation de Poisson sur (H2). Methode ODE : "
        "Benveniste-Metivier-Priouret 1990 II.2, Kushner-Yin 2003 "
        "Th. 5.3.1, Borkar 2008 Th. 2.1.")
    _add_para(doc,
        "(b) (H2') donne small-set, puis Meyn-Tweedie 2009 Th. 15.0.1 "
        "=> Harris recurrence positive => mu_eta unique.")
    _add_para(doc,
        "(c) V(g) := (g - g*)^2 est Lyapunov stricte sur U_* par (H4). "
        "Argument de derive + concentration Freidlin-Wentzell "
        "(Borkar 2008 chap. 10) : mu_eta(U_*^c) <= C exp(-c/eta). "
        "CQFD.")

    _add_para(doc, "2quater.4 Corollaire conditionnel edge-of-chaos.",
              bold=True)
    _add_para(doc,
        "Si (H1)-(H5) + (H2') + mean-field Prop 3 serree, alors a g* :")
    _add_math(doc, r"\lambda_{\max}(g^*) \approx \log \rho(W) + \log g^* + \mathbb{E}_{\pi_{g^*}}[\log \|D\|_{\mathrm{op}}].")
    _add_para(doc,
        "Important : le theoreme fixe lambda_max au CHOIX de ref par "
        "l'utilisateur via la geometrie de saturation ; il ne force "
        "PAS lambda_max = 0. Observation empirique : 10/20 seeds "
        "traversent 0 en Phase 10a (Fig. 1b).")

    _add_para(doc, "2quater.5 Quatre gaps non prouves (honnete).", bold=True)
    _add_para(doc,
        "  1. **(H2') additionnelle** non impliquee par (H2).")
    _add_para(doc,
        "  2. **Constantes c, C non-explicites** en part (c).")
    _add_para(doc,
        "  3. **Pas de metastabilite fine** si [g_min, g_max] croise "
        "plusieurs bassins.")
    _add_para(doc,
        "  4. **B.5 ne force PAS lambda = 0** : seulement "
        "lambda = lambda(ref).")
    _add_para(doc,
        "Resultat conditionnel d'approximation stochastique, pas "
        "preuve complete du controle edge-of-chaos.")

    # 3. Resultats Phase 10a
    _add_heading(doc, "3. Resultats Phase 10a (validation principale)", level=1)
    p10a = data["p10a_raw"]
    _add_para(doc, "Setup : regime_switch, n = 20, W gele a rho = 0.9, AURAv2, "
                   "hidden = 64, 20 epochs, patience 5.", bold=True)
    _add_figure(doc, FIGURES / "main_result.png",
                "Figure 1 (reprise). Distribution h100 et lambda_max par controleur.",
                width_in=6.4)
    rows = []
    for ctrl in ("fixed", "hybrid", "entropy"):
        sub = p10a[p10a.controller == ctrl]
        rows.append([ctrl, len(sub),
                     f"{sub.test_mse.mean():.3e}",
                     f"{sub.auto_rmse_h10.mean():.3f}",
                     f"{sub.auto_rmse_h50.mean():.3f}",
                     f"{sub.auto_rmse_h100.mean():.3f} +/- {sub.auto_rmse_h100.std(ddof=1):.3f}",
                     f"{sub.lambda_max.mean():+.4f}",
                     f"{(sub.lambda_max > 0).sum()}/{len(sub)}"])
    _add_para(doc, "Table 3.1 - Metriques detaillees Phase 10a.", bold=True)
    _add_table(doc, ["Ctrl", "n", "MSE 1-step", "h10", "h50", "h100 (m+/-s)",
                     "lambda_max", "lambda>0"], rows,
               widths=[0.9, 0.4, 1.0, 0.7, 0.7, 1.5, 1.0, 0.8])

    a = p10a[p10a.controller == "fixed"]["auto_rmse_h100"].to_numpy()
    b = p10a[p10a.controller == "entropy"]["auto_rmse_h100"].to_numpy()
    c = p10a[p10a.controller == "hybrid"]["auto_rmse_h100"].to_numpy()
    w_ae = _welch(a, b); w_ah = _welch(a, c)
    _add_para(doc, "Tests statistiques Welch (unilateral, fixed - X, h100) :",
              bold=True)
    _add_table(doc, ["Comparaison", "Delta", "t", "Cohen d", "df", "p"],
               [["fixed vs hybrid",  f"{w_ah['delta']:+.3f}", f"{w_ah['t']:+.2f}",
                 f"{w_ah['d']:+.2f}", f"{w_ah['df']:.1f}", f"{w_ah['p']:.3f}"],
                ["fixed vs entropy", f"{w_ae['delta']:+.3f}", f"{w_ae['t']:+.2f}",
                 f"{w_ae['d']:+.2f}", f"{w_ae['df']:.1f}", f"{w_ae['p']:.3f}"]],
               widths=[1.6, 0.8, 0.7, 0.9, 0.7, 0.8])

    # 4. Resultats Phase 11-12
    _add_heading(doc, "4. Resultats Phase 11 - W entrainable", level=1)
    p11_agg = data["p11_agg"]
    rows = []
    for _, r in p11_agg.iterrows():
        rows.append([r["controller"], f"{r['rho_init']:.1f}", int(r["n_seeds"]),
                     f"{r['test_mse_mean']:.3e}",
                     f"{r['auto_rmse_h100_mean']:.3f} +/- {r['auto_rmse_h100_std']:.3f}",
                     f"{r['lambda_max_mean']:+.4f}",
                     f"{r['rho_final_mean']:.2f}"])
    _add_para(doc, "Table 4.1 - Agregats Phase 11.", bold=True)
    _add_table(doc, ["Ctrl", "rho_init", "n", "MSE", "h100 (m+/-s)", "lambda", "rho_final"],
               rows, widths=[0.9, 0.9, 0.4, 1.0, 1.5, 0.9, 0.9])

    _add_para(doc, "Welch fixed vs entropy, par rho_init (Phase 11) :", bold=True)
    p11 = data["p11_raw"]
    rows = []
    for rho in sorted(p11.rho_init.unique()):
        af = p11[(p11.controller == "fixed") & (p11.rho_init == rho)]["auto_rmse_h100"].to_numpy()
        ae = p11[(p11.controller == "entropy") & (p11.rho_init == rho)]["auto_rmse_h100"].to_numpy()
        w = _welch(af, ae)
        rows.append([f"{rho:.1f}", f"{w['delta']:+.3f}", f"{w['t']:+.2f}",
                     f"{w['d']:+.2f}", f"{w['p']:.3f}"])
    _add_table(doc, ["rho_init", "Delta", "t", "Cohen d", "p"], rows,
               widths=[1.0, 1.0, 0.8, 1.0, 1.0])

    if data["p12_raw"] is not None:
        p12 = data["p12_raw"]
        af = p12[p12.controller == "fixed"]["auto_rmse_h100"].to_numpy()
        ae = p12[p12.controller == "entropy"]["auto_rmse_h100"].to_numpy()
        w = _welch(af, ae)
        _add_para(doc, "Phase 12 - confirmation n = 20 a rho_init = 1.3, W entrainable:",
                  bold=True)
        _add_para(doc, f"  Delta = {w['delta']:+.3f} | t = {w['t']:+.2f} | "
                       f"Cohen d = {w['d']:+.2f} | p = {w['p']:.4f}")
    else:
        _add_para(doc, "Phase 12 en cours au moment de la redaction.", italic=True)

    # 4bis - Ablation causale Phase 15bis
    _add_heading(doc, "4bis. Ablation causale Phase 15bis", level=1)
    _add_para(doc,
        "Objectif : isoler la contribution causale du signal d'entropy. Le gain "
        "qui bouge est-il regularisateur en soi (regularisation stochastique), ou "
        "est-ce specifiquement le signal out_vol - ref qui porte l'info utile ?",
        bold=False)
    _add_para(doc,
        "Setup : regime_switch, rho_init = 1.3, W entrainable, n = 20. "
        "Nouveau controleur 'random' : signal = randn * 0.05 (meme ordre de "
        "grandeur que entropy, mais aucune info). Trois bras : fixed, entropy, random.")
    if data["p15b"] is not None:
        p15b = data["p15b"]
        rows = []
        for ctrl in ("fixed", "entropy", "random"):
            sub = p15b[p15b.controller == ctrl]
            if len(sub) == 0:
                continue
            arr = sub["auto_rmse_h100"].to_numpy()
            lam = sub["lambda_max"].to_numpy()
            mse = sub["test_mse"].to_numpy()
            rows.append([ctrl, len(sub),
                         f"{mse.mean():.3e}",
                         f"{arr.mean():.3f} +/- {arr.std(ddof=1):.3f}",
                         f"{lam.mean():+.4f}"])
        _add_para(doc, "Table 4bis.1 - Agregats Phase 15bis.", bold=True)
        _add_table(doc, ["Ctrl", "n", "MSE", "h100", "lambda"], rows,
                   widths=[1.0, 0.5, 1.2, 1.6, 1.0])
        af = p15b[p15b.controller == "fixed"]["auto_rmse_h100"].to_numpy()
        ae = p15b[p15b.controller == "entropy"]["auto_rmse_h100"].to_numpy()
        ar = p15b[p15b.controller == "random"]["auto_rmse_h100"].to_numpy()
        w_fe = _welch(af, ae); w_fr = _welch(af, ar); w_re = _welch(ar, ae)
        _add_para(doc, "Tests Welch (unilateral, A - B, h100) :", bold=True)
        _add_table(doc, ["A - B", "Delta", "t", "Cohen d", "p"],
                   [["fixed - entropy", f"{w_fe['delta']:+.3f}", f"{w_fe['t']:+.2f}",
                     f"{w_fe['d']:+.2f}", f"{w_fe['p']:.4f}"],
                    ["fixed - random",  f"{w_fr['delta']:+.3f}", f"{w_fr['t']:+.2f}",
                     f"{w_fr['d']:+.2f}", f"{w_fr['p']:.4f}"],
                    ["random - entropy",f"{w_re['delta']:+.3f}", f"{w_re['t']:+.2f}",
                     f"{w_re['d']:+.2f}", f"{w_re['p']:.4f}"]],
                   widths=[1.6, 1.0, 0.8, 1.0, 1.0])
        _add_para(doc, "Interpretation :", bold=True)
        _add_para(doc,
            "  - fixed vs entropy : effet confirme (reproductible, meme chiffres que Phase 12).")
        _add_para(doc,
            "  - fixed vs random : random ne bat PAS fixed, trend meme defavorable. "
            "L'hypothese 'gain qui bouge = regularisation' est rejetee.")
        _add_para(doc,
            "  - random vs entropy : effet tres grand (d > 1) et tres significatif. "
            "Le signal d'entropy porte de l'information causale.")
        _add_para(doc,
            "  - Note dynamique : random produit lambda >> 0 (~ +0.55), chaos "
            "explosif. Entropy produit lambda ~ +0.03, chaos controle. Le controleur "
            "d'entropy ne se contente pas de bouger le gain : il le guide vers un "
            "regime dynamique utile.")

    # 4ter - Phase 16 generalisation synthetique
    if data["p16"] is not None:
        _add_heading(doc, "4ter. Generalisation synthetique Phase 16", level=1)
        _add_para(doc,
            "Objectif : tester si le benefice d'entropy sur regime_switch "
            "generalise a d'autres regimes non-stationnaires synthetiques.")
        _add_para(doc,
            "Setup : 4 taches x 2 controleurs (fixed, entropy) x 10 seeds = 80 runs.")
        _add_para(doc,
            "Taches : regime_switch (reconfirmation n=10), regime_switch_3 (3 "
            "switches de frequence), chirp (drift lineaire continu de frequence), "
            "lorenz_drift (Lorenz-63 avec rho derivant 24 -> 32, chaotique + "
            "non-stationnaire).")
        p16 = data["p16"]
        rows = []
        for task in ("regime_switch", "regime_switch_3", "chirp", "lorenz_drift"):
            af = p16[(p16.task == task) & (p16.controller == "fixed")]["auto_rmse_h100"].to_numpy()
            ae = p16[(p16.task == task) & (p16.controller == "entropy")]["auto_rmse_h100"].to_numpy()
            if len(af) == 0 or len(ae) == 0: continue
            w = _welch(af, ae)
            rows.append([task, f"{af.mean():.3f}+/-{af.std(ddof=1):.3f}",
                         f"{ae.mean():.3f}+/-{ae.std(ddof=1):.3f}",
                         f"{w['delta']:+.3f}", f"{w['d']:+.2f}", f"{w['p']:.4f}"])
        _add_para(doc, "Table 4ter.1 - Resultats Phase 16 (h100, n=10).", bold=True)
        _add_table(doc, ["Tache", "fixed h100", "entropy h100", "Delta", "d", "p"],
                   rows, widths=[1.5, 1.4, 1.4, 0.8, 0.7, 0.8])
        _add_para(doc,
            "  - 4/4 taches : entropy > fixed en direction (Delta > 0).")
        _add_para(doc,
            "  - 2/4 significatives alpha = 0.05 : regime_switch_3 (p=0.050), "
            "lorenz_drift (p=0.024).")
        _add_para(doc,
            "  - 2/4 en trend fort : regime_switch (p=0.068, d=0.67, reconfirmation "
            "Phase 12), chirp (p=0.101, d=0.57).")
        _add_para(doc,
            "  - Cohen d allant de 0.57 a 0.88 : tailles d'effet moyennes a larges "
            "dans tous les regimes testes.")
        _add_para(doc,
            "  - Interpretation : la these 'entropy aide quand il y a de la "
            "non-stationnarite a exploiter' est robuste a travers trois formes "
            "distinctes (discrete, continue, chaotique).")

    # 4quater - Phase 17 scope
    if data["p17"] is not None:
        _add_heading(doc, "4quater. Scope Phase 17 - non-stat d'entrainement necessaire", level=1)
        _add_para(doc,
            "Question : le benefice d'entropy depend-il de la non-stat au train, "
            "au test, ou des deux ? Phase 17 isole le cas 'train stationnaire'.")
        _add_para(doc,
            "Setup : 2 taches x 2 controleurs x 10 seeds = 40 runs. "
            "regime_switch_late : switch de frequence tardif (85 pct) donc train + val "
            "voient uniquement f=0.3, test uniquement f=0.9 jamais vu. "
            "sinusoids : 3 sinus incommensurables, parfaitement stationnaire partout "
            "(controle).")
        p17 = data["p17"]
        rows = []
        for task in ("regime_switch_late", "sinusoids"):
            af = p17[(p17.task == task) & (p17.controller == "fixed")]["auto_rmse_h100"].to_numpy()
            ae = p17[(p17.task == task) & (p17.controller == "entropy")]["auto_rmse_h100"].to_numpy()
            if len(af) == 0 or len(ae) == 0: continue
            w = _welch(af, ae)
            gf = p17[(p17.task == task) & (p17.controller == "fixed")]["gain_mean"].to_numpy()
            ge = p17[(p17.task == task) & (p17.controller == "entropy")]["gain_mean"].to_numpy()
            rows.append([task, f"{af.mean():.3f}+/-{af.std(ddof=1):.3f}",
                         f"{ae.mean():.3f}+/-{ae.std(ddof=1):.3f}",
                         f"{w['delta']:+.3f}", f"{w['d']:+.2f}", f"{w['p']:.4f}",
                         f"{gf.mean():.2f}/{ge.mean():.2f}"])
        _add_para(doc, "Table 4quater.1 - Phase 17 (h100, n=10). Attention : "
                       "Delta NEGATIF et grand => entropy est significativement PIRE.", bold=True)
        _add_table(doc, ["Tache", "fixed h100", "entropy h100", "Delta", "d", "p", "gain f/e"],
                   rows, widths=[1.5, 1.4, 1.4, 0.8, 0.6, 0.7, 0.8])
        _add_para(doc, "Interpretation :", bold=True)
        _add_para(doc,
            "  - Les DEUX conditions 'train stationnaire' donnent entropy significativement "
            "pire (d=-0.85 et d=-1.00). L'effet est grand, dans la MAUVAISE direction.")
        _add_para(doc,
            "  - Combine avec Phases 12/16 (train+test non-stat : entropy WINS) et les "
            "donnees reelles quasi-periodiques (13/14/15 : entropy fait match nul) : "
            "la variable critique est la non-stat d'entrainement.")
        _add_para(doc,
            "  - Grille train x test (stat x non-stat) : 3 cases sur 4 mesurees, "
            "cellule manquante = train non-stat + test stat, non testee. "
            "Pattern coherent avec 'non-stat au train necessaire'.")
        _add_para(doc,
            "  - Mecanisme probable : entraine sur stationnaire, le controleur apprend "
            "a bouger le gain en reaction au bruit, produisant des oscillations "
            "parasites qui degradent la memoire long-horizon.")
        _add_para(doc,
            "  - Consequence sur la claim 'drift online sans retrain' : "
            "REFUTEE. Un modele entraine sur f=0.3 pur, deploye sur f=0.9, se degrade "
            "- ET le controleur entropy aggrave la degradation (pas la compense).")

    # 4quinquies - Phase 18 real non-stat NAB
    if data["p18"] is not None:
        _add_heading(doc,
            "4quinquies. Donnees reelles non-stat Phase 18 (Axe 2 roadmap)",
            level=1)
        _add_para(doc,
            "Objectif : tester si l'avantage d'entropy sur regime_switch "
            "synthetique transfere a des series reelles explicitement non-"
            "stationnaires (NAB : labels de rupture documentes), par opposition "
            "aux benchmarks quasi-periodiques ETT/Sunspots de la Phase 13.")
        _add_para(doc,
            "Setup : 3 datasets x 2 controleurs (fixed, entropy) x 10 seeds = "
            "60 runs. rho_init=1.3, W entrainable, hidden=64, horizon=100. "
            "Datasets : nyc_taxi (10320 pts, marathon/Thanksgiving/blizzard/"
            "nouvel an), nab_ambient_temp (7267 pts horaires, panne HVAC), "
            "nab_machine_temp (22695 pts 5-min, drift de panne moteur).")
        p18 = data["p18"]
        rows = []
        for task in ("nyc_taxi", "nab_ambient_temp", "nab_machine_temp"):
            af = p18[(p18.task == task) & (p18.controller == "fixed")]["auto_rmse_h100"].to_numpy()
            ae = p18[(p18.task == task) & (p18.controller == "entropy")]["auto_rmse_h100"].to_numpy()
            if len(af) == 0 or len(ae) == 0: continue
            w = _welch(af, ae)
            lf = p18[(p18.task == task) & (p18.controller == "fixed")]["lambda_max"].to_numpy()
            le = p18[(p18.task == task) & (p18.controller == "entropy")]["lambda_max"].to_numpy()
            rows.append([task, f"{af.mean():.3f}+/-{af.std(ddof=1):.3f}",
                         f"{ae.mean():.3f}+/-{ae.std(ddof=1):.3f}",
                         f"{w['delta']:+.3f}", f"{w['d']:+.2f}", f"{w['p']:.4f}",
                         f"{lf.mean():+.3f}/{le.mean():+.3f}"])
        _add_para(doc, "Table 4quinquies.1 - Phase 18 (h100, n=10, Welch "
                       "fixed-entropy).", bold=True)
        _add_table(doc,
            ["Dataset", "fixed h100", "entropy h100", "Delta", "d", "p",
             "lam f/e"],
            rows,
            widths=[1.5, 1.3, 1.3, 0.7, 0.6, 0.6, 0.9])
        _add_para(doc, "Interpretation :", bold=True)
        _add_para(doc,
            "  - nyc_taxi : egalite statistique parfaite (d=-0.05, p=0.46). "
            "L'effet neutre d'entropy est coherent : la non-stat des evenements "
            "ponctuels (marathon, blizzard) ne se laisse pas exploiter par un "
            "gain scalaire homeostatique.")
        _add_para(doc,
            "  - nab_ambient_temp : petit trend favorable mais pas significatif "
            "(d=+0.25, p=0.28). n=10 insuffisant pour trancher ; n=20 pourrait "
            "confirmer ou refuter.")
        _add_para(doc,
            "  - nab_machine_temp : entropy SIGNIFICATIVEMENT PIRE (d=-0.81, "
            "p=0.034). Taille d'effet large dans la mauvaise direction. Le "
            "drift lent de panne moteur ne beneficie pas d'un gain adaptatif.")
        _add_para(doc,
            "  - Lambda_max : entropy pousse lambda a +0.08 a +0.13 (vs +0.01 "
            "a +0.03 en fixed) sur les 3 datasets, donc le controleur est actif. "
            "Le probleme est que l'edge-of-chaos n'aide pas sur ces "
            "non-stationnarites.")
        _add_para(doc,
            "  - Conclusion : la non-stationnarite au train est NECESSAIRE "
            "(Phase 17) mais pas SUFFISANTE (Phase 18). Il faut qu'elle soit "
            "RECURRENTE et STRUCTUREE (regime_switch, chirp, lorenz_drift : "
            "Phase 16). Les ruptures d'anomalie rares (NAB) et les cycles "
            "quasi-periodiques (ETT, Phase 13) n'y rentrent pas.")
        _add_para(doc,
            "  - Implication pour le papier : la portee operationnelle est "
            "plus etroite que ce que Phase 16 seule laissait croire. L'article "
            "integre ce resultat negatif honnete en Section 4.8.")

    # 4sexies - Phase 19 baselines modernes
    _add_heading(doc,
        "4sexies. Baselines modernes Phase 19 (Axe 3 roadmap)",
        level=2)
    _add_para(doc,
        "Objectif : positionner AURAv2 face aux architectures Transformer "
        "recentes (PatchTST, Informer, Autoformer) sur deux taches "
        "representatives. Setup : neuralforecast (Nixtla), input_size=64, "
        "h=100. Phase 19 : 3 seeds par cellule = 18 runs, 5369s CPU. "
        "Phase 19bis (extension) : n=10 Transformers sur regime_switch_3 = "
        "30 runs supplementaires, 12955s CPU, pour renforcer la comparaison "
        "statistique Welch+BH.")
    _add_para(doc,
        "Caveat methodologique CRUCIAL : les Transformers predisent "
        "l'horizon en une seule passe supervisee (direct multi-step), "
        "AURAv2 genere l'horizon de maniere autoregressive. Le protocole "
        "direct est structurellement plus facile que l'autoregressif. "
        "Cette comparaison n'est donc pas strictement apples-to-apples ; "
        "elle est indicative du cas d'usage natif de chaque architecture.")
    _add_para(doc,
        "Table 4sexies.1 - Phase 19 : AURAv2 vs Transformers (RMSE h100, "
        "Welch vs meilleur controleur AURAv2).", bold=True)
    _add_table(doc,
        ["Tache", "AURAv2 best", "PatchTST", "Informer", "Autoformer"],
        [
            ["regime_switch_3", "1.103 (entropy, n=10)",
             "2.076 (n=10, d=-2.94, q<1e-3)",
             "1.340 (n=10, d=-0.70, q=0.11)",
             "1.187 (n=10, d=-0.26, q=0.29)"],
            ["nab_machine_temp", "1.754 (fixed)",
             "0.427 (d=+2.81, p<1e-4)",
             "0.467 (d=+2.73, p<1e-4)",
             "0.489 (d=+2.68, p<1e-4)"],
        ],
        widths=[1.4, 1.4, 1.4, 1.2, 1.2])
    _add_para(doc, "Interpretation :", bold=True)
    _add_para(doc,
        "  - regime_switch_3 (synthetique, n=10 Transformers / Phase 19bis) : "
        "AURAv2-entropy ecrase PatchTST (d=-2.94, q<1e-3 BH) et reste "
        "statistiquement indistinguable d'Informer (q=0.11) et d'Autoformer "
        "(q=0.29) a FDR 0.05. AURAv2 tient donc "
        "la route sur la non-stat structuree, avec 2 ordres de grandeur de "
        "parametres en moins et CPU-only.")
    _add_para(doc,
        "  - nab_machine_temp (reel) : les 3 Transformers battent AURAv2 "
        "d'environ 4x (d>+2.68, p<1e-4). Partie attribuable au protocole "
        "direct vs autoregressif ; partie structurelle : la variance des "
        "Transformers (0.000-0.002) est 2-3 ordres de grandeur sous celle "
        "d'AURAv2 (0.521), ce qui suggere un vrai avantage architectural de "
        "l'attention direct-horizon sur les series longues avec anomalies "
        "sparses non-recurrentes.")
    _add_para(doc,
        "  - Conclusion no-free-lunch : chaque architecture gagne sur son "
        "regime natif. AURAv2 pour la non-stat structuree et recurrente "
        "(regime switch, chirp, Lorenz) ; Transformers pour la non-stat "
        "sparse et quasi-periodique longue portee (NAB industriel). "
        "L'article integre ce resultat en Section 4.9.")

    # 4septies - Phase 19ter AURAv2 direct multi-step (apples-to-apples)
    _add_heading(doc,
        "4septies. AURAv2-direct apples-to-apples Phase 19ter",
        level=2)
    _add_para(doc,
        "Objectif : reponse au caveat methodologique de la Phase 19. On "
        "remplace la readout single-step d'AURAv2 par une tete Linear(2H, "
        "100) qui predit l'horizon complet en une passe, exactement comme "
        "les Transformers. Le mecanisme AURA (W trainable, controleur gain, "
        "edge-of-chaos) est inchange ; seule la sortie change. 40 runs, "
        "6041s CPU.")
    _add_para(doc,
        "Table 4septies.1 - Phase 19ter : AURAv2-direct (meme protocole "
        "que Transformers) vs Phase 19 baselines (d / p vs AURAv2-direct-"
        "fixed).", bold=True)
    _add_table(doc,
        ["Tache", "AURAv2-direct fixed", "AURAv2-direct ent.",
         "PatchTST", "Informer", "Autoformer"],
        [
            ["regime_switch_3", "1.731+-0.130", "1.795+-0.071",
             "2.076 (n=10, d=-3.04, p<1e-5)",
             "1.340 (n=10, d=+2.88, p<1e-5)",
             "1.187 (n=10, d=+5.89, p<1e-6)"],
            ["nab_machine_temp", "1.552+-0.146", "1.508+-0.197",
             "0.427 (d=+8.54, p<1e-8)",
             "0.467 (d=+8.24, p<1e-8)",
             "0.489 (d=+8.07, p<1e-8)"],
        ],
        widths=[1.3, 1.0, 1.0, 1.1, 1.1, 1.1])
    _add_para(doc, "Interpretation :", bold=True)
    _add_para(doc,
        "  - Le protocole n'etait PAS la cause principale du gap NAB. "
        "Les Transformers continuent de battre AURAv2-direct ~3x (d>8, "
        "p<1e-8). Avantage architectural de l'attention sur etat recurrent "
        "compresse pour les series longues.")
    _add_para(doc,
        "  - Decouverte majeure : sur regime_switch_3, AURAv2-direct "
        "DEGRADE AURAv2 (1.73 fixed / 1.80 entropy) par rapport a "
        "AURAv2-autoregressif (1.50 fixed / 1.10 entropy). Le protocole "
        "autoregressif etait un AVANTAGE architectural pour AURAv2, pas "
        "un handicap. Explication : le controleur de gain depend de la "
        "volatilite des sorties au pas-par-pas ; en mode direct il ne "
        "tourne que sur la fenetre d'entree puis s'arrete, perdant "
        "exactement le mecanisme d'adaptation online etudie dans le papier.")
    _add_para(doc,
        "  - Consequence pour l'article : la Section 4.9 (AURAv2-"
        "autoregressif vs Transformers) reste la comparaison architecturale "
        "juste pour AURAv2 en tant que methode. Phase 19ter sert de "
        "controle protocole-matched. Conclusion revisee : AURAv2-"
        "autoregressif competitif avec Informer/Autoformer sur non-stat "
        "structuree ; aucune variante AURAv2 ne ferme le gap aux "
        "Transformers sur donnees NAB reelles.")

    # 5. ETTh1 + datasets reels (13, 14, 15)
    _add_heading(doc, "5. Resultats sur donnees reelles", level=1)
    p10b = data["p10b_agg"]
    rows = []
    for _, r in p10b.iterrows():
        rows.append([r["model"], r["controller"], int(r["n_params"]),
                     f"{r['test_mse_mean']:.3e}",
                     f"{r['auto_rmse_h10_mean']:.3f}",
                     f"{r['auto_rmse_h50_mean']:.3f}",
                     f"{r['auto_rmse_h100_mean']:.3f}"])
    _add_para(doc, "Table 5.1 - Agregats Phase 10b (ETTh1 OT, 3 seeds).", bold=True)
    _add_table(doc, ["Model", "Ctrl", "Params", "MSE", "h10", "h50", "h100"],
               rows, widths=[0.9, 1.0, 0.7, 1.0, 0.7, 0.7, 0.8])

    # Phase 13 - ETTh2, ETTm1, Sunspots
    if data["p13"] is not None:
        _add_heading(doc, "5.1 Phase 13 - ETTh2, ETTm1, Sunspots", level=2)
        _add_para(doc, "Setup : 3 datasets reels x 4 variantes (aura_v2 fixed, "
                       "aura_v2 entropy, gru, rnn) x 3 seeds = 36 runs.")
        p13 = data["p13"]
        rows = []
        for ds in sorted(p13.dataset.unique()):
            for model_k in ("aura_v2", "gru", "rnn"):
                sub = p13[(p13.dataset == ds) & (p13.model == model_k) if "model" in p13.columns else (p13.dataset == ds)]
                if "controller" in p13.columns:
                    for ctrl in sorted(sub.controller.unique()):
                        s2 = sub[sub.controller == ctrl]
                        if len(s2) == 0: continue
                        rows.append([ds, f"{model_k}/{ctrl}", len(s2),
                                     f"{s2['test_mse'].mean():.3e}"])
        _add_table(doc, ["Dataset", "Model/Ctrl", "n", "MSE"], rows,
                   widths=[1.2, 1.4, 0.5, 1.2])
        _add_para(doc,
            "Conclusion Phase 13 : entropy n'ameliore sur aucun des 3 datasets. "
            "Diagnostic : entropy sans autoregulation, pousse gain monoton vers "
            "le haut quelle que soit la volatilite d'entree.", italic=True)

    # Phase 14 - ratio controller
    if data["p14"] is not None:
        _add_heading(doc, "5.2 Phase 14 - Ratio controller (autoregulation)", level=2)
        _add_para(doc,
            "Nouveau controleur ratio : signal = ref - out_vol / (in_vol + eps). "
            "Autoregule : monte gain quand ratio < 1 (sous-signal), baisse quand "
            "ratio > 1 (sur-chaos). 4 datasets x 2 controleurs (fixed, ratio) x 3 seeds.")
        p14 = data["p14"]
        rows = []
        for ds in sorted(p14.dataset.unique()):
            for ctrl in ("fixed", "ratio"):
                sub = p14[(p14.dataset == ds) & (p14.controller == ctrl)]
                if len(sub) == 0: continue
                rows.append([ds, ctrl, len(sub),
                             f"{sub['test_mse'].mean():.3e}",
                             f"{sub['gain_mean'].mean():.2f}",
                             f"{sub['lambda_max'].mean():+.3f}"])
        _add_table(doc, ["Dataset", "Ctrl", "n", "MSE", "gain", "lambda"], rows,
                   widths=[1.2, 0.8, 0.5, 1.2, 0.8, 1.0])
        _add_para(doc,
            "Lecture : le controleur ratio BOUGE dans le bon sens (gain monte sur "
            "regime_switch chaotique, baisse sur etth2 regulier, reste stable "
            "sur ettm1/sunspots). Mais a n=3 aucune victoire n'est detectee.",
            italic=True)

    # Phase 15 - ratio tuning
    if data["p15"] is not None:
        _add_heading(doc, "5.3 Phase 15 - Tuning ratio sur ETTm1 (n=6)", level=2)
        _add_para(doc,
            "24 runs : fixed + ratio avec ref in {0.5, 1.0, 1.5}, n=6 seeds.")
        p15 = data["p15"]
        rows = []
        for v in ("fixed", "ratio_r0.5", "ratio_r1.0", "ratio_r1.5"):
            sub = p15[p15.variant == v]
            if len(sub) == 0: continue
            rows.append([v, len(sub),
                         f"{sub['test_mse'].mean():.3e} +/- {sub['test_mse'].std(ddof=1):.1e}",
                         f"{sub['gain_mean'].mean():.2f}",
                         f"{sub['lambda_max'].mean():+.3f}"])
        _add_table(doc, ["Variant", "n", "MSE", "gain", "lambda"], rows,
                   widths=[1.3, 0.5, 2.0, 0.8, 1.0])
        _add_para(doc,
            "Lecture : aucune variante ratio ne bat fixed de maniere significative. "
            "r=0.5 affiche un gain apparent de -1.2% (p ~= 0.19, NS) mais par un "
            "mecanisme trivial : gain s'ecrase a 0.57, quasi equivalent a 'petit "
            "gain fixe'. r=1.0 et r=1.5 identiques a fixed.", italic=True)

    # 6. Limites
    _add_heading(doc, "6. Limites et travaux futurs", level=1)
    _add_para(doc,
        "Cette section fait le bilan complet des limites connues apres "
        "Phases 10a a 19ter, incluant les critiques methodologiques "
        "recueillies via relecture externe.")

    _add_para(doc, "6.1 Limites theoriques.", bold=True)
    _add_para(doc,
        "  - **Preuves conditionnelles.** L'Annexe B etablit un resultat "
        "d'approximation stochastique sous (H1)-(H5)+(H2'), pas une "
        "preuve directe du controle de lambda_max. Le corollaire B.5 "
        "(edge-of-chaos) requiert en plus la tightness de la "
        "decomposition mean-field de Prop 3.")
    _add_para(doc,
        "  - **(H2') ajoutee.** La propriete de minorisation small-set "
        "n'est pas impliquee par le melange geometrique seul. Elle est "
        "verifiable pour les entrees synthetiques Markoviennes "
        "(phases 3-18) mais reste empirique pour ETT/NAB.")
    _add_para(doc,
        "  - **Prop 3 inegalite stricte.** La sous-multiplicativite "
        "donne une borne superieure ; l'approximation ~= exige un "
        "alignement des directions dominantes avec celles de W qu'on "
        "ne prouve pas analytiquement. Ecart empirique Benettin vs "
        "mean-field < 0.05 nat/pas.")
    _add_para(doc,
        "  - **Jacobien complet (correction majeure).** L'analyse de "
        "Prop 1 sur h-seul est insuffisante en toute rigueur ; on "
        "montre en 2ter.1bis que pour beta = 0.04 (default), les "
        "exposants de Lyapunov h-seul et (h,m) coincident au premier "
        "ordre. Hors de ce regime (beta grand), l'analyse "
        "augmentee 2H x 2H est requise.")

    _add_para(doc, "6.2 Limites experimentales.", bold=True)
    _add_para(doc,
        "  - **Benchmark principal mono-dimensionnel.** regime_switch, "
        "chirp, Lorenz drift, NAB : tous univaries (d_x = d_y = 1). "
        "Multi-dimensionnel (ECG arythmies, dynamiques neuronales, "
        "meteo extreme) reste a tester.")
    _add_para(doc,
        "  - **Donnees reelles non-stat limite.** 3 series NAB testees "
        "(Phase 18). nyc_taxi : nul. ambient_temp : trend "
        "non-significatif. machine_temp : entropy significativement "
        "PIRE (d=-0.81). Pas de victoire sur reel.")
    _add_para(doc,
        "  - **Quasi-periodique : perdant.** ETTh1/h2/m1, sunspots : "
        "GRU/RNN battent AURAv2 (Phases 10b, 13). Honnete.")
    _add_para(doc,
        "  - **Transformers modernes dominent reel.** Phase 19/19ter : "
        "PatchTST/Informer/Autoformer battent AURAv2 ~4x sur "
        "nab_machine_temp, meme en protocole direct. Ecart "
        "architectural.")
    _add_para(doc,
        "  - **Grille train x test incomplete.** Phase 17 teste 3/4 "
        "cellules. Manque : train non-stat + test stat (non testee, "
        "budget).")
    _add_para(doc,
        "  - **Hidden size fige H = 64.** Pas d'etude de scaling.")
    _add_para(doc,
        "  - **CPU uniquement.** Pas de GPU, budget total ~25 CPU-h.")
    _add_para(doc,
        "  - **Un horizon.** Window 96, evaluation h=100. ETT standards "
        "couvrent 96/192/336/720.")
    _add_para(doc,
        "  - **4 hyperparametres entropy non-tunes par tache** "
        "(eta_ctrl, g_min, g_max, ref). Sweep ratio sur ETTm1 "
        "(Phase 15) suggere que per-task tuning pourrait changer "
        "l'image.")

    _add_para(doc, "6.3 Limites statistiques.", bold=True)
    _add_para(doc,
        "  - **n = 3 pour Transformers sur nab_machine_temp** (Phase 19). "
        "Phase 19bis a etendu a n = 10 sur regime_switch_3 (Welch n = 10 "
        "AURA vs Informer : q = 0.11 ; vs Autoformer : q = 0.29 ; vs "
        "PatchTST : q < 1e-3).")
    _add_para(doc,
        "  - **BH correction (Phase 16).** Apres correction BH sur les "
        "4 taches, aucune ne passe FDR 0.05 individuellement. "
        "Direction 4/4 reste informative (prob 1/16 sous H0) mais "
        "pas une significance stricte.")
    _add_para(doc,
        "  - **Phase 10a / 12 restent les tests confirmatoires** "
        "pre-registres (n = 20, une comparaison principale par "
        "phase). p = 0.003 (frozen W) et p = 0.024 (trainable W).")

    _add_para(doc, "6.4 Limites de portee.", bold=True)
    _add_para(doc,
        "AURAv2 n'est PAS une architecture de prevision universelle. "
        "C'est un mecanisme specialise dont l'interet se manifeste "
        "**uniquement** quand la non-stationnarite d'entrainement est "
        "**structuree et recurrente** (switch de regime, chirp, "
        "Lorenz avec drift). Hors de ce regime :")
    _add_para(doc,
        "  - Series quasi-periodiques (ETT, sunspots) : AURAv2 bat "
        "par GRU/RNN.")
    _add_para(doc,
        "  - Series reelles avec anomalies sparses (NAB) : AURAv2 "
        "domine par Transformers.")
    _add_para(doc,
        "  - Entrainement stationnaire + test deployed sur regime "
        "nouveau : AURAv2 significativement PIRE que fixed.")

    _add_para(doc, "6.5 Travaux futurs priorises (apres relecture reviewer).",
              bold=True)
    _add_para(doc,
        "  1. **Preuve reviewer-proof de la convergence stochastique** : "
        "construction explicite de la minorisation (H2'), calcul des "
        "constantes de concentration, analyse metastabilite "
        "Freidlin-Wentzell.")
    _add_para(doc,
        "  2. **Multi-dimensionnel.** ECG arythmies, dynamiques "
        "neuronales. Changement de nature de la non-stationnarite.")
    _add_para(doc,
        "  3. **Phase 19bis n = 10 Transformers** (termine 2026-12-21) : "
        "sur regime_switch_3, AURAv2-entropy reste statistiquement "
        "indistinguable d'Informer (q = 0.11) et d'Autoformer (q = 0.29) "
        "apres correction BH ; seule la domination sur PatchTST survit "
        "au FDR 0.05.")
    _add_para(doc,
        "  4. **Edge-of-chaos adaptatif.** La vraie question "
        "scientifique souleve par les resultats : existe-t-il un "
        "lambda_max OPTIMAL par tache, different de zero ? AURAv2 "
        "pourrait apprendre a cibler ce lambda via le choix de ref.")
    _add_para(doc,
        "  5. **Horizons longs.** Tester h = 192, 336, 720 (standards "
        "ETT) sur regime_switch et NAB.")
    _add_para(doc,
        "  6. **Soumission TMLR / NeurIPS workshop.** Avec la "
        "contribution formulee honnetement : 'AURAv2 introduces a "
        "detached output-volatility-driven gain controller that "
        "modifies recurrent dynamics and improves long-horizon "
        "forecasting on selected structured synthetic non-stationary "
        "regimes, with an empirically delimited domain of validity.'")

    # 7. Scripts, donnees, reproductibilite
    _add_heading(doc, "7. Scripts, donnees, reproductibilite", level=1)
    _add_para(doc,
        "Repo public : https://github.com/niangmamath/aura. Package pip : "
        "aura-rnn v0.1.0 (MIT). Hardware : Intel x86-64, 32 GB RAM, "
        "CPU only. Python 3.14, PyTorch >= 2.0. Total ~25 CPU-heures "
        "pour reproduire l'ensemble.")

    _add_para(doc, "7.1 Scripts d'experimentation et runs.", bold=True)
    _add_table(doc,
        ["Phase", "Script", "Runs", "Date"],
        [["3", "src/experiments.py (baselines)", "variable", "2026-12-07"],
         ["4", "refactoring src/models.py", "n/a", "2026-12-07"],
         ["5", "AURAv2 rebuild", "n/a", "2026-12-07"],
         ["6", "scripts/phase6_rulebreak.py", "4 x 3 seeds", "2026-12-08"],
         ["7", "scripts/phase7_deepdive_r3.py", "48 (4x4x3)", "2026-12-08"],
         ["8a", "scripts/phase8a_n10_sweetspot.py", "30 (3x10)", "2026-12-08"],
         ["8b", "scripts/phase8b_mackeyglass.py", "variable", "2026-12-08"],
         ["8c", "scripts/phase8c_params_equalized.py", "variable", "2026-12-08"],
         ["9", "scripts/phase9_nyc_taxi.py", "variable", "2026-12-09"],
         ["10a", "scripts/phase10a_n20_sweetspot.py", "60 (3x20)", "2026-12-09"],
         ["10b", "scripts/phase10b_etth1.py", "15", "2026-12-09"],
         ["11", "scripts/phase11_wtrain.py", "48 (4x4x3)", "2026-12-09"],
         ["12", "scripts/phase12_wtrain_n20.py", "40 (2x20)", "2026-12-09"],
         ["13", "scripts/phase13_datasets_sweep.py", "36 (3x4x3)", "2026-12-10"],
         ["14", "scripts/phase14_ratio.py", "24 (4x2x3)", "2026-12-10"],
         ["15", "scripts/phase15_ratio_tune.py", "24 (4x6)", "2026-12-10"],
         ["15bis", "scripts/phase15bis_random_ablation.py", "60 (3x20)", "2026-12-11"],
         ["16", "scripts/phase16_generalization.py", "80 (4x2x10)", "2026-12-11"],
         ["17", "scripts/phase17_online_drift.py", "40 (2x2x10)", "2026-12-11"],
         ["18", "scripts/phase18_real_nonstat.py", "60 (3x2x10)", "2026-12-12"],
         ["19", "scripts/phase19_modern_baselines.py", "18 (2x3x3)", "2026-12-14"],
         ["19ter", "scripts/phase19ter_aura_direct_h100.py", "40 (2x2x10)", "2026-12-14"],
         ["19bis", "scripts/phase19bis_n10_regime_switch.py", "30 (3x10)", "2026-12-21"],
         ["TOTAL", "~25 CPU heures", "~670", "2026-12-07 a 21"]],
        widths=[0.7, 2.6, 1.3, 1.1])

    _add_para(doc, "7.2 Donnees.", bold=True)
    _add_para(doc,
        "Synthetiques (reproductibles depuis un seed) : regime_switch, "
        "regime_switch_3, regime_switch_late, chirp, sinusoids, "
        "lorenz_drift, mackey_glass, etc. Generees par "
        "src/data.py avec seed fige.")
    _add_para(doc, "Reelles (public, checksums SHA256) :")
    _add_table(doc,
        ["Dataset", "Fichier", "Taille", "Source"],
        [["ETTh1", "data/etth1.csv", "~1 MB", "Zhou 2021 (CC-BY)"],
         ["ETTh2", "data/etth2.csv", "~1 MB", "Zhou 2021 (CC-BY)"],
         ["ETTm1", "data/ettm1.csv", "~4 MB", "Zhou 2021 (CC-BY)"],
         ["Sunspots", "data/sunspots.csv", "~100 KB", "SILSO monthly"],
         ["NYC Taxi", "data/nyc_taxi.csv", "~400 KB", "Numenta NAB"],
         ["NAB ambient temp", "data/nab_ambient_temp.csv", "265 KB", "Numenta NAB"],
         ["NAB machine temp", "data/nab_machine_temp.csv", "1.1 MB", "Numenta NAB"]],
        widths=[1.5, 2.0, 1.0, 2.0])
    _add_para(doc,
        "Script scripts/download_data.py contient les SHA256 attendus. "
        "Chaque run verifie le checksum avant chargement (src/data.py).")

    _add_para(doc, "7.3 Package pip-installable aura-rnn v0.1.0.", bold=True)
    _add_para(doc,
        "  - aura/__init__.py : exports (AURAv2Forecaster, AURAv2, "
        "controllers)")
    _add_para(doc,
        "  - aura/models.py : re-export AURAv2 (nn.Module niveau B)")
    _add_para(doc,
        "  - aura/forecaster.py : AURAv2Forecaster sklearn-like "
        "fit/predict (niveau A)")
    _add_para(doc,
        "  - aura/controllers.py : EntropyController, FixedController, "
        "RandomController, RatioController (niveau C, standalones)")
    _add_para(doc,
        "  - pyproject.toml : metadonnees, dependances torch>=2.0,<3.0")
    _add_para(doc,
        "  - tests/test_api.py : 6 smoke tests")
    _add_para(doc,
        "  - examples/ : quickstart.py, custom_rnn.py, "
        "controller_only.py")
    _add_para(doc,
        "Installation : git clone + pip install -e . Ou "
        "(futur) : pip install aura-rnn.")

    _add_para(doc, "7.4 Figures et visualisations.", bold=True)
    _add_para(doc,
        "  - docs/figures/main_result.{pdf,png} : Figure 1 article "
        "(Phase 10a : boxplot RMSE_100 + lambda_max par controleur, "
        "3 controleurs x 20 seeds)")
    _add_para(doc,
        "  - docs/figures/phase19_comparison.{pdf,png} : Figure 2 "
        "article (AURAv2 AR/direct vs PatchTST/Informer/Autoformer, "
        "deux taches)")
    _add_para(doc,
        "Scripts : scripts/make_main_figure.py et "
        "scripts/make_phase19_figure.py.")

    _add_para(doc, "7.5 Documents.", bold=True)
    _add_para(doc,
        "  - docs/AURA_article.docx : article court (publication "
        "TMLR/workshop), ~15 pages, incluant Appendix A (Jacobien, "
        "Prop 1-3, Jacobien augmente) et Appendix B (convergence "
        "stochastique).")
    _add_para(doc,
        "  - docs/AURA_rapport.docx : ce rapport, francais, complet.")
    _add_para(doc,
        "  - CHANGELOG.md : journal detaille des phases 10 a 19ter.")
    _add_para(doc,
        "  - README.md : product-first, 3-level API quickstart.")
    _add_para(doc,
        "  - CITATION.cff : auteur Mamath Yacine Niang.")

    doc.save(doc_path)
    print(f"Written report  : {doc_path}")


def main():
    data = load_data()
    make_article(OUT_ARTICLE, data)
    make_report(OUT_REPORT, data)


if __name__ == "__main__":
    main()
