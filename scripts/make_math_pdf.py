"""Genere docs/math_analysis.pdf a partir de l'analyse mathematique.

Equations rendues en PNG via matplotlib (mathtext LaTeX-like), puis integrees dans un PDF
construit avec reportlab. Pas de pandoc/pdflatex necessaires.
"""
from __future__ import annotations

import pathlib
import tempfile
import io

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm, cm
from reportlab.lib.enums import TA_JUSTIFY
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Image, PageBreak, Table, TableStyle
)
from reportlab.lib import colors


# ---------------------------------------------------------------------------
# Rendu d'equations LaTeX via matplotlib mathtext
# ---------------------------------------------------------------------------

def tex_image(latex: str, fontsize: int = 14, dpi: int = 220) -> Image:
    """Rend une equation LaTeX (mathtext, 1 ligne) en PNG."""
    fig = plt.figure(figsize=(6, 1.2))
    fig.patch.set_alpha(0)
    ax = fig.add_subplot(111)
    ax.axis("off")
    ax.text(0.5, 0.5, f"${latex}$", ha="center", va="center",
            fontsize=fontsize, color="black")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight",
                pad_inches=0.05, transparent=True)
    plt.close(fig)
    buf.seek(0)
    tmp = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
    tmp.write(buf.read()); tmp.close()
    img = Image(tmp.name)
    max_w_mm = 150
    img_w_pt, img_h_pt = img.imageWidth, img.imageHeight
    scale = (max_w_mm * mm) / img_w_pt if img_w_pt > (max_w_mm * mm) else 1.0
    img.drawWidth = img_w_pt * scale
    img.drawHeight = img_h_pt * scale
    return img


def tex_system(lines: list[str], fontsize: int = 13):
    """Rend chaque ligne d'un systeme d'equations comme une image separee."""
    out = []
    for lat in lines:
        out.append(tex_image(lat, fontsize=fontsize))
    return out


# ---------------------------------------------------------------------------
# Styles
# ---------------------------------------------------------------------------

def make_styles():
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(
        name="BodyJ", parent=styles["BodyText"],
        alignment=TA_JUSTIFY, fontSize=10, leading=14, spaceAfter=6,
    ))
    styles.add(ParagraphStyle(
        name="H1", parent=styles["Heading1"],
        fontSize=16, leading=22, spaceBefore=10, spaceAfter=8, textColor=colors.HexColor("#1a1a1a"),
    ))
    styles.add(ParagraphStyle(
        name="H2", parent=styles["Heading2"],
        fontSize=12, leading=18, spaceBefore=8, spaceAfter=4, textColor=colors.HexColor("#333333"),
    ))
    styles.add(ParagraphStyle(
        name="Caption", parent=styles["BodyText"],
        fontSize=9, textColor=colors.grey, alignment=TA_JUSTIFY, leading=11,
    ))
    return styles


# ---------------------------------------------------------------------------
# Contenu
# ---------------------------------------------------------------------------

def build_story(styles):
    S = []

    # Titre
    title = ParagraphStyle("T", parent=styles["Title"], fontSize=18, leading=22, spaceAfter=10)
    S.append(Paragraph("Analyse mathématique &mdash; AURAv2 avec contrôleur <i>entropy</i>", title))
    S.append(Paragraph("Projet AURA. Décembre 2026.", styles["Caption"]))
    S.append(Spacer(1, 10))
    S.append(Paragraph(
        "Ce document établit (a) l'équation Jacobienne de la dynamique AURAv2, (b) une "
        "approximation champ-moyen de l'exposant de Lyapunov &lambda;<sub>max</sub>, et (c) la "
        "raison mathématique pour laquelle le signal de contrôle <i>volatilité-sortie</i> "
        "(entropy) domine empiriquement les autres. Les résultats sont informels mais "
        "rigoureusement dérivables ; ils constituent la section &ldquo;theoretical analysis&rdquo; "
        "du papier cible.",
        styles["BodyJ"],
    ))

    # ---------------- 1. Dynamique ----------------
    S.append(Paragraph("1. Dynamique AURAv2", styles["H1"]))
    S.append(Paragraph("<b>Notations.</b>", styles["BodyJ"]))
    notations = (
        "<i>h<sub>t</sub></i> &isin; <b>R</b><sup>n</sup> : état caché &middot; "
        "<i>m<sub>t</sub></i> : trace mémoire lente &middot; "
        "<i>x<sub>t</sub></i> &isin; <b>R</b> : entrée &middot; "
        "<i>&#375;<sub>t</sub></i> : prédiction &middot; "
        "<i>W</i> : poids récurrents, &rho;(<i>W</i>) rayon spectral initial &middot; "
        "<i>U, V</i> : projections entrée et mémoire &middot; "
        "<i>g<sub>t</sub></i> &isin; [<i>g</i><sub>min</sub>, <i>g</i><sub>max</sub>] : gain scalaire, "
        "<b>détaché de l'autograd</b> &middot; "
        "&alpha;, &beta; : taux d'oubli &middot; &eta; : taux du contrôleur."
    )
    S.append(Paragraph(notations, styles["BodyJ"]))

    S.append(Paragraph("<b>Équations de la boucle.</b>", styles["BodyJ"]))
    for eq in tex_system([
        r"s_t = \phi(\hat{y}_{t-1},\, \hat{y}_{t-2},\, x_t,\, x_{t-1}) \quad \mathrm{(signal,\;detached)}",
        r"g_t = \mathrm{clip}\left(g_{t-1} + \eta\,(s_t - s_{\mathrm{ref}}),\; [g_{\min},\,g_{\max}]\right)",
        r"\mathrm{pre}_t = g_t\, W\, h_{t-1} + U\, x_t + V\, m_{t-1}",
        r"h_t = \tanh(\mathrm{pre}_t)",
        r"m_t = (1-\beta)\, m_{t-1} + \beta\, h_t",
        r"\hat{y}_t = \mathrm{Readout}([h_t,\, m_t])",
    ], fontsize=13):
        S.append(eq)

    S.append(Paragraph(
        "Choix du signal &phi; définissant le contrôleur :",
        styles["BodyJ"],
    ))
    ctrl_table = [
        ["Contrôleur", "Signal s_t"],
        ["fixed", "0 (constant)"],
        ["novelty", "|x_t − x_{t−1}|"],
        ["error", "|ŷ_{t−1} − x_{t−1}|"],
        ["hybrid", "½ (novelty + error)"],
        ["entropy", "|ŷ_{t−1} − ŷ_{t−2}|  ← signal étudié"],
        ["uncertainty", "log σ_{t−1} (tête probabiliste)"],
    ]
    t = Table(ctrl_table, colWidths=[40 * mm, 110 * mm])
    t.setStyle(TableStyle([
        ("FONT", (0, 0), (-1, 0), "Helvetica-Bold", 10),
        ("FONT", (0, 1), (-1, -1), "Helvetica", 10),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eeeeee")),
        ("BACKGROUND", (0, 5), (-1, 5), colors.HexColor("#fff4cc")),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))
    S.append(t)

    # ---------------- 2. Jacobien ----------------
    S.append(Paragraph("2. Jacobien de la boucle", styles["H1"]))
    S.append(Paragraph(
        "Puisque <i>g<sub>t</sub></i> est détaché (pas de gradient à travers le contrôleur), le seul "
        "chemin différentiable de <i>h<sub>t&minus;1</sub></i> à <i>h<sub>t</sub></i> passe par "
        "<i>g<sub>t</sub></i> &middot; <i>W h<sub>t&minus;1</sub></i>. L'activation tanh étant "
        "appliquée élément par élément :",
        styles["BodyJ"],
    ))
    S.append(tex_image(
        r"\frac{\partial h_t}{\partial \mathrm{pre}_t} = \mathrm{diag}(1 - \tanh^2(\mathrm{pre}_t)) = \mathrm{diag}(1 - h_t \odot h_t) =: D_t",
        fontsize=13,
    ))
    S.append(Paragraph(
        "Les entrées de <i>D<sub>t</sub></i> sont dans [0, 1]. Elles tendent vers 0 quand le "
        "neurone sature (|<i>h<sub>t,i</sub></i>| &rarr; 1) et vers 1 quand il est actif près de zéro. "
        "D'où la <b>Proposition 1</b> :",
        styles["BodyJ"],
    ))
    S.append(tex_image(
        r"J_t \;:=\; \frac{\partial h_t}{\partial h_{t-1}} \;=\; D_t \cdot g_t \cdot W",
        fontsize=15,
    ))
    S.append(Paragraph(
        "<b>Observation clé.</b> Le Jacobien est le produit d'une matrice de saturation "
        "<i>D<sub>t</sub></i> (dépendante de l'état courant), d'un scalaire modulable "
        "<i>g<sub>t</sub></i>, et d'une matrice fixe <i>W</i>. Le contrôleur agit uniquement sur "
        "<i>g<sub>t</sub></i> ; la saturation est une <i>conséquence</i> de la dynamique, non un "
        "levier direct.",
        styles["BodyJ"],
    ))

    # ---------------- 3. Lyapunov ----------------
    S.append(Paragraph("3. Exposant de Lyapunov &mdash; approximation champ-moyen", styles["H1"]))
    S.append(Paragraph(
        "L'exposant de Lyapunov maximal est défini par",
        styles["BodyJ"],
    ))
    S.append(tex_image(
        r"\lambda_{\max} = \lim_{T \to \infty} \frac{1}{T} \log \left\| \prod_{t=1}^T J_t \cdot v_0 \right\|",
        fontsize=13,
    ))
    S.append(Paragraph(
        "Sous hypothèse champ-moyen (directions dominantes des <i>J<sub>t</sub></i> peu corrélées "
        "en temps), avec la propriété &lVert;<i>D g W</i>&rVert;<sub>op</sub> &le; "
        "max<sub>i</sub>(1&minus;<i>h<sub>i</sub></i><sup>2</sup>) &middot; <i>g</i> &middot; "
        "&sigma;<sub>max</sub>(<i>W</i>), on obtient la <b>Proposition 2</b> :",
        styles["BodyJ"],
    ))
    S.append(tex_image(
        r"\lambda_{\max} \approx \log \rho(W) \;+\; \mathbb{E}_t[\log g_t] \;+\; "
        r"\mathbb{E}_t\left[\log \max_i (1 - h_{t,i}^2)\right]",
        fontsize=14,
    ))
    S.append(Paragraph(
        "Trois contributions isolables :",
        styles["BodyJ"],
    ))
    decomp = [
        ["Terme", "Sens", "Levier"],
        ["log ρ(W)", "rayon spectral structurel", "initialisation (ρ ∈ {0.9, 1.1, 1.3, 1.5})"],
        ["E[log g_t]", "gain moyen dynamique", "contrôleur"],
        ["E[log max_i (1 − h²_{t,i})]", "activité (anti-saturation)", "émerge de la dynamique"],
    ]
    t2 = Table(decomp, colWidths=[55 * mm, 50 * mm, 55 * mm])
    t2.setStyle(TableStyle([
        ("FONT", (0, 0), (-1, 0), "Helvetica-Bold", 10),
        ("FONT", (0, 1), (-1, -1), "Helvetica", 10),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eeeeee")),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ]))
    S.append(t2)
    S.append(Paragraph(
        "<b>Condition pour &lambda;<sub>max</sub> &gt; 0.</b> E[log g_t] + E[log max(1−h²)] &gt; "
        "−log ρ(W). À ρ = 0.9 : barrière = +0.105 ; à ρ = 1.1 : barrière = −0.095 ; à ρ = 1.5 : "
        "barrière = −0.405. L'équation prédit quantitativement le pattern Phase 7 : "
        "&lambda; &gt; 0 n'apparaît qu'à ρ &ge; 1.1.",
        styles["BodyJ"],
    ))

    # ---------------- 4. Entropy ----------------
    S.append(PageBreak())
    S.append(Paragraph("4. Signal entropy &mdash; feedback positif vers &lambda;<sub>max</sub> &gt; 0", styles["H1"]))

    S.append(Paragraph("4.1 Volatilité-sortie ↔ activité interne", styles["H2"]))
    S.append(Paragraph(
        "Si la lecture Readout est Lipschitz de constante <i>L<sub>R</sub></i>, avec "
        "<i>v<sub>t</sub></i> := |&#375;<sub>t</sub> &minus; &#375;<sub>t&minus;1</sub>| :",
        styles["BodyJ"],
    ))
    S.append(tex_image(
        r"v_t \;\leq\; L_R \cdot \|[h_t,\, m_t] - [h_{t-1},\, m_{t-1}]\| "
        r"\;\approx\; L_R \cdot \|h_t - h_{t-1}\| \quad (\beta \ll 1)",
        fontsize=13,
    ))
    S.append(Paragraph(
        "<b>Volatilité-sortie élevée ⇔ pas d'état interne grand.</b>",
        styles["BodyJ"],
    ))

    S.append(Paragraph("4.2 Pas d'état interne et saturation", styles["H2"]))
    S.append(Paragraph(
        "Par Taylor autour de <i>pre<sub>t&minus;1</sub></i> :",
        styles["BodyJ"],
    ))
    S.append(tex_image(
        r"\|h_t - h_{t-1}\| \;\approx\; \|D_{t-1}\,(\mathrm{pre}_t - \mathrm{pre}_{t-1})\|",
        fontsize=13,
    ))
    S.append(Paragraph(
        "Si neurones saturés alors <i>D<sub>t−1</sub></i> &rarr; 0 et le pas s'annule : "
        "<b>saturation ⇒ faible volatilité</b>. Réciproquement, <i>D<sub>t−1</sub></i> grand ⇔ "
        "neurones actifs ⇔ volatilité amplifiée. En combinant 4.1 et 4.2 :",
        styles["BodyJ"],
    ))
    S.append(tex_image(
        r"v_t\ \mathrm{large}\ \Longleftrightarrow\ \mathbb{E}[\log(1 - h_{t,i}^2)]\ \mathrm{near}\ 0"
        r"\ \Longleftrightarrow\ \lambda_{\max}\ \mathrm{sizeable}",
        fontsize=13,
    ))

    S.append(Paragraph("4.3 Boucle de rétroaction positive (Proposition 3)", styles["H2"]))
    S.append(Paragraph(
        "Le contrôleur entropy applique <i>g<sub>t</sub></i> = clip(<i>g<sub>t&minus;1</sub></i> "
        "+ &eta; (<i>v<sub>t&minus;1</sub></i> &minus; <i>v</i><sub>ref</sub>), ...). Quand "
        "<i>v<sub>t&minus;1</sub></i> &gt; <i>v</i><sub>ref</sub>, <i>g<sub>t</sub></i> augmente. "
        "Par Prop 2, E[log <i>g<sub>t</sub></i>] augmente, donc &lambda;<sub>max</sub> croît. "
        "L'amplification maintient les neurones hors saturation, ce qui maintient "
        "<i>v<sub>t</sub></i> élevé. <b>C'est une boucle de rétroaction positive stabilisée par le "
        "clip supérieur <i>g</i><sub>max</sub>.</b>",
        styles["BodyJ"],
    ))
    S.append(Paragraph(
        "Inversement, en période calme (<i>v<sub>t&minus;1</sub></i> &lt; <i>v</i><sub>ref</sub>), "
        "<i>g<sub>t</sub></i> diminue, le système revient vers un régime contractif de stockage et "
        "filtrage. Cette <b>alternance</b> expansive ↔ contractive, pilotée par la <i>sortie</i> du "
        "réseau, est la raison empiriquement observée pour laquelle entropy maintient "
        "&lambda;<sub>max</sub> &gt; 0 en moyenne sur Mackey-Glass (Phase 8b) là où les autres "
        "signaux échouent.",
        styles["BodyJ"],
    ))

    # ---------------- 5. Table comparative ----------------
    S.append(Paragraph("5. Comparaison des signaux", styles["H1"]))
    comp = [
        ["Signal", "Corrélé à D_t interne ?", "Maintient λ_max > 0 ?"],
        ["fixed", "non (constant)", "non (BPTT contracte W)"],
        ["novelty  |Δx|", "non (exogène)", "non"],
        ["error  |ŷ − x|", "partiellement (bruit sortie)", "non"],
        ["hybrid", "mixte", "non"],
        ["entropy  |Δŷ|", "oui (§4.1)", "oui empiriquement"],
        ["uncertainty  log σ", "indirectement", "non (NLL pousse log σ dans le mauvais sens)"],
    ]
    t3 = Table(comp, colWidths=[42 * mm, 55 * mm, 65 * mm])
    t3.setStyle(TableStyle([
        ("FONT", (0, 0), (-1, 0), "Helvetica-Bold", 10),
        ("FONT", (0, 1), (-1, -1), "Helvetica", 10),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eeeeee")),
        ("BACKGROUND", (0, 5), (-1, 5), colors.HexColor("#fff4cc")),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ]))
    S.append(t3)

    # ---------------- 6. Limites ----------------
    S.append(Paragraph("6. Limites de l'analyse", styles["H1"]))
    for lim in [
        "Champ-moyen suppose des directions de J_t faiblement corrélées en temps. C'est une "
        "approximation ; les écarts expliquent pourquoi &lambda;<sub>max</sub> mesuré par Benettin "
        "diffère de la borne par la norme.",
        "<i>L<sub>R</sub></i> dépend de la zone d'opération du Readout, elle-même entraînée.",
        "La boucle §4.3 utilise un délai d'un pas (<i>v<sub>t&minus;1</sub></i> &rarr; "
        "<i>g<sub>t</sub></i>). Stabilité assurée empiriquement par clip <i>g</i> &isin; [<i>g</i><sub>min</sub>, "
        "<i>g</i><sub>max</sub>] et &eta; = 0.02.",
        "Résultats <b>locaux</b> (autour d'une trajectoire), pas globaux. Analyses globales "
        "demanderaient un outil de systèmes dynamiques plus poussé.",
    ]:
        S.append(Paragraph("&bull; " + lim, styles["BodyJ"]))

    # ---------------- 7. Resume ----------------
    S.append(Paragraph("7. Résumé pour le papier", styles["H1"]))
    for prop in [
        "<b>Proposition 1 (Jacobien).</b> Pour AURAv2 avec gain détaché, "
        "<i>J<sub>t</sub></i> = <i>D<sub>t</sub></i> &middot; <i>g<sub>t</sub></i> &middot; <i>W</i>, "
        "où <i>D<sub>t</sub></i> = diag(<b>1</b> &minus; <i>h<sub>t</sub></i><sup>&odot;2</sup>).",
        "<b>Proposition 2 (Lyapunov champ-moyen).</b> &lambda;<sub>max</sub> &asymp; "
        "log &rho;(<i>W</i>) + E[log <i>g<sub>t</sub></i>] + E[log max<sub>i</sub>(1 &minus; <i>h</i><sup>2</sup><sub>t,i</sub>)].",
        "<b>Proposition 3 (feedback entropy).</b> La volatilité-sortie <i>v<sub>t</sub></i> = "
        "|&Delta;&#375;<sub>t</sub>| est positivement corrélée à la non-saturation des neurones "
        "via Lipschitz-continuité du Readout. Par conséquent, le contrôleur entropy implémente un "
        "feedback positif maintenant les activations dans le régime actif, préservant "
        "&lambda;<sub>max</sub> non négligeable à travers BPTT.",
    ]:
        S.append(Paragraph(prop, styles["BodyJ"]))

    S.append(Spacer(1, 10))
    S.append(Paragraph(
        "Ces trois propositions constituent la justification mathématique minimale du choix de "
        "signal, à insérer en section 3 du papier cible.",
        styles["Caption"],
    ))

    return S


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    out = pathlib.Path("docs/math_analysis.pdf")
    out.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(out), pagesize=A4,
        leftMargin=22 * mm, rightMargin=22 * mm,
        topMargin=22 * mm, bottomMargin=22 * mm,
        title="AURA v0.2 - Analyse mathematique",
    )
    styles = make_styles()
    story = build_story(styles)
    doc.build(story)
    print(f"PDF ecrit : {out.resolve()}")


if __name__ == "__main__":
    main()
