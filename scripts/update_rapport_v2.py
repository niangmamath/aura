"""Integrate Phases 28-30 into docs/AURA_rapport.docx.

Produces docs/AURA_rapport_v2.docx. Changes:
  1. Resume executif: add bullets for Phases 28-30.
  2. New Section 4octies: Phases 28-30 - Distribution h100 sur 3 benchmarks chaotiques.
     Inserted between Section 4septies (Phase 19ter) and Section 5 (donnees reelles).
  3. New Section 4novies (placeholder): Phase 31 mecanisme Lyapunov.
  4. 6.4 Limites de portee: amend to mention the new positive real-data result.
  5. 6.5 Travaux futurs: add Phase 31 as next priority.
"""
from __future__ import annotations
import copy, pathlib
from docx import Document
from docx.oxml.ns import qn

SRC = pathlib.Path("docs/AURA_rapport.docx")
DST = pathlib.Path("docs/AURA_rapport_v2.docx")


def find_para_idx(doc, needle: str) -> int:
    for i, p in enumerate(doc.paragraphs):
        if needle in p.text:
            return i
    raise KeyError(needle)


def insert_paragraph_before(ref_para, text: str, style: str | None = None):
    new_p = ref_para.insert_paragraph_before(text=text)
    if style is not None:
        new_p.style = ref_para.part.document.styles[style]
    return new_p


def insert_after(ref_para, text: str, style: str | None = None):
    new_para = copy.deepcopy(ref_para._p)
    for child in list(new_para):
        if child.tag == qn("w:r") or child.tag == qn("w:bookmarkStart") or child.tag == qn("w:bookmarkEnd"):
            new_para.remove(child)
    ref_para._p.addnext(new_para)
    from docx.text.paragraph import Paragraph
    p = Paragraph(new_para, ref_para._parent)
    if style is not None:
        p.style = ref_para.part.document.styles[style]
    p.add_run(text)
    return p


def main() -> None:
    doc = Document(str(SRC))

    # ---------------------------------------------------------------
    # 1. Resume executif — add bullets
    # ---------------------------------------------------------------
    chrono_idx = find_para_idx(doc, "1. Chronologie du projet")
    chrono_para = doc.paragraphs[chrono_idx]
    # Find a body-style paragraph (an existing bullet in the executive summary) to
    # steal the correct body style from — Heading 1 is wrong for bullets.
    body_sample_idx = find_para_idx(doc, "Phase 10a : W gele")
    body_style_name = doc.paragraphs[body_sample_idx].style.name
    bullets = [
        "  - Phase 28 (ecg_multipatho, 10 seeds par modele). AURAv2-fixed (rho=1.30) vs "
        "GRU vs 3 Transformers. Spearman(test_mse, h100) AURA=-0.32 et GRU=-0.37 : "
        "le decouplage test_mse/h100 n'est PAS specifique a AURA. Reorientation : la "
        "vraie signature AURA est la FORME de la distribution h100, pas la correlation.",
        "  - Phase 29 (Lorenz-63, 15 AURA + 20 GRU + 10 PatchTST). AURA bot-5 h100 = 0.592 "
        "vs GRU bot-5 = 1.042 (MW one-sided p = 0.0045). KS 2-sample p = 0.032. "
        "27% des seeds AURA battent PatchTST (0.767) ; 0% des seeds GRU le font.",
        "  - Phase 30 (Mackey-Glass tau=17, memes seeds). Domination quasi-complete : "
        "100% des seeds AURA battent PatchTST (0.763) ; 30% des seeds GRU le font. "
        "KS D = 0.95, p < 1e-4. Distributions presque disjointes.",
        "  - Bilan 28-30. Sur 3 datasets chaotiques independants, AURA produit une "
        "distribution h100 systematiquement decalee a gauche vs GRU, avec std AURA > "
        "std GRU sur les trois. Un protocole train-10-select-by-h100 bat PatchTST "
        "avec P = 0.95-1.00 pour AURA et P = 0.00-0.97 pour GRU. Signature "
        "architecturale (rho > 1), independante du controleur entropy."
    ]
    for b in reversed(bullets):
        insert_paragraph_before(chrono_para, b, style=body_style_name)

    # ---------------------------------------------------------------
    # 2. New Section 4octies — insert before "5. Resultats sur donnees reelles"
    # ---------------------------------------------------------------
    sect5_idx = find_para_idx(doc, "5. Resultats sur donnees reelles")
    sect5_para = doc.paragraphs[sect5_idx]

    new_sections = [
        ("4octies. Phases 28-30 - Distribution h100 sur 3 benchmarks chaotiques (controleur fixed)",
         "Heading 1"),
        ("Contexte et motivation. Les Phases 25-27 ont teste et refute deux pistes : "
         "(a) un classifieur de bassin a batch 20 (Phase 25-26, AUROC ~0.5 au n=20 "
         "contrairement au Cohen d = 9 obtenu au n=5), (b) un decouplage test_mse/h100 "
         "pretendument specifique a AURA (Phase 27, Spearman = -0.32). La Phase 28 "
         "montre que le decouplage se retrouve chez GRU (Spearman = -0.37, encore "
         "plus negatif), invalidant la specificite. Le reexamen de la distribution "
         "h100 (plutot que de sa correlation avec test_mse) revele le vrai pattern : "
         "AURA genere une queue gauche accessible qu'un GRU stable ne peut pas "
         "atteindre.", None),
        ("Design des Phases 29-30. 3 datasets chaotiques : mackey_glass (equation a "
         "retard tau = 17, chaos), lorenz (coord. x de Lorenz-63), ecg_multipatho "
         "(dataset biomedical multi-pathologie, deja utilise Phases 25-28). Pour "
         "chaque dataset : AURAv2 (controller = fixed, rho_init = 1.30, H = 64, 20 "
         "epochs, 10-20 seeds), GRU matched (20 epochs, 10-20 seeds), PatchTST ancre "
         "(10 seeds, max_steps = 200). Metriques par seed : test_mse (MSE a l'horizon "
         "1 sur 32 fenetres roulantes) et h100 (RMSE autonome a l'horizon 100, "
         "moyenne sur 32 debuts).", None),
        ("Resultats distributionnels. Sur chaque dataset, AURA a une distribution h100 "
         "decalee a gauche et plus etalee que GRU.", None),
        ("  Mackey-Glass : AURA (n=15) mean=0.443 std=0.133 ; GRU (n=20) mean=0.845 "
         "std=0.106 ; PatchTST (n=10) mean=0.763 std=0.003. MW full one-sided p<1e-4 ; "
         "KS D=0.95 p<1e-4 ; MW bot-5 p=0.0045. 100% des AURA battent PatchTST ; "
         "30% des GRU.", None),
        ("  Lorenz-63 : AURA (n=15) mean=1.022 std=0.375 ; GRU (n=20) mean=1.247 "
         "std=0.167 ; PatchTST (n=10) mean=0.767 std=0.003. MW bot-5 p=0.0045 ; KS "
         "D=0.47 p=0.032 ; Levene W=13.3. 27% des AURA battent PatchTST ; 0% des GRU.",
         None),
        ("  ecg_multipatho : AURA (n=20) mean=1.387 std=0.581 ; GRU (n=10) mean=1.522 "
         "std=0.425 ; PatchTST (n=10) mean=0.978 std=0.003. MW bot-5 p=0.004 ; Levene "
         "p=0.047 ; KS p=0.37 (ns). 35% des AURA battent PatchTST ; 0% des GRU.",
         None),
        ("Protocole deployable : train-K-select-by-h100. Estimation bootstrap sur les "
         "distributions mesurees :", None),
        ("  K=10 seeds : P(min < PatchTST_mean) pour AURA = {Mackey-Glass 1.00, "
         "Lorenz 0.95, ecg 0.99}. Pour GRU = {0.97, 0.00, 0.00}.", None),
        ("  K=3 seeds  : AURA {1.00, 0.61, 0.72}. GRU {0.66, 0.00, 0.00}.", None),
        ("  K=1 seed   : AURA {1.00, 0.27, 0.34}. GRU {0.30, 0.00, 0.00}.", None),
        ("Interpretation. AURA ne gagne PAS en moyenne (median AURA ~ median GRU sur "
         "ecg et Lorenz). AURA gagne dans la queue gauche de la distribution : son "
         "regime chaotique (rho > 1) ouvre un espace de solutions plus large (std "
         "1.21x a 2.24x celle de GRU selon le dataset), dont les meilleurs elements "
         "sont inaccessibles a un recurrent stable. Le protocole K=10 convertit cette "
         "variance inter-seed en gain pratique sans necessiter d'oracle.", None),
        ("Pourquoi ce resultat ne depend pas du controleur entropy. Toutes les phases "
         "28-30 utilisent controller = fixed (le baseline de la Phase 10a, controle "
         "non-informatif). L'avantage distributionnel vient donc du rho > 1 lui-meme, "
         "pas du mecanisme de retroaction d'entropy. Le controleur entropy (Phases "
         "10a-19) et la selection de seed (Phases 28-30) sont deux manieres distinctes "
         "d'exploiter la meme primitive architecturale.", None),
        ("Lien avec le negatif reel des Phases 13-18. Les Phases 13 (ETT, sunspots) "
         "et 18 (NAB) ont montre que le controleur entropy ne generalise pas au reel "
         "quasi-periodique ni aux anomalies sparses. La Phase 28 ajoute un resultat "
         "reel POSITIF sur ecg_multipatho (serie biomedicale avec transitions multi-"
         "pathologie), mais sous un protocole DIFFERENT (seed selection, pas "
         "adaptation online). La these unifiee devient : rho > 1 ouvre un espace "
         "hypothetique inaccessible aux recurrents stables ; selon la nature de la "
         "non-stationnarite, l'exploitation efficace se fait par controleur online "
         "(non-stat structuree recurrente d'entrainement, Phases 10-19) ou par "
         "selection offline (signaux chaotiques, Phases 28-30).", None),
        # Section 4novies placeholder for Phase 31
        ("4novies. Phase 31 - Mecanisme Lyapunov (en cours)", "Heading 1"),
        ("La Phase 31 teste si lambda_max du modele entraine est le levier mecanistique "
         "de la queue gauche observee aux Phases 28-30. Design : 10 seeds AURAv2 + 10 "
         "seeds GRU sur chacun des 3 datasets, meme estimateur Benettin (perturbation "
         "finie, 400 pas autonomes, renormalisation toutes les 10 etapes, eps = 1e-6) "
         "pour les deux architectures. Trois predictions : (P1) Spearman(lambda_max, "
         "h100) non-nul dans AURA, (P2) distribution AURA lambda_max centree pres de "
         "0 et traversant parfois le positif, (P3) distribution GRU lambda_max "
         "strictement negative sur les 3 datasets, interdisant architecturalement la "
         "queue gauche d'AURA. Verdict CONFIRMED si (P2), (P3) et separation MW "
         "(AURA > GRU, p<0.05) sur les 3 datasets. Resultats attendus a cette "
         "revision ; pending.", None),
    ]

    for text, style in new_sections:
        insert_paragraph_before(sect5_para, text, style=style)

    # ---------------------------------------------------------------
    # 4. Section 6.4 Limites de portee — amend
    # ---------------------------------------------------------------
    scope_idx = find_para_idx(doc, "AURAv2 n'est PAS une architecture de prevision")
    scope_para = doc.paragraphs[scope_idx]
    update_note = (
        "Mise a jour Phases 28-30. L'enonce ci-dessous reste exact pour le controleur "
        "entropy sous protocole auto-regressif. Un resultat additionnel (Phases 28-30) "
        "etablit que la primitive architecturale rho > 1 - independamment du controleur "
        "entropy - produit une distribution h100 decalee a gauche sur 3 benchmarks "
        "chaotiques (Mackey-Glass, Lorenz-63, ecg_multipatho). Un protocole train-K-"
        "select-by-h100 (K=10) bat PatchTST avec P = 0.95-1.00 pour AURA, 0.00-0.97 "
        "pour GRU. Ce resultat ouvre un deuxieme mode d'exploitation (selection offline) "
        "complementaire au controleur online documente dans ce rapport, et ajoute un "
        "resultat reel positif sur ecg_multipatho qui releve partiellement la portee "
        "limitee aux non-stat synthetiques structurees."
    )
    insert_paragraph_before(scope_para, update_note, style=scope_para.style.name)

    # ---------------------------------------------------------------
    # 5. Section 6.5 Travaux futurs — add Phase 31
    # ---------------------------------------------------------------
    futurs_idx = find_para_idx(doc, "Travaux futurs priorises")
    # Find the first numbered item after it (Preuve reviewer-proof) and add a new
    # item before it.
    preuve_idx = find_para_idx(doc, "Preuve reviewer-proof de la convergence")
    preuve_para = doc.paragraphs[preuve_idx]
    phase31_item = (
        "  0. Phase 31 (en cours). Finalisation de l'estimateur Benettin architecture-"
        "agnostique sur 10 AURA + 10 GRU x 3 datasets chaotiques. Objectif : montrer "
        "que lambda_max (AURA) > lambda_max (GRU) de maniere stochastiquement "
        "significative sur les 3 benchmarks et que les meilleurs seeds AURA en h100 "
        "se placent a lambda_max systematiquement plus eleve. Ce resultat ferait "
        "passer la contribution Phases 28-30 de descriptive a mecanistique."
    )
    insert_paragraph_before(preuve_para, phase31_item, style=preuve_para.style.name)

    doc.save(str(DST))
    print(f"Saved {DST}")


if __name__ == "__main__":
    main()
