"""Patch three consistency issues in docs/AURA_article_v2.docx flagged by Gemini.

Issue 1. Section 4.5 prose (Phase 16) uses stale p-values and d-range that
         disagree with Table 7 (= 7th table in the article, Phase 16 table).
Issue 2. Table 12 header says "MW bot-5 p" but surrounding Section 4.11 text
         says "best-5". Rename header to "MW best-5 p" for consistency.
Issue 3. Table 11 (Phase 19ter) omits Transformer std on nab_machine_temp,
         contrary to Table 10 (Phase 19) which shows them.

Patches in place. Keeps file name AURA_article_v2.docx.
"""
from __future__ import annotations
import pathlib
from docx import Document

PATH = pathlib.Path("docs/AURA_article_v2.docx")


def main() -> None:
    doc = Document(str(PATH))

    # -----------------------------------------------------------------
    # Issue 1 — update Section 4.5 Phase 16 prose to match Table 7
    # Table 7 numbers:
    #   regime_switch       p=0.068 d=+0.67 q=0.090
    #   regime_switch_3     p=0.050 d=+0.74 q=0.090
    #   chirp               p=0.101 d=+0.57 q=0.101
    #   lorenz_drift        p=0.024 d=+0.88 q=0.090
    # So:
    #   lowest p significant: lorenz_drift p=0.024 (NOT 0.032)
    #   second lowest:        regime_switch_3 p=0.050 (NOT 0.059)
    #   d range: 0.57 to 0.88 (NOT 0.57 to 0.76)
    #   BH q range: 0.090 to 0.101 (NOT ~ 0.11)
    # -----------------------------------------------------------------
    for p in doc.paragraphs:
        if "Entropy outperforms fixed in direction on all four tasks" in p.text:
            full_runs_text = p.text
            new_text = (
                "Entropy outperforms fixed in direction on all four tasks (positive "
                "Delta). On raw p-values, one reaches α = 0.05 (lorenz_drift "
                "p = 0.024) and a second is on the threshold (regime_switch₃ "
                "p = 0.050). However, after Benjamini-Hochberg correction for the "
                "4-task family, no individual task survives FDR 0.05 (all q between "
                "0.090 and 0.101). The direction-only signal remains informative: "
                "four of four tasks trend in the predicted direction with "
                "medium-to-large effect sizes (d = 0.57 to 0.88), a pattern that "
                "under the null of no effect occurs with probability (1/2)⁴ = "
                "0.0625. We therefore read Phase 16 as evidence that the benefit "
                "generalizes in direction but does not pass a strict "
                "FDR-controlled significance test on this 4-task family at n = 10 "
                "per cell. Phase 10a + 12 (the original two tasks pre-registered "
                "at n = 20) remain the main confirmatory evidence."
            )
            # Clear runs and rewrite
            for r in p.runs:
                r.text = ""
            p.runs[0].text = new_text if p.runs else None
            if not p.runs:
                p.add_run(new_text)
            break

    # -----------------------------------------------------------------
    # Issue 2 — Table 12 header "MW bot-5 p" -> "MW best-5 p"
    # Table 12 is the Phase 28-30 distribution table (10 rows x 8 cols).
    # -----------------------------------------------------------------
    for t in doc.tables:
        hdr = [c.text for c in t.rows[0].cells]
        if hdr and hdr[0] == "Dataset" and "MW bot-5 p" in hdr:
            idx = hdr.index("MW bot-5 p")
            cell = t.rows[0].cells[idx]
            # Preserve formatting: write the new string into the first run.
            for p in cell.paragraphs:
                for r in p.runs:
                    r.text = ""
            cell.paragraphs[0].runs[0].text = "MW best-5 p" if cell.paragraphs[0].runs else None
            if not cell.paragraphs[0].runs:
                cell.paragraphs[0].add_run("MW best-5 p")
            break

    # -----------------------------------------------------------------
    # Issue 3 — Table 11 (Phase 19ter) add ± std to Transformer cells.
    # Current cells on nab_machine_temp row:
    #   "0.427 (d=+8.54, p<1e-8)"   -> "0.427 ± 0.000 (d=+8.54, p<1e-8)"
    #   "0.467 (d=+8.24, p<1e-8)"   -> "0.467 ± 0.002 (d=+8.24, p<1e-8)"
    #   "0.489 (d=+8.07, p<1e-8)"   -> "0.489 ± 0.001 (d=+8.07, p<1e-8)"
    # -----------------------------------------------------------------
    replacements = {
        "0.427 (d=+8.54":  "0.427 ± 0.000 (d=+8.54",
        "0.467 (d=+8.24":  "0.467 ± 0.002 (d=+8.24",
        "0.489 (d=+8.07":  "0.489 ± 0.001 (d=+8.07",
    }
    patched = 0
    for t in doc.tables:
        for row in t.rows:
            for cell in row.cells:
                txt = cell.text
                for old, new in replacements.items():
                    if old in txt:
                        new_txt = txt.replace(old, new)
                        for p in cell.paragraphs:
                            for r in p.runs:
                                r.text = ""
                        cell.paragraphs[0].runs[0].text = new_txt if cell.paragraphs[0].runs else None
                        if not cell.paragraphs[0].runs:
                            cell.paragraphs[0].add_run(new_txt)
                        patched += 1
                        break
    print(f"Issue 3: patched {patched} Transformer cells.")

    doc.save(str(PATH))
    print(f"Saved {PATH}")


if __name__ == "__main__":
    main()
