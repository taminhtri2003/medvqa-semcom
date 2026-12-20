# Revision log: interim_report_revised (2026-11-08)

Build: `.conda/bin/python scripts/build_revised_report.py`, run from the repository root.

Output: 3 pages. Pages 1–2 are the body (verified); references start on page 3. Tectonic and BibTeX report no undefined citations or references, no overfull boxes and no BibTeX warnings.

Previews are in `previews/` at 200 dpi.

## Files

| File | Content |
|---|---|
| `interim_report_revised.tex` / `.pdf` | Revised report |
| `numbers_revised.tex` | Every number in the body, generated from logs |
| `references_verified.bib` | 9 verified entries |
| `citation_audit.md`, `scientific_consistency_audit.md` | Audits |
| `table1_results.tex` | Editable booktabs/siunitx Table 1, generated from logs |
| `figures/fig2_rate_accuracy.{pdf,png}` | Vector results plot, from the logged per-question CSV |
| `figures/figure1_composite.{pdf,png}`, `figures/figure1_composite_source.pptx` | Previous Figure 1 and its editable PowerPoint source |
| `backup_original/` | Original `.tex`, `.pdf`, `numbers.tex`, `.bib` |

**Figure 1 file.** Copy the user's `Figure1.pdf` to `figures/Figure1.pdf` and rebuild. The report then uses it automatically, with its own caption (`\IfFileExists`). Without it, the report falls back to `figure1_composite.pdf`.

**Page fit with the user's figure.** The fit was tested with a placeholder of the same aspect ratio (1456:812). The body is still exactly 2 pages.

## Substantive writing changes

- **§1** now frames the problem as rate allocation under a hard rate constraint with a task-based distortion, which addresses the rubric's communication-systems relevance. It states the research question and null hypothesis explicitly, and separates this error-free byte-cap setting from the wireless setting of [1].
- **§2:**
  - Defines F to include the 20-B overhead, and gives the base-layer rule, the crop levels and B with its floor.
  - Explains the no-crop case, the knapsack class [3] and solver optimality for the surrogate only.
  - Lists the assumptions, including the model revision.
- **§3:**
  - New "Principal reference" paragraph: what [1] does and how this work differs.
  - Clear offline/deployment distinction, with Δ defined as a teacher-forced, token-averaged NLL difference.
  - Surrogate caveat; full baseline list with the strongest conventional codec named.
  - New explicit "Evaluation plan": metric, split, clustered bootstrap and pre-registered criterion.
- **§4:**
  - Completed items, each with a verified number.
  - The negative result against resize+JPEG is stated plainly.
  - Cap usage is reported.
  - A footnote reconciles +1.6 with the rounded accuracies.
  - Intervals that include zero are described as not distinguishable from zero.
  - New "Difficulties identified" sentence.
- **§5:** limitations, then a plan marked "[Planned, not yet tested]", ordered by feasibility toward the final report. Ideas already tried in later exploratory runs were not listed as untested plans.
- **AI Use Declaration:** removed from the report at the user's request (2026-11-08). The rubric lists it as required; the separate `reports/ai_use_declaration.md` remains.
- **Author line:** Ta Minh Tri, ID V202603143.
- **Style:** em dashes removed, acronyms defined at first use (VQA, VLM, CRC, NLL, ROI, QCAIN), no promotional wording.

## Layout changes

- 10 pt Times (newtx), 16 mm side margins, 1.03 leading, 11 pt headings, 9 pt captions, references after `\clearpage`.
- Figure 1 is pinned under §1 (`[H]`); it had floated above the title. Figure 2 and Table 1 share one top float on page 2.
- The real-image gallery figure was dropped from the report. Its 4–5 pt labels failed the readability check, and it is still on slide 5 of the deck.
- Table 1 now uses booktabs and siunitx with no vertical rules:
  - The proposed row is bold, and the best conventional codec is marked with †.
  - A "Cap used (%)" column is new.
  - The oracle and the full-image/text-only references are separated by rules.

## Exceptions to the brief

- **Figure 1 was not redesigned,** per the user's instruction. The brief's 5-panel redesign and its ≥7.5 pt font target are therefore not applied to Figure 1.
- **Deliverable PNG/SVG of the user's figure:** not possible from here. The user's file exists only as a chat attachment.

## Classification

- **Verified:** every number in the body (see `scientific_consistency_audit.md`).
- **Source-reported but not independently re-run:** none. All values were recomputed from or cross-checked against the logs; no VLM was re-run.
- **Unresolved:** placement of the user's `Figure1.pdf`, and its "sees B bytes only" wording.
- **Completed:** codec, solver, labels, QCAIN training, dev check, pre-registered test.
- **Planned:** accuracy-aware targets, use of unspent cap, second VLM/prompt, lossy link, GEMeX.

## Update 2026-11-08 (later)
- **Figure 1** is now the user's `Figure1.pdf`, copied from `reports/Figure1.pdf` to `figures/Figure1.pdf`. The figure itself was not modified. The caption is the one written for its panels (a)–(c). The figure's "sees B bytes only" wording is still as the user made it.
- **Course name** changed to "Optimization for Communication Systems".
- **Style pass** with the anti-AI-style skill:
  - 0 banned words found.
  - Pattern #1 fixed in 3 places: the "does not need X; it needs Y" contrast, the "optimal for ..., not for ..." clause and "better ..., not superiority ...".
  - Pattern #11 fixed: the opening paragraph's rhythm now varies, with a short added sentence.
  - Pattern #12 fixed: bold removed from the "QCAIN" and "Offline supervision" labels.
  - Nothing to fix under #8: there is no vague attribution.
  - The second scan found zero hits. No number, citation or equation changed.
- **AI Use Declaration** removed from the report at the user's request.
- Rebuilt: 2 body pages, references on page 3, no citation or BibTeX warnings.

## Update 2026-11-08: user-supplied style rewrite applied
- **Applied the user's pasted rewrite** of §1–5 and the Figure 1 caption. The pre-rewrite source is in `backup_original/interim_report_revised_before_style_rewrite.tex`.
- **Removed:**
  - "unit tests pass"
  - "no clinical-use claim follows"
  - "pre-registered" (now "primary success criterion" / "held-out test evaluation with hyperparameters fixed on the dev split")
  - "rule-selected" and "fixed rule"
  - informal verbs
  - the duplicated surrogate and weak-signal statements
  - the [Planned] tag
- **Kept:** [Completed] tags in §4.
- **Every sentence after a run-in label now has a finite verb.**
- **Accuracy corrections to the pasted text,** checked against the logs:
  - **Spearman wording:** "three-seed ensemble" became "averaged over three seeds"; 0.247 is the mean of the single-seed models.
  - **Base-layer share:** "base layer and headers consume most of the budget" became "base layer alone takes about half of the byte budget (44–49%)". At r = 0.15 / 0.20 the mean (base + 20 B)/B is 0.436 / 0.494.
  - **"Evaluated once" dropped:** the later exploratory run re-scored this method on the same test split.
  - **Unspent cap:** "unspent when remaining crops have non-positive utility" became "when no remaining crop that fits has positive predicted utility". With leftover budget, the optimal MILP leaves out only crops that do not fit or have û ≤ 0.
  - **Utilities:** "ground-truth utilities" became "target utilities"; Δ is an NLL surrogate, not ground truth.
  - **Payload size:** "B-byte payload" became "received image payload (at most B bytes)".
  - **Em dashes** in §2 replaced with parentheses.
- **Layout:**
  - Top and bottom margins 13/14 mm and leading 1.02, so the longer text fits.
  - The body is still 2 pages, with references on page 3.
  - No citation or BibTeX warnings.
