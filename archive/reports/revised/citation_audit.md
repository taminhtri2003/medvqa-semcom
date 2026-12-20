# Citation audit: interim_report_revised

Verified on 2026-11-08 against first-party records:
- Crossref REST API: `https://api.crossref.org/works/<DOI>`
- arXiv export API
- Hugging Face model API

Style: IEEE numbered (`IEEEtran.bst`), cited in order of first appearance.

**Build check** (`scripts/build_revised_report.py`): 9 cited keys and 9 bib entries. There are no citations missing from the bibliography and no bibliography entries left uncited. No BibTeX warnings and no undefined citations.

| # | Claim in report (section) | Key | Verified source and record | Status |
|---|---|---|---|---|
| 1 | Goal-oriented semantic communication; principal reference: wireless VQA, ranking question-relevant bounding boxes to maximize answering accuracy (§1, §3) | `liu2025goal` | Crossref, DOI 10.1109/JSAC.2025.3623184: S. Liu, N. Li, Y. Deng, T. Q. S. Quek, *IEEE JSAC* 43(12):4247–4261, Dec. 2025. The description of the method was checked against the arXiv:2411.02452 abstract. | Verified. The published version is cited, not the preprint. The report states that this work has no channel model, which [1] does. |
| 2 | JPEG coding of base layer and crops (§2) | `wallace1992jpeg` | Crossref, DOI 10.1109/30.125072: G. K. Wallace, *IEEE Trans. Consum. Electron.* 38(1):xviii–xxxiv, 1992 | Verified |
| 3 | Problem (1) is a multiple-choice knapsack problem (§2) | `kellerer2004mckp` | Crossref, DOI 10.1007/978-3-540-24777-7_11: H. Kellerer, U. Pferschy, D. Pisinger, "The Multiple-Choice Knapsack Problem", in *Knapsack Problems*, Springer, 2004, pp. 317–347 | Verified. Newly added: the term needed a source. |
| 4 | HiGHS solver (§2) | `huangfu2018highs` | Crossref, DOI 10.1007/s12532-017-0130-5: Q. Huangfu, J. A. J. Hall, *Math. Prog. Comp.* 10(1):119–142. Online Dec. 2017; issue year 2018, which is used. | Verified. It is cited for the solver only; the report's MILP details come from our own implementation. |
| 5 | SciPy `milp` interface (§2) | `virtanen2020scipy` | Crossref, DOI 10.1038/s41592-019-0686-2: P. Virtanen et al. (112 authors), *Nat. Methods* 17(3):261–272, 2020 | Verified |
| 6 | MedGemma 1.5 (§2) | `sellergren2026medgemma15` | arXiv API, 2604.05081: "MedGemma 1.5 Technical Report", A. Sellergren et al. (42 authors), submitted 2026-04-06 | Verified |
| 7 | Exact checkpoint and revision (§2) | `medgemma15card` | Hugging Face API: `google/medgemma-1.5-4b-it`, current sha `91850547d9f0b2fdd21aa7c5f4f3d1a8a52c243b`. This equals the revision logged in `configs/protocol_preregistered.yaml`. Accessed 2026-11-08. | Verified |
| 8 | BiomedCLIP frozen encoder (§3) | `zhang2025biomedclip` | Crossref, DOI 10.1056/AIoa2400640: S. Zhang et al. (24 authors), "A Multimodal Biomedical Foundation Model Trained from Fifteen Million Image–Text Pairs", *NEJM AI* 2(1), 2025. The code uses `microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224`, the checkpoint released with this work (`src/med_semcom/feature_cache.py`). | Verified. The old report cited the 2023 arXiv preprint; it was replaced by the published article, and the two are not double-cited. |
| 9 | SLAKE dataset (§3) | `liu2021slake` | Crossref, DOI 10.1109/ISBI48211.2021.9434010: B. Liu, L.-M. Zhan, L. Xu, L. Ma, Y. Yang, X.-M. Wu, ISBI 2021, pp. 1650–1654 | Verified. The title uses the paper's own capitalization "SLAKE" (Crossref has "Slake"). |

## Removed from the old bibliography

- **`gemma3`** was never cited; removed.
- **Four entries for later exploratory optimizer work were removed:**
  - `elmachtoub2022spo`
  - `smith2006curse`
  - `recasens2018zoom`
  - `mandi2024dfl`

  That work is not part of this report.

## Deliberately not cited

- **Project numbers** (accuracies, CIs, byte counts, label counts, latencies): these are original project findings from the logged artifacts. They are not attributed to external work.
- **Clinical-safety claims:** none are made, so none are cited.
