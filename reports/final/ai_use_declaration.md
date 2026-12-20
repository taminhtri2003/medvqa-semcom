# AI Use Declaration (final report)

**Student:** Ta Minh Tri (V202603143), ELEC5130 Optimization for Communication Systems

I used an AI coding assistant (Claude Code with the Claude Opus 5.5 model, Anthropic) in this final project. I
worked from my interim report, my research question and the course brief, and directed the work through a series of
requests and decisions.

I also used ChatGPT and NotebookLM in the interim phase, to find papers and to help with coding, and GitHub Copilot to
help prepare the code repository.

**What the assistant did, under my direction and on my server account**
- Searched the literature and checked every reference against Crossref, OpenAlex or arXiv records.
- Reviewed the interim study and proposed the controlled extension (compact container, fill-up, accuracy-aware
  target), the external test sets and the additional baselines.
- Wrote the code that is new in the final study (`src/med_semcom/compact_codec.py`, `codecs_ext.py`, `pgp.py`,
  `vlm_final.py`, `evaluation_final.py`, and the `scripts/*final*`, `run_erasure.py`, `demo.py`, `validate_final.py`,
  `prepare_external.py`, `build_external_features.py` and `archive/scripts/run_queue.py` scripts) and the unit tests.
- Ran the experiments and the validation checks and recorded every output in `artifacts/`.
- Drafted the final report, the figures, the slides and the documentation from those logged outputs.

**What I did**
- Defined the research question and accepted the MedGemma terms of use.
- Made the scope decisions: adding external datasets and baselines; keeping the pre-registered analysis after the
  VQA-RAD result, without a post-hoc redesign; keeping MedGemma 1.5 as the receiver; adding a second GPU.
- Reviewed the code, results and text. I take responsibility for the submitted content.

**Integrity notes**
- No number, figure or reference was produced without a logged experiment or a verified source.
- The protocol was written and committed before the test sets were evaluated. The single deviation, a bug fix that
  changed no result, is documented in `docs/deviations.md`.
- MedGemma and Qwen3-VL (also AI models) are the frozen objects of study, not authors.
