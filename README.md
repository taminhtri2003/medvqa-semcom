# BRACE: question-conditioned region allocation for byte-capped medical VQA

A client has a medical image, a question, and a link that allows only a fixed number of bytes. A frozen
vision-language model (MedGemma 1.5 4B) at the other end must answer the question. Which bytes should the client send?

BRACE (Base-Refined Allocation of Crops under an Exact cap) sends a coarse version of the whole image plus a few
sharper crops. It picks the crops that a small network expects to help with this question, by solving an integer
program that never exceeds the cap. This repository holds the code, the results and the paper.

![BRACE on a chest radiograph: score the regions, select crops under the byte cap, reconstruct at the receiver](reports/final/figures/fig_system.png)

[Paper (PDF)](reports/final/final_report.pdf) ·
[Slides](reports/final/slides/slides.pdf) ·
[Experiment settings](configs/final_study.yaml) ·
[Pre-registered protocol](configs/protocol_final.yaml) ·
[AI use declaration](reports/final/ai_use_declaration.md)

> Final project for ELEC5130 Optimization for Communication Systems, December 2026. Research code only, not for
> diagnosis or clinical use.

## Reproduce the results

One command rebuilds every statistic, table and figure, then the PDF. It takes a few minutes on a CPU and needs no
dataset or model download, because the answers to every question are stored in `release/`.

```bash
git clone https://github.com/taminhtri2003/medvqa-semcom.git
cd medvqa-semcom
bash reproduce.sh
```

You need Python 3.11 or [uv](https://docs.astral.sh/uv/). The PDF step also needs `latexmk` and `IEEEtran` (both in
TeX Live) and is skipped if either is missing. The script creates its own environment in `.venv-a`.

To check the result, run `git status`. Only `final_report.pdf` should be listed, because a PDF stores its build date.
The statistics are written to `artifacts/metrics/final/summary_tables.md`.

Running the models again takes a GPU and the datasets. [docs/full_pipeline.md](docs/full_pipeline.md) lists every step.

## Results

Accuracy in percent with MedGemma, averaged over six byte caps (5% to 45% of each image's size as a quality-50 JPEG).

| Method | VQA-RAD (primary) | OmniMedVQA | SLAKE test |
|---|---:|---:|---:|
| Full image, no compression | 39.2 | 62.5 | 45.8 |
| Resize + AVIF | 36.9 | 55.9 | 44.6 |
| Resize + WebP | 36.8 | 58.5 | 45.2 |
| Resize + compact JPEG | 36.4 | 57.7 | 44.4 |
| **BRACE** | **35.9** | **55.5** | **43.6** |
| QCAIN baseline (reproduced) | 34.7 | 51.4 | 40.1 |
| Question only, no image | 20.3 | 37.8 | 13.4 |

Three comparisons on VQA-RAD were fixed before the test runs. Intervals come from a bootstrap over images, and Holm's
method corrects for the three tests.

| | BRACE against | Difference (points) | 95% CI | Supported |
|---|---|---:|---|---|
| P1 | Resize + compact JPEG | -0.5 | [-1.2, +0.3] | no |
| P2 | QCAIN baseline | +1.2 | [+0.6, +1.8] | yes (p = 0.0005) |
| P3 | BRACE-Heur, which replaces the network with a hand-written rule | +0.7 | [+0.0, +1.3] | no, after correction |

BRACE improves on the baseline it extends, by 1.2 points on VQA-RAD and 4.0 on OmniMedVQA. The
container and the base refinement both help, and the accuracy-aware target does not. BRACE still does not beat resizing
the whole image and compressing it well. On VQA-RAD, AVIF and WebP score about one point higher, and on OmniMedVQA the
compact JPEG is 2.2 points ahead. For this receiver, a sharper whole image is worth more than a few sharp regions.

All 29,232 allocations were solved to proven optimality and checked against an exact dynamic program (median 10.6 ms),
and none of the 353,784 payloads exceeds its cap.

![Accuracy against the byte cap](reports/final/figures/fig_rate.png)

## How it works

1. The sender encodes a base layer, the image scaled down 8x or 4x.
2. It splits the image into a 4x4 grid and prepares three quality levels per cell. The byte cost of each is exact.
3. QCAIN, a small network trained offline on MedGemma's likelihoods, predicts how much each crop helps with the
   question. The sender never queries MedGemma.
4. A multiple-choice knapsack problem with 48 binary variables selects the crops. HiGHS solves it exactly.
5. Any bytes left over re-encode the base layer at a higher quality.

The QCAIN baseline (steps 1 to 4) is reproduced from the earlier phase of this project. BRACE adds these components:

| Component | What it does | Effect measured by |
|---|---|---|
| Compact container | The receiver rebuilds the JPEG headers, which saves about 145 B per crop and leaves the pixels identical | BRACE without refinement vs QCAIN baseline |
| Base refinement | Spends the leftover bytes on the base layer | BRACE vs BRACE without refinement |
| Accuracy-aware target | Trains QCAIN on answer correctness instead of likelihood (variant BRACE-Acc) | BRACE-Acc vs BRACE |

The other additions are the external test sets (VQA-RAD and OmniMedVQA), five more compression baselines, a second
receiver (Qwen3-VL-8B), a packet-loss analysis and the solver check.

<details>
<summary>Method names used in the configs and result files</summary>

| Paper | Key |
|---|---|
| BRACE | `learned_anatomy_cf` |
| BRACE-Acc | `learned_acc_cf` |
| BRACE without refinement | `learned_anatomy_c` |
| QCAIN baseline | `learned_anatomy` |
| BRACE-Heur | `heuristic_question_cf` |
| Question-aware heuristic | `heuristic_question` |
| Resize + compact JPEG | `resize_jpeg_c` |
| Resize + JPEG | `resize_jpeg` |

The protocol, written before the method had its name, calls the three components U1, U2 and U3.

</details>

## Demo

```bash
PYTHONPATH=src .venv/bin/python scripts/demo.py --qid 100113 --ratio 0.10
```

The demo encodes one VQA-RAD question with four methods. For each it prints the payload size against the cap and the
PSNR, with the solver status and the chosen crops where they apply. The images the receiver would see are saved in
`artifacts/demo/`. Add `--vlm --gpu 0` to ask MedGemma as well. The demo needs the full environment and the data steps
from [docs/full_pipeline.md](docs/full_pipeline.md).

## Repository layout

```text
reproduce.sh        rebuilds the numbers, tables, figures and PDF on a CPU
configs/            experiment settings and the frozen protocol
src/med_semcom/     codecs, containers, knapsack solver, QCAIN, receivers
scripts/            pipeline steps, analysis, tables, figures, demo
tests/              unit tests
release/            answers to every question and trained models, with checksums
reports/final/      paper source, figures, tables, slides
docs/               full pipeline, literature review, dataset audit, protocol deviations
archive/            code and documents of the first phase, kept for reference
assets/fonts/       Liberation Sans for the figures (SIL Open Font License)
```

Run the tests in the full environment with `.venv/bin/python -m pytest -q tests`. They cover the exact byte accounting,
the rebuilt JPEG headers, the solver against a dynamic program, and the separation of training and test images.

## Data and models

Datasets and model weights are not included. The stored answers contain question text and reference answers from the
public datasets below, so each dataset's terms apply to them.

| Resource | Terms |
|---|---|
| [SLAKE](https://www.med-vqa.com/slake/) | CC BY 4.0 |
| [VQA-RAD](https://huggingface.co/datasets/flaviagiammarino/vqa-rad) | CC0 1.0 |
| [OmniMedVQA](https://huggingface.co/datasets/foreverbeliever/OmniMedVQA), open-access part | see the dataset page |
| [MedGemma 1.5 4B-it](https://huggingface.co/google/medgemma-1.5-4b-it) | Health AI Developer Foundations terms |
| [Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) | Apache 2.0 |
