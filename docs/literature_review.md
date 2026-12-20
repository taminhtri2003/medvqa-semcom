# Literature review: question-aware, rate-constrained image transmission for medical VQA

Every source below was checked against OpenAlex, Crossref or arXiv on 18 December 2026. Bracketed keys
match `reports/final/references.bib`.

## 1. Scope

The study sits where four lines of work meet: goal-oriented (semantic) communication, image coding for
machine consumers, rate allocation by discrete optimization, and medical visual question answering
(VQA) with large vision-language models (VLMs). This review asks: when a
client must send a medical image under a hard byte cap to a frozen VLM that answers a known question,
what methods exist to spend the bytes, how were they evaluated, and what has not been tested?

## 2. Goal-oriented and semantic communication

Gündüz et al. [gunduz2023beyond] and Strinati and Barbarossa [strinati2021beyond] frame
communication by the receiver's goal rather than by bit or pixel fidelity. Most early systems are
end-to-end learned transceivers: deep joint source-channel coding for images [bourtsoulatze2019deepjscc],
DeepSC for text [xie2021deepsc], and an information-bottleneck encoder for edge inference
[shao2022ib]. Xie et al. [xie2022taskoriented] already treat VQA as a semantic task with a multi-user
transmitter. These systems train the encoder, the channel model and the task head together, so they
need control of the receiver. Recent work places large models at one or both ends
[jiang2024lam].

The principal reference of this project, Liu et al. [liu2025goal], keeps a fixed VQA receiver and
chooses which question-relevant bounding boxes to transmit over a wireless channel to maximize
answer accuracy. Our setting keeps their objective (receiver accuracy, question known at the sender)
but changes three things: the receiver is a frozen medical VLM, the channel is an exact byte cap with
standard decodable bitstreams, and the region utilities are learned from the VLM's own likelihoods.

## 3. Coding for machines and for multimodal LLMs

Video and image coding for machines [duan2020vcm; le2021icm] optimizes codecs for downstream
networks instead of human viewers. Scalable designs serve both [choi2022scalable]. With multimodal LLMs
as consumers, three directions appear in 2025-2026:

- Adapting the receiver. Kao et al. [kao2025bridging] feed compressed latents of a learned codec to an
  MLLM through a small adapter, which changes the receiver.
- MLLM-aware codecs. Liu et al. [liu2026cotam] guide rate allocation of a learned codec with priors from
  shallow CLIP layers. These methods are trained for general images and are question-agnostic.
- Prompt-aware pre-processing. Azizian and Bajić [azizian2026pgp] score 224-px tiles against the text
  prompt with TinyCLIP and blur low-relevance areas before a standard codec (JPEG, HEVC, VVC or a
  learned codec). They report average BD-rate savings of about 25-50% at equal accuracy on MME,
  MMBench and SEEDBench with two general VLMs. This is the closest published method to ours. It is
  training-free, it changes pixels rather than the bit allocation inside the codec, and it was tested only
  on natural-image benchmarks.

Zhang et al. [zhang2026benchmark] benchmark 11 codecs and three VLM families on more than one million
compressed images and find that compression can strongly hurt visual understanding, so a study of this kind must also control the
codec choice. Zhang et al. [zhang2025mllmsknow]
show from the receiver side that MLLMs often attend to the right region but miss small details, and
that cropping that region helps. That is the same intuition behind sending enhanced crops.

## 4. Codecs and region-of-interest coding

Baseline JPEG [wallace1992jpeg] cannot vary quantization by region within one stream. JPEG 2000
[skodras2001jpeg2000] supports region-of-interest coding by coefficient scaling (Maxshift and general
scaling) [christopoulos2000roi]. AVIF, the still-image format of AV1 [han2021av1], and WebP are newer
standard formats that compress better than JPEG. Learned codecs with hyperpriors [balle2018hyperprior;
minnen2018joint] and attention models [cheng2020learned] beat these standard codecs in PSNR at low
rate; CompressAI [begaint2020compressai] provides pretrained models with exact entropy coding.

A practical point for small payloads: every independent bitstream carries a header. For a baseline
grayscale JPEG this is about 190 B (quantization and Huffman tables, frame and scan headers), which is
large next to a 500 B budget. Region-based schemes that send several independent streams pay it once
per region. None of the MLLM-coding papers above reports header overhead or tests budgets below a
few kilobytes per image.

## 5. Medical images, compression and VLMs

Lossy compression of medical images has long been accepted in radiology within modality-specific
limits [koff2006overview], and image resolution changes the accuracy of deep models on radiographs
[lakhani2020resolution]. Medical VQA benchmarks include VQA-RAD [lau2018vqarad], SLAKE [liu2021slake]
and the large multiple-choice OmniMedVQA [hu2024omnimedvqa]; Lin et al. [lin2023medvqa] survey the
field. Generalist medical VLMs such as LLaVA-Med [li2023llavamed] and MedGemma [sellergren2025medgemma;
sellergren2026medgemma15] answer such questions zero-shot, and general VLMs such as Qwen3-VL
[bai2025qwen3vl] are strong on them too. MedGemma's training mixture contains SLAKE and VQA-RAD
examples [sellergren2025medgemma], so absolute accuracy on these sets can be inflated by exposure;
paired comparisons between codecs on the same images remain valid.

We found no published study that measures medical VQA accuracy of a frozen medical VLM as a function
of transmitted bytes, or that allocates bytes inside a medical image by question.

## 6. Optimization and learning to optimize

Choosing at most one enhancement level per region under a byte cap is a multiple-choice knapsack
problem [kellerer2004mckp], solved exactly at this size by MILP solvers such as HiGHS
[huangfu2018highs] through SciPy [virtanen2020scipy]. When the knapsack's values are predicted, the
prediction loss and the decision quality can disagree; predict-then-optimize methods train for the
decision instead [elmachtoub2022spo; mandi2024dfl]. Our accuracy-aware target is a simpler step in
that direction: it changes the label from a likelihood drop to the change in a smooth proxy of answer
correctness, without differentiating through the solver.

## 7. Erasure channels and prioritized transmission

When packets can be lost, layered sources are protected unequally: priority encoding transmission
[albanese1996pet] and unequal loss protection [mohr2000ulp] give more redundancy to the parts that
matter most. A base layer plus independently decodable enhancement crops fits this model directly:
a lost crop leaves a valid image, while a lost packet of a single-stream JPEG corrupts the rest of the
stream.

## 8. Gap and how the study fills it

| Work | Receiver | Question-aware | Exact byte cap | Medical | Learned from receiver | Header-aware |
|---|---|---|---|---|---|---|
| Liu et al. 2025 [liu2025goal] | fixed VQA model | yes (boxes) | no (wireless rate) | no | no | no |
| Azizian and Bajić 2026 [azizian2026pgp] | frozen VLM | yes (prefilter) | no (quality sweep) | no | no | no |
| Liu et al. 2026 [liu2026cotam] | frozen MLLM | no | no | no | partly | no |
| Kao et al. 2025 [kao2025bridging] | adapted MLLM | no | no | no | yes | no |
| This study | frozen MedGemma (+ Qwen3-VL check) | yes (regions) | yes | yes | yes (teacher NLL / margin) | yes |

The study therefore tests whether question-conditioned region allocation, learned from a frozen
medical VLM, helps under exact byte caps once the per-stream header cost is removed, and it compares
it with the strongest codec families and with the closest prompt-aware baseline on two external
medical VQA sets.
