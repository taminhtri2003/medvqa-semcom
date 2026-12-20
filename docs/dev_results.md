# Results on the SLAKE dev images

The dev run was used only to choose the primary method, by the rule fixed in the protocol: the candidate with the higher
pooled accuracy. `learned_anatomy_cf` (BRACE) reached 45.1% and `learned_acc_cf` (BRACE-Acc) 44.6%, so BRACE was chosen.

The run covers 386 questions on 97 images, answered by MedGemma 1.5 4B. Accuracy is 45.9% with the full image and 15.8%
with the question alone. No payload exceeded its cap. The table gives accuracy in percent at each cap. The README
explains the method keys.

| method                |   r=0.05 |   r=0.1 |   r=0.15 |   r=0.2 |   r=0.3 |   r=0.45 |   pooled |   cap used % |
|:----------------------|---------:|--------:|---------:|--------:|--------:|---------:|---------:|-------------:|
| resize_avif           |     43.8 |    45.3 |     46.4 |    46.4 |    46.9 |     46.6 |     45.9 |         94.5 |
| resize_webp           |     40.7 |    44.6 |     46.6 |    46.6 |    47.2 |     47.7 |     45.6 |         95.9 |
| learned_anatomy_cf    |     39.9 |    45.3 |     46.1 |    46.9 |    45.9 |     46.6 |     45.1 |         97.5 |
| resize_mbt            |     42.5 |    45.6 |     45.1 |    45.3 |    44.8 |     45.9 |     44.9 |         89.1 |
| pgp_jpeg_c            |     39.9 |    44.3 |     45.6 |    46.1 |    46.6 |     46.6 |     44.9 |         98.2 |
| resize_jpeg_c         |     39.4 |    45.1 |     44.6 |    45.6 |    46.1 |     47.2 |     44.6 |         97.8 |
| learned_acc_cf        |     38.9 |    43.5 |     44.3 |    47.2 |    45.9 |     48.2 |     44.6 |         97.6 |
| learned_anatomy_c     |     36   |    42   |     45.9 |    47.2 |    48.2 |     48.4 |     44.6 |         83.2 |
| learned_acc_cf_greedy |     38.9 |    42.5 |     44.3 |    47.4 |    45.6 |     47.2 |     44.3 |         97.5 |
| learned_acc_c         |     36.3 |    40.9 |     43.5 |    46.6 |    46.9 |     48.4 |     43.8 |         88.1 |
| heuristic_question_cf |     36.8 |    40.9 |     45.9 |    44   |    46.4 |     45.9 |     43.3 |         98.1 |
| resize_j2k            |     36   |    44.6 |     44   |    44   |    43.8 |     45.6 |     43   |         97.1 |
| heuristic_question_c  |     36   |    39.9 |     45.1 |    43.8 |    46.1 |     45.9 |     42.8 |         97.1 |
| resize_jpeg           |     32.4 |    41.5 |     44.8 |    45.1 |    45.6 |     47.4 |     42.8 |         93.5 |
| learned_anatomy       |     28   |    33.9 |     42   |    44.8 |    49.5 |     48.4 |     41.1 |         75.1 |
| heuristic_question    |     27.5 |    33.2 |     41.7 |    42.5 |    46.9 |     44.3 |     39.3 |         86.1 |
| global_jpeg           |     15.8 |    19.4 |     28   |    37   |    44.3 |     45.6 |     31.7 |         50.7 |
