# Final study summary (primary method: learned_anatomy_cf)


## omni_medgemma  (600 QA, 600 images; budget violations 0)

Reference: original 62.5, text_only 37.8

| method                |   acc |   r0.05 |   r0.1 |   r0.15 |   r0.2 |   r0.3 |   r0.45 |   acc_low |   psnr |   cap_used |   feasible |
|:----------------------|------:|--------:|-------:|--------:|-------:|-------:|--------:|----------:|-------:|-----------:|-----------:|
| resize_webp           |  58.5 |    48.5 |   56.8 |    58.7 |   60.5 |   63.7 |    62.8 |      54.7 |  30.28 |         96 |        100 |
| pgp_jpeg_c            |  57.8 |    50.8 |   55.2 |    60.2 |   60.7 |   60.3 |    59.7 |      55.4 |  28.94 |         98 |        100 |
| resize_jpeg_c         |  57.7 |    50.5 |   54.8 |    59.5 |   60.8 |   59.8 |    60.7 |      54.9 |  29.11 |         98 |        100 |
| resize_j2k            |  57.4 |    48.2 |   57.2 |    57.2 |   58.7 |   61.3 |    61.8 |      54.2 |  30.7  |         98 |        100 |
| resize_jpeg           |  56.7 |    50   |   50.7 |    55.8 |   61.2 |   61.2 |    61.2 |      52.2 |  28.51 |         98 |         96 |
| resize_avif           |  55.9 |    49   |   53.5 |    57.7 |   57.3 |   58.3 |    59.8 |      53.4 |  31.37 |         95 |        100 |
| learned_anatomy_cf    |  55.5 |    48.2 |   51.7 |    52.8 |   58.8 |   60.8 |    60.5 |      50.9 |  26.83 |         99 |        100 |
| learned_acc_cf        |  55   |    48   |   51   |    54.2 |   58.3 |   58.5 |    59.8 |      51.1 |  27    |         99 |        100 |
| heuristic_question_cf |  54.9 |    48.5 |   50.2 |    53.2 |   57.8 |   58.3 |    61.2 |      50.6 |  27.42 |         99 |        100 |
| learned_anatomy_c     |  54.1 |    48.2 |   51.5 |    52   |   56.7 |   58.7 |    57.8 |      50.6 |  26.57 |         92 |        100 |
| resize_mbt            |  53.8 |    49   |   51.8 |    54.2 |   54   |   56   |    57.7 |      51.7 |  31.1  |         89 |        100 |
| heuristic_question    |  52   |    46.5 |   47.5 |    49.3 |   53   |   57.2 |    58.5 |      47.8 |  26.6  |         93 |         86 |
| learned_anatomy       |  51.4 |    46.5 |   46.5 |    49.7 |   52.8 |   57   |    56.2 |      47.6 |  26.07 |         90 |         86 |
| global_jpeg           |  49.1 |    37.8 |   39.5 |    48   |   53.5 |   56.2 |    59.5 |      41.8 |  28.82 |         95 |         62 |

primary contrasts (points, 95% CI)

- learned_anatomy_cf - resize_jpeg_c: -2.2 [-3.8, -0.7] p=0.0010 holm=reject
- learned_anatomy_cf - learned_anatomy: +4.0 [+2.6, +5.4] p=0.0005 holm=reject
- learned_anatomy_cf - heuristic_question_cf: +0.6 [-0.6, +1.9] p=0.3510 holm=keep

secondary contrasts (points, 95% CI)

- learned_anatomy_cf - resize_jpeg: -1.2 [-2.6, +0.2] p=0.1140
- learned_anatomy_cf - resize_webp: -3.0 [-4.6, -1.5] p=0.0005
- learned_anatomy_cf - resize_avif: -0.5 [-2.2, +1.3] p=0.6220
- learned_anatomy_cf - resize_j2k: -1.9 [-3.6, -0.1] p=0.0330
- learned_anatomy_cf - resize_mbt: +1.7 [-0.3, +3.8] p=0.1040
- learned_anatomy_cf - pgp_jpeg_c: -2.3 [-3.8, -0.8] p=0.0010
- learned_anatomy_c - learned_anatomy: +2.7 [+1.4, +3.9] p=0.0005
- learned_anatomy_cf - learned_anatomy_c: +1.3 [+0.5, +2.2] p=0.0050
- learned_acc_cf - learned_anatomy_cf: -0.5 [-1.7, +0.8] p=0.4460
- resize_jpeg_c - resize_jpeg: +1.0 [+0.1, +2.0] p=0.0360
- pgp_jpeg_c - resize_jpeg_c: +0.1 [-0.3, +0.6] p=0.6390

low_rate contrasts (points, 95% CI)

- learned_anatomy_cf - resize_jpeg_c: -4.1 [-6.1, -2.1] p=0.0005
- learned_anatomy_cf - learned_anatomy: +3.3 [+1.3, +5.2] p=0.0020
- learned_anatomy_cf - heuristic_question_cf: +0.3 [-1.1, +1.8] p=0.7270
- learned_anatomy_cf - resize_jpeg: -1.3 [-3.2, +0.7] p=0.1930
- learned_anatomy_cf - resize_webp: -3.8 [-6.0, -1.7] p=0.0020
- learned_anatomy_cf - resize_avif: -2.5 [-4.6, -0.2] p=0.0380
- learned_anatomy_cf - resize_j2k: -3.3 [-5.4, -1.1] p=0.0080
- learned_anatomy_cf - resize_mbt: -0.8 [-3.3, +1.9] p=0.6060
- learned_anatomy_cf - pgp_jpeg_c: -4.5 [-6.6, -2.4] p=0.0005

BD-rate vs resize_jpeg_c (%): resize_webp -4, pgp_jpeg_c -5, resize_j2k +9, resize_jpeg +41, resize_avif +36, learned_anatomy_cf +64, learned_acc_cf +76, heuristic_question_cf +92, learned_anatomy_c +85, resize_mbt +89, heuristic_question +164, learned_anatomy +161, global_jpeg +157

## slake_dev_medgemma  (386 QA, 97 images; budget violations 0)

Reference: original 45.9, text_only 15.8

| method                |   acc |   r0.05 |   r0.1 |   r0.15 |   r0.2 |   r0.3 |   r0.45 |   acc_low |   psnr |   cap_used |   feasible |
|:----------------------|------:|--------:|-------:|--------:|-------:|-------:|--------:|----------:|-------:|-----------:|-----------:|
| resize_avif           |  45.9 |    43.8 |   45.3 |    46.4 |   46.4 |   46.9 |    46.6 |      45.2 |  33.23 |         94 |        100 |
| resize_webp           |  45.6 |    40.7 |   44.6 |    46.6 |   46.6 |   47.2 |    47.7 |      44   |  31.97 |         96 |        100 |
| learned_anatomy_cf    |  45.1 |    39.9 |   45.3 |    46.1 |   46.9 |   45.9 |    46.6 |      43.8 |  28.32 |         98 |         99 |
| resize_mbt            |  44.9 |    42.5 |   45.6 |    45.1 |   45.3 |   44.8 |    45.9 |      44.4 |  33.22 |         89 |        100 |
| pgp_jpeg_c            |  44.9 |    39.9 |   44.3 |    45.6 |   46.1 |   46.6 |    46.6 |      43.3 |  29.88 |         98 |        100 |
| resize_jpeg_c         |  44.6 |    39.4 |   45.1 |    44.6 |   45.6 |   46.1 |    47.2 |      43   |  30.36 |         98 |        100 |
| learned_acc_cf        |  44.6 |    38.9 |   43.5 |    44.3 |   47.2 |   45.9 |    48.2 |      42.2 |  28.12 |         98 |         99 |
| learned_anatomy_c     |  44.6 |    36   |   42   |    45.9 |   47.2 |   48.2 |    48.4 |      41.3 |  27.64 |         84 |         99 |
| learned_acc_cf_greedy |  44.3 |    38.9 |   42.5 |    44.3 |   47.4 |   45.6 |    47.2 |      41.9 |  28.13 |         98 |         99 |
| learned_acc_c         |  43.8 |    36.3 |   40.9 |    43.5 |   46.6 |   46.9 |    48.4 |      40.2 |  27.7  |         89 |         99 |
| heuristic_question_cf |  43.3 |    36.8 |   40.9 |    45.9 |   44   |   46.4 |    45.9 |      41.2 |  28.67 |         99 |         99 |
| resize_j2k            |  43   |    36   |   44.6 |    44   |   44   |   43.8 |    45.6 |      41.5 |  32.29 |         97 |        100 |
| heuristic_question_c  |  42.8 |    36   |   39.9 |    45.1 |   43.8 |   46.1 |    45.9 |      40.3 |  28.63 |         98 |         99 |
| resize_jpeg           |  42.8 |    32.4 |   41.5 |    44.8 |   45.1 |   45.6 |    47.4 |      39.6 |  30.07 |         98 |         96 |
| learned_anatomy       |  41.1 |    28   |   33.9 |    42   |   44.8 |   49.5 |    48.4 |      34.6 |  27.19 |         83 |         91 |
| heuristic_question    |  39.3 |    27.5 |   33.2 |    41.7 |   42.5 |   46.9 |    44.3 |      34.1 |  27.95 |         95 |         91 |
| global_jpeg           |  31.7 |    15.8 |   19.4 |    28   |   37   |   44.3 |    45.6 |      21.1 |  30.39 |         96 |         53 |

primary contrasts (points, 95% CI)

- learned_anatomy_cf - resize_jpeg_c: +0.5 [-1.0, +1.9] p=0.5770 holm=keep
- learned_anatomy_cf - learned_anatomy: +4.0 [+2.4, +5.8] p=0.0005 holm=reject
- learned_anatomy_cf - heuristic_question_cf: +1.8 [+0.5, +3.2] p=0.0120 holm=reject

secondary contrasts (points, 95% CI)

- learned_anatomy_cf - resize_jpeg: +2.3 [+0.7, +4.0] p=0.0050
- learned_anatomy_cf - resize_webp: -0.4 [-1.9, +0.9] p=0.5280
- learned_anatomy_cf - resize_avif: -0.8 [-2.2, +0.6] p=0.2650
- learned_anatomy_cf - resize_j2k: +2.1 [+0.5, +3.8] p=0.0100
- learned_anatomy_cf - resize_mbt: +0.3 [-1.5, +2.0] p=0.8110
- learned_anatomy_cf - pgp_jpeg_c: +0.3 [-1.1, +1.6] p=0.7560
- learned_anatomy_c - learned_anatomy: +3.5 [+2.1, +5.1] p=0.0005
- learned_anatomy_cf - learned_anatomy_c: +0.5 [-0.4, +1.6] p=0.3080
- learned_acc_cf - learned_anatomy_cf: -0.5 [-1.5, +0.6] p=0.4190
- resize_jpeg_c - resize_jpeg: +1.9 [+0.8, +3.0] p=0.0005
- pgp_jpeg_c - resize_jpeg_c: +0.2 [-0.5, +0.9] p=0.5770

low_rate contrasts (points, 95% CI)

- learned_anatomy_cf - resize_jpeg_c: +0.8 [-1.4, +3.0] p=0.5470
- learned_anatomy_cf - learned_anatomy: +9.2 [+6.3, +12.2] p=0.0005
- learned_anatomy_cf - heuristic_question_cf: +2.6 [+0.6, +4.7] p=0.0140
- learned_anatomy_cf - resize_jpeg: +4.2 [+1.7, +6.8] p=0.0010
- learned_anatomy_cf - resize_webp: -0.2 [-2.4, +1.9] p=0.8910
- learned_anatomy_cf - resize_avif: -1.4 [-3.7, +0.9] p=0.2360
- learned_anatomy_cf - resize_j2k: +2.2 [+0.1, +4.5] p=0.0460
- learned_anatomy_cf - resize_mbt: -0.6 [-3.0, +1.7] p=0.5890
- learned_anatomy_cf - pgp_jpeg_c: +0.5 [-1.5, +2.4] p=0.6800

BD-rate vs resize_jpeg_c (%): resize_avif -40, resize_webp -21, learned_anatomy_cf -18, resize_mbt -28, pgp_jpeg_c -4, learned_acc_cf +4, learned_anatomy_c -6, learned_acc_cf_greedy +12, learned_acc_c +24, heuristic_question_cf +38, resize_j2k +38, heuristic_question_c +60, resize_jpeg +46, learned_anatomy +43, heuristic_question +104, global_jpeg +250

## slake_test_medgemma  (1229 QA, 128 images; budget violations 0)

Reference: original 45.8, text_only 13.4

| method                |   acc |   r0.05 |   r0.1 |   r0.15 |   r0.2 |   r0.3 |   r0.45 |   acc_low |   psnr |   cap_used |   feasible |
|:----------------------|------:|--------:|-------:|--------:|-------:|-------:|--------:|----------:|-------:|-----------:|-----------:|
| resize_webp           |  45.2 |    40.7 |   45.6 |    47   |   45.7 |   46.5 |    45.6 |      44.5 |  31.32 |         95 |        100 |
| resize_avif           |  44.6 |    41.7 |   45.2 |    45.1 |   44.8 |   45.8 |    45.1 |      44   |  32.49 |         94 |        100 |
| resize_jpeg_c         |  44.4 |    41.3 |   44   |    45   |   45.2 |   45.1 |    45.9 |      43.4 |  29.86 |         98 |        100 |
| resize_mbt            |  44.2 |    41.7 |   44.3 |    44.6 |   45.2 |   44.3 |    45.1 |      43.5 |  32.47 |         88 |        100 |
| pgp_jpeg_c            |  44.2 |    41.1 |   43.7 |    44.8 |   44.5 |   45.2 |    45.6 |      43.2 |  29.55 |         98 |        100 |
| learned_anatomy_cf    |  43.6 |    37.8 |   42.1 |    43.9 |   46.1 |   46.1 |    45.9 |      41.3 |  27.93 |         98 |         99 |
| learned_acc_cf        |  43.2 |    36.9 |   41.6 |    43   |   45.3 |   46.5 |    45.7 |      40.5 |  27.77 |         98 |         99 |
| learned_anatomy_c     |  43.2 |    35.2 |   39.6 |    43.8 |   46   |   47   |    47.3 |      39.5 |  27.18 |         81 |         99 |
| resize_j2k            |  42.7 |    36.7 |   42.8 |    43   |   44.4 |   44.3 |    44.8 |      40.8 |  31.66 |         98 |        100 |
| resize_jpeg           |  42.2 |    32.5 |   40.8 |    43.2 |   45.7 |   45.1 |    46.1 |      38.8 |  29.59 |         98 |         96 |
| heuristic_question_cf |  41.6 |    34.7 |   38.7 |    42.1 |   44.3 |   44.4 |    45.1 |      38.5 |  28.17 |         99 |         99 |
| learned_anatomy       |  40.1 |    28.7 |   33.9 |    41   |   43.7 |   46   |    47.3 |      34.6 |  26.83 |         81 |         92 |
| heuristic_question    |  38.8 |    28.2 |   32.5 |    39.6 |   42.6 |   44.8 |    44.9 |      33.4 |  27.54 |         96 |         92 |
| global_jpeg           |  30.3 |    13.4 |   18.1 |    27   |   35.3 |   43.2 |    44.9 |      19.5 |  29.45 |         95 |         58 |

primary contrasts (points, 95% CI)

- learned_anatomy_cf - resize_jpeg_c: -0.8 [-1.7, +0.0] p=0.0710 holm=keep
- learned_anatomy_cf - learned_anatomy: +3.5 [+2.5, +4.7] p=0.0005 holm=reject
- learned_anatomy_cf - heuristic_question_cf: +2.1 [+1.3, +2.9] p=0.0005 holm=reject

secondary contrasts (points, 95% CI)

- learned_anatomy_cf - resize_jpeg: +1.4 [+0.6, +2.3] p=0.0010
- learned_anatomy_cf - resize_webp: -1.6 [-2.4, -0.8] p=0.0005
- learned_anatomy_cf - resize_avif: -1.0 [-1.9, -0.0] p=0.0490
- learned_anatomy_cf - resize_j2k: +0.9 [+0.1, +1.8] p=0.0380
- learned_anatomy_cf - resize_mbt: -0.6 [-1.5, +0.4] p=0.2610
- learned_anatomy_cf - pgp_jpeg_c: -0.5 [-1.4, +0.3] p=0.1910
- learned_anatomy_c - learned_anatomy: +3.1 [+2.2, +3.9] p=0.0005
- learned_anatomy_cf - learned_anatomy_c: +0.5 [-0.3, +1.3] p=0.2260
- learned_acc_cf - learned_anatomy_cf: -0.4 [-1.0, +0.1] p=0.1130
- resize_jpeg_c - resize_jpeg: +2.2 [+1.5, +3.0] p=0.0005
- pgp_jpeg_c - resize_jpeg_c: -0.3 [-0.6, +0.1] p=0.1360

low_rate contrasts (points, 95% CI)

- learned_anatomy_cf - resize_jpeg_c: -2.2 [-3.6, -0.9] p=0.0010
- learned_anatomy_cf - learned_anatomy: +6.7 [+5.3, +8.3] p=0.0005
- learned_anatomy_cf - heuristic_question_cf: +2.7 [+1.6, +3.9] p=0.0005
- learned_anatomy_cf - resize_jpeg: +2.4 [+1.3, +3.7] p=0.0005
- learned_anatomy_cf - resize_webp: -3.2 [-4.5, -1.9] p=0.0005
- learned_anatomy_cf - resize_avif: -2.7 [-4.1, -1.4] p=0.0005
- learned_anatomy_cf - resize_j2k: +0.4 [-0.9, +1.7] p=0.5930
- learned_anatomy_cf - resize_mbt: -2.3 [-3.7, -0.9] p=0.0020
- learned_anatomy_cf - pgp_jpeg_c: -2.0 [-3.3, -0.7] p=0.0040

BD-rate vs resize_jpeg_c (%): resize_webp -31, resize_avif -23, resize_mbt -12, pgp_jpeg_c +13, learned_anatomy_cf +28, learned_acc_cf +47, learned_anatomy_c +14, resize_j2k +80, resize_jpeg +48, heuristic_question_cf +135, learned_anatomy +63, heuristic_question +181, global_jpeg +292

## vqarad_medgemma  (1218 QA, 314 images; budget violations 0)

Reference: original 39.2, text_only 20.3

| method                |   acc |   r0.05 |   r0.1 |   r0.15 |   r0.2 |   r0.3 |   r0.45 |   acc_low |   psnr |   cap_used |   feasible |
|:----------------------|------:|--------:|-------:|--------:|-------:|-------:|--------:|----------:|-------:|-----------:|-----------:|
| resize_avif           |  36.9 |    33.4 |   36.2 |    36.9 |   37.3 |   38.8 |    38.8 |      35.5 |  33.29 |         94 |        100 |
| resize_webp           |  36.8 |    33.8 |   36.4 |    36.7 |   37.2 |   38.4 |    38.3 |      35.6 |  31.92 |         95 |        100 |
| resize_j2k            |  36.7 |    33.3 |   34.9 |    37.1 |   37.4 |   38.3 |    39.3 |      35.1 |  33.13 |         99 |        100 |
| pgp_jpeg_c            |  36.6 |    32.8 |   35.9 |    36.6 |   37.8 |   38.1 |    38.6 |      35.1 |  29.13 |         98 |        100 |
| resize_jpeg_c         |  36.4 |    32.7 |   35.8 |    36.4 |   36.6 |   38   |    38.7 |      34.9 |  29.9  |         97 |        100 |
| resize_jpeg           |  36.2 |    32.1 |   35.4 |    36.5 |   36.9 |   37.8 |    38.6 |      34.6 |  29.78 |         97 |        100 |
| resize_mbt            |  36.1 |    33.2 |   35.1 |    36.3 |   36.5 |   37.6 |    37.8 |      34.8 |  32.57 |         87 |        100 |
| learned_anatomy_cf    |  35.9 |    32.5 |   33.4 |    36   |   37.4 |   37.6 |    38.4 |      34   |  27.64 |         98 |        100 |
| learned_acc_cf        |  35.9 |    32.5 |   34.4 |    35.8 |   37.5 |   36.5 |    38.3 |      34.2 |  27.63 |         99 |        100 |
| learned_anatomy_c     |  35.3 |    31.9 |   32.9 |    35.5 |   36.9 |   37.3 |    37.4 |      33.4 |  27.08 |         86 |        100 |
| heuristic_question_cf |  35.2 |    31.5 |   33.3 |    35.6 |   36.1 |   36.7 |    38   |      33.5 |  28.41 |         99 |        100 |
| heuristic_question    |  34.7 |    31.4 |   32.1 |    34.8 |   36.5 |   36.6 |    36.9 |      32.8 |  27.9  |         96 |         99 |
| learned_anatomy       |  34.7 |    31.7 |   31.9 |    33.9 |   36.4 |   37.5 |    36.6 |      32.5 |  26.8  |         86 |         99 |
| global_jpeg           |  30.3 |    20.3 |   21.8 |    29.7 |   34.2 |   37   |    38.7 |      23.9 |  30.01 |         95 |         68 |

primary contrasts (points, 95% CI)

- learned_anatomy_cf - resize_jpeg_c: -0.5 [-1.2, +0.3] p=0.2160 holm=keep
- learned_anatomy_cf - learned_anatomy: +1.2 [+0.6, +1.8] p=0.0005 holm=reject
- learned_anatomy_cf - heuristic_question_cf: +0.7 [+0.0, +1.3] p=0.0380 holm=keep

secondary contrasts (points, 95% CI)

- learned_anatomy_cf - resize_jpeg: -0.3 [-1.0, +0.4] p=0.4010
- learned_anatomy_cf - resize_webp: -0.9 [-1.7, -0.1] p=0.0330
- learned_anatomy_cf - resize_avif: -1.0 [-2.0, -0.1] p=0.0310
- learned_anatomy_cf - resize_j2k: -0.8 [-1.7, +0.1] p=0.0760
- learned_anatomy_cf - resize_mbt: -0.2 [-1.3, +0.9] p=0.7420
- learned_anatomy_cf - pgp_jpeg_c: -0.7 [-1.5, -0.0] p=0.0420
- learned_anatomy_c - learned_anatomy: +0.7 [+0.2, +1.1] p=0.0040
- learned_anatomy_cf - learned_anatomy_c: +0.6 [+0.2, +1.0] p=0.0110
- learned_acc_cf - learned_anatomy_cf: -0.0 [-0.6, +0.5] p=0.9480
- resize_jpeg_c - resize_jpeg: +0.2 [-0.1, +0.4] p=0.3090
- pgp_jpeg_c - resize_jpeg_c: +0.3 [-0.1, +0.6] p=0.1410

low_rate contrasts (points, 95% CI)

- learned_anatomy_cf - resize_jpeg_c: -1.0 [-2.1, +0.1] p=0.0690
- learned_anatomy_cf - learned_anatomy: +1.5 [+0.5, +2.3] p=0.0020
- learned_anatomy_cf - heuristic_question_cf: +0.5 [-0.4, +1.3] p=0.2810
- learned_anatomy_cf - resize_jpeg: -0.7 [-1.7, +0.3] p=0.1780
- learned_anatomy_cf - resize_webp: -1.7 [-2.9, -0.5] p=0.0030
- learned_anatomy_cf - resize_avif: -1.6 [-2.8, -0.4] p=0.0080
- learned_anatomy_cf - resize_j2k: -1.1 [-2.4, +0.0] p=0.0560
- learned_anatomy_cf - resize_mbt: -0.9 [-2.3, +0.5] p=0.2110
- learned_anatomy_cf - pgp_jpeg_c: -1.1 [-2.3, -0.1] p=0.0280

BD-rate vs resize_jpeg_c (%): resize_avif -22, resize_webp -22, resize_j2k -5, pgp_jpeg_c -9, resize_jpeg +6, resize_mbt -1, learned_anatomy_cf +29, learned_acc_cf +19, learned_anatomy_c +36, heuristic_question_cf +61, heuristic_question +83, learned_anatomy +62, global_jpeg +101

## vqarad_qwen3vl8b  (1218 QA, 314 images; budget violations 0)

Reference: original 51.4, text_only 34.6

| method                |   acc |   r0.05 |   r0.1 |   r0.15 |   r0.2 |   r0.3 |   r0.45 |   acc_low |   psnr |   cap_used |   feasible |
|:----------------------|------:|--------:|-------:|--------:|-------:|-------:|--------:|----------:|-------:|-----------:|-----------:|
| pgp_jpeg_c            |  50.9 |    49.7 |   49.8 |    51.6 |   51.6 |   51.2 |    51.6 |      50.4 |  29.13 |         98 |        100 |
| resize_jpeg_c         |  50.9 |    50   |   49   |    51.4 |   51.9 |   51.5 |    51.6 |      50.1 |  29.9  |         97 |        100 |
| resize_jpeg           |  50.8 |    49.3 |   49.4 |    51.7 |   51.6 |   51.6 |    51.4 |      50.1 |  29.78 |         97 |        100 |
| heuristic_question_cf |  50.7 |    48.7 |   49.3 |    50.3 |   52   |   51.1 |    52.5 |      49.5 |  28.41 |         99 |        100 |
| resize_mbt            |  50.4 |    48.6 |   50   |    50.5 |   50.7 |   51.6 |    51.3 |      49.7 |  32.57 |         87 |        100 |
| learned_acc_cf        |  50.2 |    49.1 |   48.9 |    51.4 |   50.8 |   50.2 |    50.7 |      49.8 |  27.63 |         99 |        100 |
| learned_anatomy_cf    |  50   |    49.4 |   49.2 |    50.2 |   50.1 |   50.1 |    51.1 |      49.6 |  27.64 |         98 |        100 |
| learned_anatomy       |  49.9 |    49.2 |   48.6 |    49.4 |   50.5 |   50.5 |    51.2 |      49.1 |  26.8  |         86 |         99 |

primary contrasts (points, 95% CI)

- learned_anatomy_cf - resize_jpeg_c: -0.9 [-1.7, -0.1] p=0.0250 holm=keep
- learned_anatomy_cf - learned_anatomy: +0.1 [-0.5, +0.7] p=0.7040 holm=keep
- learned_anatomy_cf - heuristic_question_cf: -0.6 [-1.4, +0.2] p=0.1370 holm=keep

secondary contrasts (points, 95% CI)

- learned_anatomy_cf - resize_jpeg: -0.8 [-1.6, -0.0] p=0.0400
- learned_anatomy_cf - resize_mbt: -0.4 [-1.4, +0.5] p=0.4080
- learned_anatomy_cf - pgp_jpeg_c: -0.9 [-1.7, -0.1] p=0.0310
- learned_acc_cf - learned_anatomy_cf: +0.2 [-0.4, +0.8] p=0.5670
- resize_jpeg_c - resize_jpeg: +0.1 [-0.4, +0.5] p=0.7570
- pgp_jpeg_c - resize_jpeg_c: +0.0 [-0.6, +0.6] p=1.0000

low_rate contrasts (points, 95% CI)

- learned_anatomy_cf - resize_jpeg_c: -0.5 [-1.7, +0.7] p=0.3700
- learned_anatomy_cf - learned_anatomy: +0.5 [-0.4, +1.4] p=0.2690
- learned_anatomy_cf - heuristic_question_cf: +0.2 [-0.9, +1.2] p=0.8050
- learned_anatomy_cf - resize_jpeg: -0.5 [-1.7, +0.8] p=0.4100
- learned_anatomy_cf - resize_mbt: -0.1 [-1.4, +1.1] p=0.9200
- learned_anatomy_cf - pgp_jpeg_c: -0.7 [-1.9, +0.4] p=0.2300

BD-rate vs resize_jpeg_c (%): pgp_jpeg_c +1, resize_jpeg +0, heuristic_question_cf +26, resize_mbt +35, learned_acc_cf +11, learned_anatomy_cf +157, learned_anatomy +107