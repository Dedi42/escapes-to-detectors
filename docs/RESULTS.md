# Results as scored

All numbers are on LotBench-811K (public WM-811K wafer maps), periods 3-12, HOLD decisions only. No production data
are included in this repository. Section, table and equation numbers refer to the letter.
Machine-readable versions of every table are in `results/*.csv`.

## Per-seed results (11 test seeds)

Builds / escapes / strong escapes / F5+F6 escapes / overkill; GB-W and GB-WC: strong escapes (overkill).

| Seed | STATIC | PERIODIC | TRIGGERED (proposed) | GB-W / GB-WC | Failed endpoints |
|---|---|---|---|---|---|
| 73 | 1 / 728 / 271 / 212 / 3.06% | 10 / 497 / 147 / 100 / 3.03% | 9 / 495 / 147 / 99 / 3.04% | 230 (3.3%) / 229 (3.4%) | - |
| 74 | 1 / 809 / 267 / 218 / 2.00% | 10 / 494 / 116 / 105 / 2.86% | 8 / 500 / 118 / 105 / 2.73% | 203 (3.0%) / 201 (3.2%) | - |
| 77 | 1 / 790 / 267 / 246 / 2.83% | 10 / 522 / 139 / 127 / 3.55% | 9 / 522 / 141 / 129 / 3.65% | 228 (3.1%) / 233 (2.9%) | - |
| 78 | 1 / 738 / 218 / 208 / 2.72% | 10 / 486 / 103 / 108 / 3.43% | 8 / 480 / 104 / 106 / 3.43% | 213 (2.5%) / 210 (2.3%) | - |
| 79 | 1 / 850 / 263 / 214 / 2.37% | 10 / 523 / 103 / 103 / 3.16% | 9 / 525 / 105 / 103 / 3.08% | 191 (2.6%) / 187 (2.6%) | - |
| 80 | 1 / 765 / 242 / 181 / 2.13% | 10 / 478 / 108 / 70 / 2.94% | 5 / 480 / 106 / 69 / 2.67% | 212 (3.0%) / 210 (2.8%) | - |
| 81 | 1 / 769 / 235 / 197 / 3.74% | 10 / 522 / 111 / 104 / 3.25% | 9 / 518 / 108 / 103 / 3.40% | 221 (2.8%) / 221 (2.8%) | - |
| 82 | 1 / 730 / 202 / 211 / 2.58% | 10 / 486 / 91 / 85 / 2.93% | 9 / 492 / 91 / 85 / 2.80% | 179 (2.8%) / 181 (3.0%) | - |
| 83 | 1 / 723 / 216 / 186 / 2.44% | 10 / 488 / 121 / 89 / 3.28% | 7 / 498 / 123 / 89 / 3.10% | 205 (2.5%) / 203 (2.5%) | - |
| 84 | 1 / 728 / 247 / 216 / 3.22% | 10 / 492 / 118 / 99 / 3.21% | 9 / 492 / 117 / 99 / 2.98% | 225 (2.6%) / 217 (2.7%) | - |
| 85 | 1 / 759 / 240 / 199 / 2.05% | 10 / 492 / 110 / 92 / 3.24% | 10 / 492 / 110 / 92 / 3.24% | 212 (3.1%) / 215 (3.0%) | Q5 (builds) |

## Controls and baselines on the confirmation seeds (Fig. 2 of the letter)

| Variant | Seed 73 strong | F4 (all) | Overkill | Seed 74 strong | F4 (all) | Overkill |
|---|---|---|---|---|---|---|
| Proposed (TRIGGERED) | 147 | 142 | 3.04% | 118 | 120 | 2.73% |
| w/o V | 146 | 142 | 6.02% | 117 | 120 | 5.72% |
| Re-fit only (control) | 186 | 229 | 6.04% | 188 | 262 | 5.83% |
| STATIC | 271 | 267 | 3.06% | 267 | 275 | 2.00% |
| GB-W, re-trained | 230 | 266 | 3.29% | 203 | 268 | 3.03% |
| GB-WC, re-trained | 229 | 270 | 3.38% | 201 | 268 | 3.22% |
| GB-WC, last 60 days | 260 | 269 | 3.45% | 240 | 265 | 2.97% |
| ARF, post hoc limit | 217 | 142 | 3.04% | 186 | 119 | 3.03% |
| AMRules, post hoc limit | 279 | 141 | 2.94% | 286 | 120 | 2.96% |

## Online learners

ARF (10 trees, default ADWIN drift and warning detectors) and AMRules (default change detection, fitted to the 0/1
label and used as a score), river 0.27, on the GB-WC inputs. Periods 1-2 are learnt as warm-up; each lot is scored
before its label is learnt; the protocol limit for period p+1 is the 97% quantile of the scores of the normal lots of
period p; the lots of a period are learnt at its end. After the first run the learners were also scored with the
limit set post hoc on each test period's own normal lots (3% overkill; ties at the limit held at random); this uses
test labels and favours them. In a third run, added after review, each lot is scored one at a time under the protocol
limit and a held lot's label is learnt at once, as V receives it; released lots are learnt at the period end.
AMRules stopped on seed 84 with a library error in all runs.

Strong escapes (overkill) per seed; last row: mean F4 escapes per seed.

| Seed | ARF protocol | ARF post hoc | ARF at inspection | AMRules protocol | AMRules post hoc | AMRules at inspection | Proposed |
|---|---|---|---|---|---|---|---|
| 73 | 219 (12.4%) | 217 (3.0%) | 228 (5.8%) | 265 (17.0%) | 279 (2.9%) | 214 (16.7%) | 147 (3.0%) |
| 74 | 174 (8.0%) | 186 (3.0%) | 231 (16.6%) | 207 (35.4%) | 286 (3.0%) | 195 (17.0%) | 118 (2.7%) |
| 77 | 217 (9.3%) | 217 (3.0%) | 302 (6.2%) | 127 (44.3%) | 257 (2.9%) | 191 (9.3%) | 141 (3.7%) |
| 78 | 212 (9.8%) | 259 (3.0%) | 211 (17.4%) | 197 (24.2%) | 221 (3.0%) | 149 (4.3%) | 104 (3.4%) |
| 79 | 180 (14.7%) | 201 (3.0%) | 258 (7.3%) | 191 (15.2%) | 197 (2.9%) | 187 (8.5%) | 105 (3.1%) |
| 80 | 195 (6.9%) | 198 (3.0%) | 224 (8.0%) | 160 (34.2%) | 208 (3.0%) | 167 (5.3%) | 106 (2.7%) |
| 81 | 175 (10.6%) | 196 (3.0%) | 184 (7.1%) | 189 (34.1%) | 282 (2.9%) | 221 (14.9%) | 108 (3.4%) |
| 82 | 163 (15.3%) | 176 (3.0%) | 181 (5.5%) | 189 (33.6%) | 215 (2.9%) | 220 (17.1%) | 91 (2.8%) |
| 83 | 217 (11.7%) | 225 (3.0%) | 210 (7.2%) | 213 (32.7%) | 260 (3.0%) | 247 (12.2%) | 123 (3.1%) |
| 84 | 192 (11.6%) | 197 (3.0%) | 240 (9.0%) | failed | failed | failed | 117 (3.0%) |
| 85 | 184 (13.1%) | 198 (3.0%) | 196 (5.3%) | 187 (42.5%) | 248 (2.9%) | 199 (24.2%) | 110 (3.2%) |
| F4, mean | 126 | 136 | 109 | 116 | 127 | 120 | 127 |

## Partial causes

With the frozen code, normal decoy lots received the F4 or F5 value so that a fraction q of the lots with the value
are abnormal; decoys carry no signal. Endpoints (TRIGGERED): (E1, q in {0.8, 0.5}) both values registered within two
label cycles of onset; (E2, q in {0.8, 0.5}) F4+F5 escapes <= 0.70 x STATIC; (E3, all q) overkill <= 4%. For q = 0.3
the prediction, written before the run, was that neither value is registered.

| Seed | q | F4+F5 escapes (ratio) | Overkill | Strong escapes (STATIC) |
|---|---|---|---|---|
| 73 | 0.8 | 165 vs 413 (0.40) | 2.70% | 159 (271) |
| 73 | 0.5 | 167 vs 413 (0.40) | 3.83% | 181 (271) |
| 73 | 0.3 | 353 vs 412 (0.86) | 3.06% | 245 (271) |
| 74 | 0.8 | 152 vs 420 (0.36) | 2.52% | 128 (267) |
| 74 | 0.5 | 190 vs 420 (0.45) | 3.09% | 161 (267) |
| 74 | 0.3 | 353 vs 420 (0.84) | 3.02% | 221 (267) |

E1-E3 were met at q = 0.8 and 0.5. At q = 0.5 the rule held decoys until V suspended it: 155 and 101 false holds in
one period. STATIC escapes vary by one lot across q because the decoys enter its training data. At q = 0.3 E2 failed
and E3 was met; narrower combinations were registered and later suspended.

## Inspection lane and lot network

The lane adds a lot network as a further arbiter input and routes lots above the CHECK line to the measurement of
three named wafers (the first in processing order and the two with the largest u_w), at eps_C = 0.10.

- Wafer map: polar grid of 16 x 32 (radius x angle), circular padding on the angle axis; five convolution blocks
  (3 x 3, batch norm, GELU; 16, 16, 32, 32, 64 channels, two max-pools); mean and max pooling, linear layer to d = 96.
- Process data: MLP (two layers, GELU) on the per-wafer summaries; slot position (2 features) and chamber
  (embedding of 4) are added to the wafer token.
- Transformer over the wafers of a lot: 2 layers, 4 heads, feed-forward width 192, dropout 0.1, pre-norm, padding mask.
- Lot head: attention, mean and max pooling of the wafer tokens plus a CNN code of the lot-mean map (32), then an MLP
  (dropout 0.2) to one logit.
- Training per build on the periods before the calibration period: AdamW (lr 2e-3, weight decay 1e-2), one-cycle
  schedule, 40 epochs, batch 128, positive weight sqrt(n0/n1), random rotation of the angle axis as augmentation, best
  epoch by AUROC on a 10% split.

Endpoints on seeds 75-76: (L1) overkill <= 4%; (L2) strong escapes <= 0.80 x the system without the lane; (L3) total
escapes <= 0.80 x; (L4) at most three strong escapes of new causes after period 8; (L5) CHECK load <= 12% of lots.

| Seed | L1 | L2 | L3 | L4 | L5 |
|---|---|---|---|---|---|
| 70 (development) | 3.33% | 68 vs 93 | 336 vs 480 | 1 | 9.3% |
| 75 | 3.09% | 57 vs 85 | 337 vs 474 | 3 | 9.0% |
| 76 | 2.66% | 73 vs 104 | 316 vs 431 | 3 | 8.7% |

All endpoints held on both seeds.

## Model-class selection per unit

At every build, each supervised unit compared gradient boosting, a larger gradient boosting, L2 logistic regression
and extra trees by AUROC on the newest training period; the champion was replaced only if a challenger gained >= 0.02
with >= 10 abnormal lots. Endpoints on fresh seeds 77-78 against the frozen system: (U1) overkill at most 0.5 points
higher; (U2) total escapes not higher; (U3) strong escapes not higher; (U4) U2 or U3 at least 5% lower.
Seed 77: overkill 7.12% vs 3.65%, escapes 503 vs 522, strong 138 vs 141. Seed 78: 6.57% vs 3.43%, 456 vs 480,
95 vs 104. U1 failed on both seeds, so no improvement is claimed; the per-unit comparison is kept only as a health
report.

## Oracle test

Oracle (development seed, diagnostic): gradient boosting on the same features, all labels including later periods,
five-fold, at 3% overkill: recall 0.72 overall; 0-0.25 at eta = 0.05 for F1, F2, F3, F6; at eta >= 0.2: 1.00 (F1, F3),
0.71-1.00 (F2), 0.77-1.00 (F6).
