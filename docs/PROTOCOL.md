# Confirmation protocol

Reproducibility material for the letter "Turning Escapes into Detectors: Self-Updating Factor Units for Online Lot
Disposition in Semiconductor Manufacturing". Section, table and equation numbers refer to the letter.

Seed 70 was the only development seed. The code of each design was frozen, and its SHA-256 hashes recorded
(`docs/FROZEN_HASHES.txt`), before the confirmation seeds of that design were run. Results were scored by a script
written with the protocol (`code/check_protocol_v4c.py`); failed endpoints are reported as they are.

## Earlier design (failed, seeds 71-72)

The earlier design updated only on triggers T1-T4 and held a lot when the fused score exceeded the 3% limit.

Endpoints: (P1) overkill <= 4%; (P2) strong escapes <= 0.85 x STATIC; (P3) fewer builds than PERIODIC with strong
escapes <= 1.10 x PERIODIC + 5; (P4) F5+F6 escapes below the same system without T4.

| Seed | P1 overkill | P2 strong vs STATIC | P3 vs PERIODIC | P4 contribution of T4 |
|---|---|---|---|---|
| 71 | pass (3.84%) | pass (173 vs 216) | pass (7 vs 10 builds; 173 vs 168) | fail (identical without T4) |
| 72 | pass (2.89%) | fail (257 vs 257) | fail (257 vs 217) | fail (182 vs 182) |

On seed 72 no trigger fired in periods 7-10 after the batch fault appeared, although 16-21 batch lots escaped per
period: T1 compared recall with a calibration block whose recall was already low, and T4 could not see batch lots,
which carry no within-lot signal. This failure motivated T5.

## Frozen design and endpoints (seeds 73-74)

The frozen design adds to the earlier one: the recent-context unit (60-day window); registration of context values
by the hypergeometric test (Eq. 7 of the letter) with greedy cover; registration and retirement at rebuild; trigger
T5; and V (one-sided binomial, Pr(X <= m_v | h_v, 0.5) < 0.01, h_v >= 5), which suspends a driver and every pair
that contains it until the next rebuild. A lot is held if the fused score with the recent-context unit exceeds its
limit or the lot carries an active registered value; limit and rule are calibrated jointly to 3% of the normal
calibration lots.

Registration test: p_v = Pr(X >= a_v) < 1e-6, X ~ HG(N, A, n_v), a_v >= 5, a_v / n_v >= 0.5.

Endpoints per seed, periods 3-12, all to hold on both seeds:

- (Q1) overkill of TRIGGERED <= 4.0%;
- (Q2) strong escapes (eta >= 0.2) of TRIGGERED <= 0.70 x STATIC;
- (Q3) F5+F6 escapes of TRIGGERED <= 0.70 x STATIC;
- (Q4) V costs no recall: overkill of TRIGGERED not above TRIGGERED without V, and strong escapes at most 10 more;
- (Q5) fewer builds than PERIODIC, with strong escapes <= 1.10 x PERIODIC + 5.

For seeds 77-85 the scoring script was changed only to read the seed list and result-file name from two environment
variables (defaults: the original seeds and file names); the endpoint code is unchanged.

## Addenda, in the order written

Each addendum was written before the runs it governs, unless marked otherwise.

1. *Seeds 77-85* (before they were run): same frozen code; Q1-Q5 applied per seed and reported as the number of
   seeds that pass; mean and t-based 95% CI over the 11 test seeds 73, 74, 77-85. Seeds 80-85 ran out of memory on
   the first attempt and were re-run with the same code.
2. *External baselines* (before any seed): gradient boosting re-trained every period on all labelled lots, on
   within-lot features (GB-W) and with one-hot context (GB-WC); limit at the 97% quantile of the newest normal lots.
   Run first on seeds 73-74; after review, run with unchanged code on seeds 77-85.
3. *Model-class selection per unit* (before its confirmation seeds), see `RESULTS.md`.
4. *Partial causes* (before the run), see `RESULTS.md`.
5. *Windowed GB-WC* (after the protocol was frozen; not an endpoint): GB-WC on the last two labelled periods.
6. *Online learners* (before any seed), see `RESULTS.md`.
7. *Loop on a plain classifier* (before any seed; co-author request): GB-W plus the unchanged registration (T5) and V,
   `code/loop_gbw.py`; same seeds and protocol; no endpoint, reported as measured.
8. *Label-cycle sensitivity* (before any seed; co-author request): the frozen system with a label cycle of 15 and 45
   days instead of 30, everything else unchanged, `code/cycle_sens.py`; no endpoint, reported as measured.
