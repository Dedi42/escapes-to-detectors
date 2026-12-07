# Additional analyses (addenda 7 and 8)

Both analyses were written down before any seed was run, after the protocol was frozen; neither has an endpoint.
Numbers per seed are in `results/loop_on_gbw.csv` and `results/label_cycle_sensitivity.csv`.

## Loop on a plain classifier (`code/loop_gbw.py`)

Question: is the gain from the loop or from the dual-pattern units? GB-W (gradient boosting on the within-lot
features, re-trained every period) receives the unchanged loop of the frozen system: the register of the build at
period p (hypergeometric test, greedy cover, retirement) acts as a hold rule in period p+1; the GB-W limit and the rule
are calibrated jointly to 3% of the normal lots of period p; V suspends a registered value from the inspection
outcomes of the lots it held. GB-W has no context unit, so V acts on registered values only.
Same 11 test seeds, periods 3-12, labels and overkill target as the protocol.

Mean +- 95% CI over seeds 73, 74, 77-85 [min-max]:

| Variant | Escapes | Strong escapes | F4+F5 escapes | F1-F3+F6 escapes | Overkill (%) |
|---|---|---|---|---|---|
| TRIGGERED (proposed) | 499.5 +- 10.5 [480-525] | 115.5 +- 11.1 [91-147] | 150.4 +- 7.6 [135-171] | 349.1 +- 13.7 | 3.1 +- 0.2 [2.67-3.65] |
| GB-W | 675.6 +- 16.2 [638-709] | 210.8 +- 10.6 [179-230] | 325.9 +- 10.8 [302-353] | 349.7 +- 16.2 | 2.9 +- 0.2 [2.45-3.29] |
| GB-W + T5 (no V) | 489.4 +- 15.2 [453-516] | 121.4 +- 9.8 [96-140] | 149.8 +- 7.5 [133-169] | 339.5 +- 15.9 | 6.0 +- 0.2 [5.46-6.42] |
| GB-W + T5 + V | 499.9 +- 15.2 [465-525] | 123.1 +- 9.4 [98-141] | 149.8 +- 7.5 [133-169] | 350.1 +- 16.3 | 2.9 +- 0.2 [2.46-3.32] |

Strong escapes of GB-W + T5 + V minus TRIGGERED, per seed (73, 74, 77-85): -6, -6, 0, 25, 0, 18, 13, 7, 13, 10, 10
(mean 7.6 +- 6.6). The loop removes 34-45% of the strong escapes of GB-W and all of its excess context-cause escapes;
without V its overkill doubles. The units add about eight fewer strong escapes per seed.

Check: the GB-W variant reproduces `baseline_ext.py` exactly on every seed.

## Label-cycle sensitivity (`code/cycle_sens.py`)

The frozen system (TRIGGERED) with the label cycle, and hence the period length, set to 15, 30 or 45 days; everything
else unchanged. Warm-up is 60 days for 15 and 30 days and 90 days for 45 days, so totals below are over the common
window of days 90-364. Seeds 73, 74, 77, 78. The 30-day runs reproduce the confirmed runs exactly.
Delay: days from the first faulty lot to the start of the first period in which the rule holds a lot of that cause.

| Cycle | Seed | Builds | Strong escapes | F4+F5 escapes | Overkill | F4 delay (d) | F4 escaped before / after registration | F5 delay (d) | F5 escaped before / after |
|---|---|---|---|---|---|---|---|---|---|
| 15 | 73 | 16 | 82 | 76 | 3.62% | 15 | 64 / 0 | 15 | 12 / 0 |
| 15 | 74 | 16 | 81 | 77 | 3.68% | 15 | 62 / 0 | 14 | 15 / 0 |
| 15 | 77 | 15 | 93 | 90 | 4.95% | 15 | 79 / 0 | 11 | 11 / 0 |
| 15 | 78 | 16 | 63 | 73 | 3.37% | 15 | 56 / 0 | 14 | 17 / 0 |
| 30 | 73 | 9 | 145 | 165 | 3.05% | 30 | 142 / 0 | 30 | 23 / 0 |
| 30 | 74 | 8 | 114 | 152 | 2.78% | 30 | 120 / 0 | 29 | 32 / 0 |
| 30 | 77 | 9 | 139 | 171 | 3.69% | 30 | 145 / 0 | 26 | 26 / 0 |
| 30 | 78 | 8 | 103 | 157 | 3.53% | 30 | 126 / 0 | 29 | 31 / 0 |
| 45 | 73 | 5 | 210 | 278 | 3.20% | 30 | 140 / 99 | 0* | 0 / 39 |
| 45 | 74 | 6 | 188 | 284 | 3.01% | 30 | 121 / 123 | 44 | 40 / 0 |
| 45 | 77 | 5 | 217 | 314 | 2.94% | 30 | 146 / 125 | 41 | 43 / 0 |
| 45 | 78 | 5 | 194 | 281 | 3.17% | 30 | 125 / 112 | 44 | 44 / 0 |

\* On seed 73 at 45 days a pair registered at day 180 held some batch lots from their first day; 39 batch lots still
escaped, so the batch value itself was not covered from day 180.

Reading: a 15-day cycle halves the registration delay and the escapes before registration, at higher and more
variable overkill (the limit is calibrated on half as many normal lots) and about twice the rebuilds. With 45 days the
period that contains the onset of the route-step episode (days 135-179) also holds 15 days before it, in which the
route-step value is common on normal lots; the value alone is then not enriched enough, a narrower pair is registered,
and route-step lots keep escaping after registration. The label cycle must be shorter than the episodes it must catch.
