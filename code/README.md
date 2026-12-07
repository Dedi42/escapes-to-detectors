# Code

Python 3.12 with numpy 1.26, pandas 2.3, scipy 1.13, scikit-learn 1.7; `river` 0.27 for the online learners.

Put `LSWMD.pkl` (WM-811K) in a folder and set `LOTBENCH_DATA` to it. Every script takes the seed from `SEED`.
Builds are cached under `private/cache_build/` (one build takes 5-10 minutes on a desktop CPU).

| Script | What it runs | Output |
|---|---|---|
| `stream4c.py` | the proposed system: STATIC, TRIGGERED, PERIODIC (`STRAT` selects) | `out/stream_v4c_seed{S}_{STRAT}.json` |
| `check_protocol_v4c.py` | endpoints Q1-Q5 on the seeds in `SEEDS` | printed |
| `baseline_ext.py` | GB-W and GB-WC, re-trained every period (needs the cached builds) | `out/baseline_ext_seed{S}.json` |
| `baseline_online.py`, `baseline_online_v.py` | ARF and AMRules (river) | `out/baseline_online*_seed{S}_*.json` |
| `loop_gbw.py` | GB-W, GB-W + T5, GB-W + T5 + V | `out/loop_gbw_seed{S}.json` |
| `cycle_sens.py` | frozen system with label cycle `CYCLE` days (15, 30, 45) | `out/cycle_c{C}_seed{S}.json` |
| `summarise_additional.py` | means, intervals and CSVs of the two additional analyses (`REPO` = output folder) | `loop_on_gbw.csv`, `label_cycle_sensitivity.csv` |

Example (confirmation seed 73):

    set LOTBENCH_DATA=data
    set SEED=73
    python stream4c.py
    python baseline_ext.py
    python loop_gbw.py
    set SEEDS=73
    python check_protocol_v4c.py

Module map: `lotbench.py` builds LotBench-811K from WM-811K (the public part of the authors' experiment module);
`stream.py`, `stream4.py`, `stream4c.py` hold the units, arbiter, registration (T5), triggers and V; `lfe.py`,
`diagnose.py`, `dgls3.py`, `dgls_apply.py`, `dgls_attempt2_frozen.py`, `bench_lot.py`, `factor_map.py` compute the
unit evidence. Some identifiers and comments are in Indonesian.

## Relation to the frozen code

`docs/FROZEN_HASHES.txt` lists the hashes of the files as run. The released files differ from them only in that
(i) functions used only for non-public data sets were removed, (ii) the benchmark generator is imported from
`lotbench.py` instead of the authors' larger experiment module, and (iii) local paths were replaced by `LOTBENCH_DATA`.
With these files, seed 73 reproduces the published totals exactly (`docs/ADDITIONAL.md`).
The inspection-lane network, the model-class selection and the partial-cause runs are not included.
