# Turning Escapes into Detectors: reproducibility material

Code, protocol and benchmark results for the IEEE RA-L letter
"Turning Escapes into Detectors: Self-Updating Factor Units for Online Lot Disposition in Semiconductor Manufacturing"
(D. Surahman and Y.-M. Hsieh).

## Contents

| Path | What it holds |
|---|---|
| `docs/PROTOCOL.md` | confirmation protocol, endpoints, every addendum in the order written |
| `docs/RESULTS.md` | per-seed results, controls and baselines, online learners, partial causes, inspection lane, model-class selection, oracle test |
| `docs/ADDITIONAL.md` | loop on a plain classifier (GB-W + T5 + V) and label-cycle sensitivity |
| `docs/FROZEN_HASHES.txt` | SHA-256 of the code files, recorded before the confirmation seeds were run |
| `results/*.csv` | the same numbers in machine-readable form |
| `code/` | the system, baselines and scoring scripts (see `code/README.md`) |

## Data

The benchmark (LotBench-811K) is built from the public WM-811K wafer-map data set (Wu et al., IEEE TSM 2015;
`LSWMD.pkl`), which must be downloaded separately. A seed sets the host lots, the context and the fault assignment.

The production data analysed in the letter (lines A-D) are confidential under agreements with the industrial
partners and are not included in any form; only the aggregated results reported in the letter are public.

## Seeds

Development: 70. Confirmation: 73-74. Additional test seeds: 77-85. Inspection lane: 75-76.
Earlier (failed) design: 71-72.

## License

Code: MIT. Documentation and results: CC BY 4.0.
