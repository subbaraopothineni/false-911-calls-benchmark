# Code: false 911 call benchmark for wrist-worn cardiac arrest detection

Author: Subbarao Pothineni (ORCID 0009-0004-9267-608X)

This folder reproduces every number and figure in the manuscript
"How many false 911 calls? An open, semi-synthetic benchmark of escalation
policies for wrist-worn cardiac arrest detection".

## Data

Only open-access PhysioNet data are used, downloaded from PhysioNet's official
open-data mirror (https://physionet-open.s3.amazonaws.com/):

- BIG IDEAs Lab Glycemic Variability and Wearable Device Data, version 1.1.2
  (16 adults, Empatica E4: BVP, ACC, TEMP, EDA). Licence: ODC-By.
- Long-Term AF Database, MIT-BIH AF Database, Normal Sinus Rhythm RR Interval
  Database, Congestive Heart Failure RR Interval Database (reference annotations
  only). These are checked against the published SHA256 sums.

No credentialed data are used.

## How to run

    python3 -m pip install -r requirements.txt
    sh run_all.sh

Set `BENCH_DATA`, `BENCH_WORK` and `BENCH_FIG` to choose where downloaded data,
intermediate results and figures go (defaults are under your home folder).
A full run takes about an hour on 4 CPU cores with 16 GB RAM and needs about
45 GB of free disk while the wrist data are downloaded and converted.

## Files, in the order run_all.sh uses them

| File | What it does |
|---|---|
| fetch_bigideas.py | Downloads the wrist recordings and stores each signal as a NumPy array |
| fetch_rr.py | Downloads the four rhythm databases' annotations and checks SHA256 sums |
| features.py | Pulse periodicity, pulse amplitude, wrist motion, temperature and EDA on 8 s windows, 1 s hop |
| build_grid.py | Per-person feature grid on a common one-second clock |
| simulate.py | Inserts simulated pulseless episodes into the real raw signals (all scenarios) |
| detect.py | Personal baseline, alarm conditions, one alarm per run, automatic re-check |
| experiment.py | Settings grid, system definitions, cancel model, false-call rate |
| prepare.py | Builds grids, baselines and simulated arrests for every person |
| sweep.py | Runs every setting on every person |
| evaluate.py | Person-level 4-fold selection, held-out results, bootstrap and all sensitivity analyses (writes results.json) |
| armb.py | Atrial fibrillation notification tier (writes armb_results.json) |
| figures.py | Figures 1 to 4 |

## Results shipped with the code

`results/` holds the outputs of the run reported in the paper
(results.json, armb_results.json, persons.json, matched_insample.json), so the
numbers can be checked without rerunning.

## Seeds

Fold assignment uses NumPy seed 0; simulated arrests use seed 1000 + person
index; the bootstrap uses seed 1; dropout uses a seed derived from person and
dropout level.

## Licence

Code: MIT (see LICENSE). The PhysioNet data are not included; they keep their own licences.
