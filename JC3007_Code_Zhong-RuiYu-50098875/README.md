# JC3007 Project Report -- code and evidence

Zhong RuiYu, 50098875. This folder holds everything behind
`newTask/report.pdf`: the planners, the seeded experiment harness, the released
measurements, the analysis that turns them into the numbers the report quotes,
and the three checkers that fail if a quoted number stops matching its
measurement.

The report states 214 quantities. Every one of them is recomputed from the JSON
in `theory/exp_standard/` and asserted by `newTask/verify_report.py`. Nothing in
the report is typed in by hand: `make_tables.py` renders the tables into
`report.tex`, and the check runs on the rendered text.

## Layout

| path | what it is |
|---|---|
| `*.py` (top level) | the planners, the harness and the analysis, flat so that the imports work as written |
| `newTask/` | the report source, its figures, the three checkers and the built PDF |
| `theory/exp_standard/` | the released measurements, one JSON per experiment |
| `theory/exp_standard/seeds5/` | the five-draw replication of the main comparison |
| `_lit/movingai/` | the eight Moving AI grid families, 6.9 MB, as distributed |
| `3dmap/` | a manifest of the 39 voxel files the three-dimensional sentence uses (see `3dmap/MANIFEST.md` for why the corpus itself is not copied) |

## Code

**Planners.** `dl_engine.py` is the incremental channel every reuse experiment
shares: D\* Lite with the repair count and the exact queue-free cost estimate.
`bora_planner.py` is the planner the report proposes -- the accounting rule that
chooses per query between repair and reweighting. `mapio.py` reads the 2-D grids,
`map3d.py` the voxel volumes.

**Harness.** `exp_standard3.py`, `exp_fullmap.py` and `exp_scale.py` build the
instances and run one configuration. `exp_rigor.py` is the seeded harness: it
writes one JSON per stage with the seed on every row, so a row can be replayed.
`run_rigor.py` runs the eight stages in order.

**Extensions beyond the harness.** `exp_seeds5.py` (five draws, 1078 rows),
`exp_budget_cal.py` and `exp_budget_learned.py` (what a tighter budget does, and
the learned competitor), `exp_pilot_motion4.py` and `exp_pilot_corr.py` (the two
boundary pilots), `exp_3dreal.py` (the voxel probe).

**Analysis.** `rigor_stats.py` computes every quantity the report states --
paired bootstrap, sign-flip permutation, Holm correction, effect sizes,
leave-one-seed-out. `make_tables.py` renders those quantities into the
`%<<NAME>>` regions of `newTask/report.tex`.

**Checks.** `newTask/verify_report.py` (214 numeric and structural checks),
`newTask/style_check.py` (the register: no first person, a source in every
paragraph, 6--45 word sentences) and `newTask/check_pointers.py` (a number may
only appear in a sentence that cites the float containing it).

## Requirements

- Python 3.8 or newer for the experiment harness (numpy and matplotlib are the
  only dependencies). The checkers need numpy; `verify_report.py` was last run on
  Python 3.12.
- A LaTeX installation with `natbib`, `algorithm2e` and `booktabs` for the PDF.

```
python -m pip install -r requirements.txt
```

## Reproducing the evidence

Run from this folder. The first command is the expensive one: the eight stages
of the seeded harness run a few hundred thousand searches and take hours on one
core. Everything after it takes minutes.

```
python run_rigor.py                     # eight stages -> rigor_*.json
python exp_seeds5.py                    # five draws  -> seeds5/
python exp_budget_cal.py                # -> rigor_budget_cal.json
python exp_budget_learned.py            # -> rigor_learned.json, rigor_budget_sens.json
python exp_pilot_motion4.py             # -> pilot_motion4.json
python exp_pilot_corr.py                # -> pilot_corr.json
python exp_3dreal.py --out results_3d_rigor.json   # needs the voxel corpus
```

The released JSON is shipped, so the reproduction can be checked without
rerunning anything:

```
cd newTask
python verify_report.py                 # all 214 stated quantities
python style_check.py report.tex        # the register
python check_pointers.py report.tex     # pointer discipline
python count_words.py report.tex        # 2428 words of prose
```

On Windows, `run_checks.cmd` runs all four in one go. It takes an optional
interpreter as its first argument, so a machine whose default `python` lacks
numpy can pass the right one:

```
run_checks.cmd "C:\path\to\python.exe"
```

`verify_report.py` is the one that matters: it reads the released JSON, recomputes
every quantity, and fails on the first that no longer matches the text.

Last run inside this folder: 214 checks passed, 0 failed; 0 style failures;
0 pointer failures; 2428 words of prose.

## Rebuilding the PDF

From `newTask/`, three passes with `bibtex` between:

```
pdflatex -jobname=report report.tex
bibtex report
pdflatex -jobname=report report.tex
pdflatex -jobname=report report.tex
```

`newTask/report.tex` is the source; the `%<<NAME>>` regions in it are generated
by `make_tables.py`, so rerun that first if a measurement changes.

## Seeds

Seeds are `zlib.crc32` over the fields that identify a run (family, map, size,
change count, query count, draw index), never `hash()`, which Python salts per
process. Seeds 0--2 therefore reproduce the released rows exactly, and the
five-draw corpus of 1078 rows contains the three-draw corpus of 647 by
construction rather than by re-running it.

## What the reader can check without running anything

| report claim | where it comes from | asserted by |
|---|---|---|
| the main comparison, paired advantage, effect size | `rigor_planners.json` | `[planners]`, `[effect size]`, `[multiplicity]` |
| the threshold over the horizon, 1281 of 1412 | `rigor_sweep.json` | `[sweep]`, `[multiplicity]` |
| the quality budget audit | `rigor_budget.json`, `rigor_budget_cal.json` | `[budget]` (both blocks) |
| detour separating inside one horizon only | `rigor_sweep.json` | `[detour]` |
| the tail and its hindsight | `rigor_planners.json` | `[tail]` |
| where the queue-free estimate fails | `rigor_planners.json`, `figs/failure_cases.json` | `[proxy]`, `[failure cases]` |
| components, interactions, five draws | `rigor_ablation.json`, `rigor_factorial.json`, `seeds5/` | `[ablation]`, `[seeds]` |
| the motion-model and correlated-change pilots | `pilot_motion4.json`, `pilot_corr.json` | `[pilots]` |
| the voxel probe | `results_3d_rigor.json` | `[3D]` |
| the reproducibility record and its wall clock | `rigor_repro.json`, `rigor_timing.json` | `[planners]` (the 60 timing rows); the record itself is rendered by `make_tables.py` |

## Two honest limits of what is shipped

The voxel corpus is 217 MB, of which the 39 files the probe reads are 114.7 MB;
`3dmap/MANIFEST.md` lists them with sizes so the probe can be rerun once they are
in place, and the released rows are shipped so the claim can be checked without
them.

The wall-clock column is a single-core Python measurement and the report says so:
the check is deterministic in expansions, and the fourfold wall-clock gap is an
artefact of the implementation rather than a property of the algorithms.
