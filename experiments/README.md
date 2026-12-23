# Experiments

One folder per study. The names are historical ("spike" means a time-boxed experiment) and match `results/<folder>/` (outputs) and `docs/experiments.tsv` (per-run commands). The first study, `spike/`, writes to `results/spike01/`. The "Paper" column refers to an earlier, superseded version of the paper that is not kept in this repository, except for `spike19` and `spike20`, which are reported in `paper/report.pdf`. The short codes used in the tables and scripts (R0, C-ens, L-ens, B, R1, TEST-C, TEST-D, MECH) are explained in the table of names and codes in Appendix A of `paper/report.pdf`, and the constants are in its Appendix B (Table 4). S1-S8 and the appendix letters in the "Paper" column refer to the earlier version.

Run everything from the repository root, for example `.venv/bin/python experiments/spike13a/report13.py`. The scripts that rebuild their table from the data shipped here, without simulation, are `spike15a/stats15.py`, `spike15b/report15.py`, `spike13b/report13.py`, `spike11a/report11.py`, `spike12a/report12.py` and `spike16a/report16.py`; their output matches the shipped `table.md`. `spike19/table_from_episodes.py` and `spike20/table_from_episodes.py` recompute the numbers of those two runs from `episodes.csv.gz` and print OK or MISMATCH for each. The other report scripts need per-episode arrays that are not part of this repository and stop with a missing-file error. Some studies evaluated a locked test set once: do not repeat `spike10b`, `spike15a` or `spike15e` runs on TEST-B, TEST-C or TEST-D.

| Folder | What it tests | Result file | Paper |
|---|---|---|---|
| `spike/` | Can a behaviour-cloning MLP student of a mismodelled classical teacher beat the teacher on tracking? (H1) | `results/spike01/table.md` | pilot, not in the tables |
| `spike02/` | Does residual RL on a teacher with unmodelled weaknesses beat the teacher? (H2-H4) | `results/spike02/table.md` | S1 (the untuned-teacher row), Appendix F |
| `spike03a/` | Does a retuned classical controller tie residual PPO on 2-DoF tracking? (H5) | `results/spike03a/table.md` | S1, Section V, Appendix F |
| `spike03b/` | Juggling pilot: does residual RL beat the mirror-law teacher with one known error? (H6) | `results/spike03b/table.md` | S4 (pilot), Appendix F |
| `spike04/` | Does the retuned classical controller still tie residual RL under sensor noise and delay? (H7) | `results/spike04/table.md` | S2, Appendix F |
| `spike05/` | Juggling with an unknown per-episode plant error (H8) | `results/spike05/table.md` | excluded from the settings (RL recipe defective, classical saturated) |
| `spike06/` | Juggling with a wide, non-saturating unknown error (H8b) | `results/spike06/table.md` | S5, Appendix F |
| `spike07/` | Oracle headroom and fair RL on juggling (H9, H10) | `results/spike07/table.md` | S5, Appendix F |
| `spike08_diag/` | Diagnostic: headroom inside error cells, teacher tolerance to torque noise | `results/spike08_diag/expA.json` | support, no table |
| `spike09a/` | Task choice: headroom scan for the whip, classical tuning on CAL seeds (no TEST) | `results/spike09a/headroom.json` | S6 setup, Appendix B |
| `spike09b/` | Idealised whip: learned estimator and residual RL against the best classical method (H9w, H10w) | `results/spike09b/table.md` | S6, Section IV-E, Appendix A |
| `spike10a/` | Realistic-condition layer of the whip (sensor noise, friction, mass), classical baselines on CAL and holdout | `results/spike10a/holdout_summary.json` | S7 setup, Appendix A |
| `spike10b/` | Realistic whip, TEST-B: learned against classical identification, residual RL (H11, H12) | `results/spike10b/table.md` | S7, Section IV, Appendix A |
| `spike11a/` | Privileged-teacher distillation on the realistic whip (feasibility) | `results/spike11a/table.md` | S8, Appendix E |
| `spike12a/` | Do generative policies beat MLP regression on a multimodal teacher? | `results/spike12a/table.md` | S8, Appendix E |
| `spike13a/` | Is residual RL "not learned" because of the pipeline? Sanity gate on the realistic whip | `results/spike13a/table.md` | S7 (PPO), Section IV-E, Appendix C |
| `spike13b/` | Headroom decomposition and fragility sweep on HOLD and NEW seeds | `results/spike13b/table.md` | S7, Section IV-A, Appendix D |
| `spike14a/` | Estimator duel: learned against strengthened classical parameter estimation; budget | `results/spike14a/table.md` | S7, Section IV-B, Appendices C and D |
| `spike15a/` | TEST-C: true parameters (R1 - R0), probe cost, learned estimator against R0 (H13, H13b, H14) | `results/spike15a/table.md` | Sections IV-A and IV-B |
| `spike15b/` | Re-run of the learned side of S5, S6 and S3 with a gate-validated exploration scale | `results/spike15b/table.md` | S3, S5, S6, Appendix C |
| `spike15c/` | Learned-ensemble robust plan selection (B) and an asymmetric-critic RL gate | `results/spike15c/B_table.md`, `results/spike15c/B9_table.md` | S7, Section IV-B, Appendix D |
| `spike15d/` | Classical control for `spike15c`: robust plan selection with a classical Laplace ensemble (C-ens) | `results/spike15d/D_table.md` | S7, Section IV-B, Appendix D |
| `spike15e/` | TEST-D: the 2x2 of estimator by selection rule (H15, H15b, H16a, H16b) | `results/spike15e/table.md` | Sections IV-B and IV-C, Appendix A |
| `spike15f/` | Source of the MuJoCo "simulation unstable" warnings in executed whip episodes | `results/spike15f/summary.json` | Appendix A (limitations in detail) |
| `spike16a/` | Fair-protocol mini tables for catch, toss and Push-T | `results/spike16a/table.md` | Appendix F |
| `spike17a/` | Mechanism test of robust plan selection on 500 new seeds (MECH): width of the perturbation, unknown plant (H17a-e) | `results/spike17a/table.md`, `results/spike17a/summary.json` | Section IV-D, Appendix A |
| `spike18a/` | Headroom of the idealised whip at two plant integration steps (descriptive) | `results/spike18a/table.md`, `results/spike18a/summary.json` | Section VI, Appendix B |
| `spike19/` | Confirmation run on 800 new episodes: multi-model scoring of a fitted estimate against single-model scoring of a learned one, selection optimism, held-out models, equal-compute baselines (pre-specified, H19a-H19h) | `results/spike19/table.md`, `results/spike19/summary.json`, `results/spike19/episodes.csv.gz` | newer than the earlier version |
| `spike20/` | Main experiment on 2,000 new episodes: four plannings and eleven candidates on each side, scoring at the plant's time step; scoring against estimator, and where the multi-model gain comes through (pre-specified) | `results/spike20/table.md`, `results/spike20/summary.json`, `results/spike20/episodes.csv.gz` | newer than the earlier version |

The demos in `scripts/` (classical ladder, ball tasks, whip and Push-T sensitivity, student demo, MJX benchmarks) are not studies of their own; their commands and result files are in `docs/experiments.tsv`.

## Notes on `spike17a/` and `spike18a/`

These two folders take the repository root to be the parent of their own folder, which is `experiments/` here. Three consequences:

* The per-episode pickles of `spike17a` (about 23 MB) are not in this repository, so `analyze17a.py` and `calib17a.py` cannot be re-run from here. Their outputs are `results/spike17a/table.md`, `summary.json` and `calib.json`.
* `spike18a/analyze18a.py` can rebuild its table from the archive `results/spike18a/ep.tar.gz` (4,400 plain JSON episode files). Run from the repository root (about 10 seconds):
  `mkdir -p .scratch/s18a && tar -xzf results/spike18a/ep.tar.gz -C .scratch/s18a`, then
  `python experiments/spike18a/analyze18a.py --ep-dir ../.scratch/s18a/ep --out-dir ../.scratch/s18a/rebuilt`.
  The rebuilt `table.md` and `summary.json` equal the shipped ones except for the one line that prints the `--ep-dir` path.
* Running the simulation scripts (`run17a.py`, `run18a.py`, `c17a.py`, `run_formal18a.sh`) needs a layout in which `spike10b/`, `spike15c/`, `spike15d/` and `results/` are siblings of `spike17a/` and `spike18a/`. A scratch directory with symlinks to the folders under `experiments/`, plus `results` and `arena`, gives that layout. This was not tested here.

## Notes on `spike19/` and `spike20/`

* The raw per-episode records (about 35 MB and 227 MB) are not in this repository. `analyze19.py`, `analyze20.py` and the scripts in `paper/support/stats/spike20_posthoc/` read them, so they cannot be re-run from here. What is shipped is `results/spikeNN/episodes.csv.gz`, one row per episode with the success (0/1) of the candidate each rule selects, and `table_from_episodes.py`, which recomputes the pre-specified and post hoc numbers from it with the same paired bootstrap. CPU times and instability shares need the raw records and are not recomputed. `paper/support/stats/spike19_matched/` holds the post hoc 2x2 of `spike19` with candidates and plannings matched.
* The rule cards are not public. `results/spikeNN/lock.json` holds their SHA-256 and that of the inputs. When the card file is absent, `lock19.verify()` and `lock20.verify()` print a note and skip the comparison. The checks in `verify20.py` that expect a refusal from a wrong lock therefore behave differently here. There is no third-party timestamp. Some scripts and generated tables say "pre-registered"; the paper says pre-specified because the rule cards are not in a public registry.
* Like `spike17a/`, both folders take the repository root to be the parent of their own folder. To run the simulation scripts, first add a link to the results (`ln -s ../results experiments/results`); working files then go to `experiments/.scratch/`. With that link, the one-episode smoke sets (`experiments/spike19/run19.py smoke --stop 1 --nw 1` and the same for `spike20/run20.py`, a few minutes each) reproduced the stored scores of the original code bit for bit. Longer runs were not tested from this layout.

Comments and message strings of some scripts were edited for this release; the md5 values in `results/*/final_methods.json` refer to the original files.

Some folders import their predecessors read-only (for example `spike04` imports `spike03a`, which imports `spike02`, which imports `spike`), so keep them together.
