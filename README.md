# Splitting the Credit Between Estimation and Scoring: A Case Study on a Simulated Whip

**A robot arm flicks a chain at a target it cannot reach, and it does not know the chain's physics. Scoring each candidate swing on several slightly different models (4 rollouts) instead of one (1 rollout) added about 11 successes per 100 swings. My first conclusion, that this is worth more than a better estimate of the physics, did not survive once the estimator side also got 4 rollouts (post hoc).**

[中文版](README.zh-TW.md) | [Technical report (PDF)](paper/report.pdf) | arXiv: not posted yet | **[Interactive site](https://jadiouo.github.io/controller-ladder/)** | **[Play the arena in your browser](https://jadiouo.github.io/controller-ladder/arena/)**

When a planner has to act on a system whose physical parameters it does not know, it can improve in two ways: estimate the parameters better, or choose more carefully among the candidate plans. This repository holds the code, the stored results and an in-browser version of the seven simulated tasks behind a study that compares the two on one task, a simulated arm that whips a chain at a distant target. It is a case report on one task in one simulator. It proposes no new method, and it does not say which of the two is better in general.

Most of the code, the experiments, the statistics and the drafting were done by AI agents under the author's direction; see [Use of AI tools](#use-of-ai-tools).

![The seven tasks](paper/figures/fig_tasks.png)

*The seven tasks: (a) whip, the main test bed, (b) tracking, (c) pole balance, (d) catch, (e) toss, (f) Push-T, (g) juggling. Each panel is a MuJoCo render under nominal parameters from a classical teacher's rollout on a calibration seed.*

## What the study found

The chain has 13 unknown physical parameters. The arm first wiggles briefly, estimates them from what it felt, imagines candidate swings and picks one. Not knowing them costs this planner about 22 percentage points (pp) of success: 84.8% with the true values, 62.5% with fitted ones (one planning, one model; post hoc). There are two places to improve:

- **Change the estimator:** replace the classical fit with a learned estimator (neural networks trained on simulated data).
- **Change how swings are scored:** keep the estimate, but simulate every candidate swing on the central estimate and on three slightly different models, then choose from all four runs. This is *multi-model scoring*: 4 rollouts per candidate, against 1 for single-model scoring.

Below, pp means percentage points of success, brackets are 95% confidence intervals unless marked otherwise, "pre-specified" means the comparison and its decision rule were written down before the run, and "post hoc" means the analysis was chosen after seeing the data.

**The answer changed as the comparison got fairer.**

1. **First answer.** In a confirmation run of 800 episodes, the classical fit with multi-model scoring beat the learned estimator with single-model scoring by +5.8 pp [1.8, 9.9] (pre-specified).
2. **The planning was not matched.** The multi-model side had also planned three extra times and had three extra candidates. Matching these afterwards on the same episodes, the two changes could not be told apart: −1.2 pp [−5.2, 2.9] with 8 candidates each, −0.4 pp [−4.2, 3.5] with 11 (post hoc).
3. **A new experiment.** 2,000 new episodes, four plannings and eleven candidates on each side, scoring at the same time step as the simulated plant. Changing the scoring was worth +5.0 pp [1.7, 8.3] (99% interval, pre-specified) more than changing the estimator, **with 4 rollouts per candidate against 1**.
4. **The rollouts were not matched either.** Give the learned estimator 4 rollouts too (its one model, with added noise) and it reaches 80.7%, against 78.3% for the classical fit with multi-model scoring: −2.4 pp [−4.9, 0.0] for classical minus learned (post hoc). The first conclusion, that changing the scoring rule is worth more than changing the estimator, does not hold once the rollouts are matched. Computed with only the first planning's eight candidates, the difference of step 3 is +1.5 pp [−1.2, 4.2] (post hoc).

Success on the same 2,000 episodes (four plannings, eleven candidates on each side):

| Scoring rule (rollouts per candidate) | Classical fit | Learned estimator |
|---|---|---|
| Single model (1) | 65.9% | 73.3% |
| Multi-model (4) | 78.3% | 82.6% |
| One model with added noise (4) | 72.4% | 80.7% |

**What holds.**

- **Scoring each candidate more than once pays off.** Multi-model scoring (4 rollouts) added +10.8 pp [9.3, 12.4] over single-model scoring (1 rollout) on the same candidates (pre-specified). One model with added noise, also 4 rollouts, helped with both estimators.
- **A better estimator still matters.** Under single-model scoring the learned estimator was +7.4 pp [4.7, 10.2] ahead of the classical fit (73.3% against 65.9%, post hoc).
- **The gain can arrive by two routes.** Scoring models that differ only in the state the swing starts from, or only in the parameters used to simulate the swing, each recovered at least half of the multi-model gain (pre-specified). The two halves do not add up, and this does not explain why.
- **With the true parameters, scoring more than once still helps:** 84.8% to 90.6% with multiple models, or 90.8% with one noisy model (eight candidates, one planning; descriptive).

**Limits.** One simulated task, one set of trained networks, no hardware. The whip was made harder, with sensor noise, friction and mass variation chosen by the author, until there was room to improve. The intervals cover the variation across episodes, including each episode's own search seeds; they do not cover the training of the networks or the choice of settings. The two sides were not matched in compute or training data. No mechanism is established, and whether the chosen swings tolerate disturbances better was not measured. This does not show that scoring beats estimating, or that learned methods beat classical ones.

**Where the numbers come from.** Code: `experiments/spike19/` (the 800-episode run) and `experiments/spike20/` (the 2,000-episode run). Results: `results/spike19/`, `results/spike20/`, with one row per episode in `episodes.csv.gz`. Post hoc analyses: `paper/support/stats/`. To recompute and check them without any simulation:

```bash
python experiments/spike19/table_from_episodes.py
python experiments/spike20/table_from_episodes.py
```

**About the paper.** The technical report for these results is [`paper/report.pdf`](paper/report.pdf); its supplementary material is [`paper/supplement.pdf`](paper/supplement.pdf). It replaces an earlier version, not kept in this repository, which concluded that the selection rule helps more than the estimator from a comparison in which the multi-model side also had more plannings, candidates and rollouts.

The seven tasks are playable in the browser: all seven run in a MuJoCo WASM arena, and each was validated against the Python implementation (see [`web/arena/VALIDATION.md`](web/arena/VALIDATION.md)). Behind the study sits a MuJoCo framework in which robots, tasks, perturbations ("weaknesses"), controllers (PID, computed-torque + LQR, iLQR, iLQR-MPC, MPPI, residual RL, and imitation students such as BC, MIP, diffusion and flow matching) and the evaluation code plug into one interface, so every comparison is recorded and tabulated the same way.

## Videos

Each clip is a render from the simulator, played inline as a small GIF (click one for the MP4). The clips were rendered on calibration seeds (not test seeds). Where a second clip is shown, it is a calibration seed on which the classical teacher fails once a single model error is injected. Per-task goals, teachers and the role each task plays in the study are on the [project site](https://jadiouo.github.io/controller-ladder/#tasks).

**Whip: the main test bed.** The arm flings a chain of ten capsules so that the tip passes within 0.08 m of a target outside its 1.0 m reach. The chain state is not observed.

| Nominal | With model error: chain 10% shorter |
|---|---|
| [![whip nominal](docs/media/whip_success.gif)](web/media/whip_success.mp4) | [![whip failure](docs/media/whip_failure.gif)](web/media/whip_failure.mp4) |

**Other tasks.**

| Task and condition | Clip |
|---|---|
| Tracking: classical teacher, nominal plant | [![tracking](docs/media/tracking.gif)](web/media/tracking.mp4) |
| Pole balancing: classical controller (classical ladder only) | [![pole balance](docs/media/pole_balance.gif)](web/media/pole_balance.mp4) |
| Racket juggling: classical teacher | [![juggling](docs/media/juggling.gif)](web/media/juggling.mp4) |
| Catching a thrown ball: nominal | [![catch nominal](docs/media/catch_success.gif)](web/media/catch_success.mp4) |
| Catching: with model error, 10 ms ball-observation delay | [![catch failure](docs/media/catch_failure.gif)](web/media/catch_failure.mp4) |
| Toss into a basket: nominal | [![toss nominal](docs/media/toss_success.gif)](web/media/toss_success.mp4) |
| Toss: with model error, release 40 ms late | [![toss failure](docs/media/toss_failure.gif)](web/media/toss_failure.mp4) |
| Push-T: nominal | [![push-t nominal](docs/media/push_t_success.gif)](web/media/push_t_success.mp4) |
| Push-T: with model error, 30 ms sensor delay | [![push-t failure](docs/media/push_t_failure.gif)](web/media/push_t_failure.mp4) |

## Quick start

Python >= 3.10 (`pyproject.toml`). Dependencies: numpy, scipy, mujoco, pillow (an ffmpeg binary is optional, for mp4). MuJoCo is not pinned in `pyproject.toml`; the Python reference used to validate the browser arena was the `mujoco` 3.17.0 wheel (the browser arena uses the npm package mujoco@3.1.16, whose WASM build reports MuJoCo 3.5.1).

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e . pytest
python -m pytest -q                              # all tests, serial
python -m pytest -q tests/test_spike_repro.py    # numerical reproduction of spike01/02 (needs experiments/spike/ and experiments/spike02/ unchanged)
python scripts/demo_ladder.py                    # about a minute; writes tables and mp4 to results/arena_demo/
python -m http.server -d web                     # serve the portfolio site and the browser arena locally
```

Unit tests never write `results/.test_access.log`; real evaluations on the locked seed sets do (that log is not part of this export). Video backend: `MUJOCO_GL=egl` (set automatically by `arena.viz`). Some experiments (`spike*/`, `arena/learn`, `arena_mjx`, `scripts/mjx_*`) additionally need torch and/or JAX/MJX (and a GPU for the larger runs); they are not needed for the tests.

### Reproduce the tables

- Every experiment is one directory `experiments/spikeNN/` (code) with outputs in `results/spikeNN/` (`table.md`, JSON summaries, and compact per-episode data where small). `experiments/README.md` is the index: one row per experiment with what it tests, its result file and where it is used. The mechanism follow-up is `spike17a`, and the repeat of the idealised-whip headroom measurement is `spike18a`.
- The earlier version of the paper names methods descriptively (the baseline, fitted-robust, learned-single, learned-robust, the true-parameter planner). The repository files use short codes (R0, C-ens, L-ens, B, R1) and seed-set names (TEST-C, TEST-D, MECH); Table 3 in Appendix A of `paper/report.pdf` maps them to the names used there.
- `docs/experiments.tsv` lists, per run, the hypothesis ids, seeds, command and result file. `docs/canonical_numbers.md` maps every number used in the earlier version to a run, a result file with line number, and a command. Neither file covers `spike19` or `spike20`; for `spike19` and `spike20` see the notes in `experiments/README.md`.
- Cheap path (no simulation): `spike19` and `spike20` have `table_from_episodes.py` (above). These other scripts rebuild their tables from the data included here, and the output matches the shipped `table.md` exactly (checked on a fresh clone): `python experiments/spike15a/stats15.py` (TEST-C ladder), `python experiments/spike15b/report15.py`, `python experiments/spike13b/report13.py`, `python experiments/spike11a/report11.py`, `python experiments/spike12a/report12.py`, `python experiments/spike16a/report16.py`. For `spike18a`, `results/spike18a/ep.tar.gz` holds the per-episode files and `results/spike18a/table.md` the table. The other table scripts (for example `spike15e/stats15e.py testd`, `spike17a/analyze17a.py`, `spike10b/report10b.py`, `spike13a/report13.py`, `paper/support/stats/equivalence.py`) need per-episode arrays that are not in this release because of their size; they stop with a missing-file error and leave the shipped tables unchanged.
- Full re-runs use the commands in `docs/experiments.tsv`. Some are long (hours; RL training), and a few use locked test seeds that must be evaluated **once**: do not repeat TEST-B, TEST-C or TEST-D runs.
- The frozen whip estimator weights used on TEST-D are included (`results/spike15c/models/`, 15 MB). Other weights, training-data shards and large arrays are not included (size). Tables derived from them are included.

### Evaluation protocol in one paragraph

Seeds are split into disjoint sets: CAL (tuning), HOLD / NEW (model selection and fresh checks) and TEST sets: 0-49 (older experiments, reused) and the locked sets TEST-B 20000-20499, TEST-C 30000-30499 and TEST-D 40000-40499, each evaluated once after every choice was frozen. The mechanism follow-up used a fresh block of 500 seeds (MECH, 707000-707499) that is new but not a locked set. The later runs used further fresh blocks: 710000-710799 (`spike19`) and 711000-712999 (`spike20`). A learner's null result is read only after it passes a sanity gate (it must first learn a deliberately injected, known-learnable correction). Hypotheses, metrics and decision rules were written down before the runs they govern (see the section on pre-specified rules below). Confidence intervals are paired percentile bootstrap intervals over episodes; they include the variation from each episode's own search seeds but not the training of the networks or the choice of settings. The protocol is a tool for these results, not a contribution of the paper.

## Repository layout

| Path | Contents |
|---|---|
| `arena/` | Robots, tasks, perturbations, controllers, evaluation, viz, learning (BC/MIP/diffusion/flow) |
| `arena_mjx/` | JAX/MJX vectorised environment and PPO (GPU) |
| `experiments/` | Experiment code, one `spikeNN/` folder per study; `experiments/README.md` is the index |
| `scripts/` | Demos and MJX benchmarks |
| `tests/` | Unit tests and numerical-reproduction tests |
| `web/` | Portfolio site, task videos (`web/media/`) and the in-browser MuJoCo arena (`web/arena/`, validated against Python in `web/arena/VALIDATION.md`) |
| `docs/` | `experiments.tsv` (one row per run), `canonical_numbers.md` (numbers used in the paper), `ARCHITECTURE.md`, and `media/` (GIFs used in this README, converted from `web/media/*.mp4`) |
| `paper/` | `report.pdf`: the technical report; `supplement.pdf`: its supplementary material (learned controllers); `figures/`: the task renders and their script; `support/stats/`: equivalence, decomposition and post hoc scripts with their outputs |
| `results/` | Result files: tables, JSON summaries, small arrays, and the frozen whip estimator weights |
| top level | `README.md`, `README.zh-TW.md`, `CITATION.cff`, `LICENSE`, `THIRD_PARTY_LICENSES.md`, `pyproject.toml`, `requirements-lock.txt` |

Architecture, how to add a task / controller / perturbation, and the design decisions: `docs/ARCHITECTURE.md`.

## About the pre-specified rules

The decision rules were written down before the experiments they govern, and each locked test set was evaluated once, after every choice was frozen. There is no external registry and no third-party timestamp, so the order of events rests on the author's records. This repository is a cleaned export that holds the code and the result files only. For `spike19` and `spike20`, the SHA-256 values of the rule card and of the input files are in `results/spikeNN/lock.json`. The rule cards, the notes of each experiment and the full process record are kept by the author and are available on request (contact: see the paper's author line).

## Use of AI tools

The research question, the choice of tasks, every direction change and every decision recorded in the hypothesis cards were made by the author. Most of the code, the execution of the experiments, the statistical analysis and the drafting of the paper were carried out by AI agents (Anthropic's Claude models, used through Claude Code) working under the author's direction; internal reviews of the drafts were also simulated with AI agents. The author checked the results and takes full responsibility for the content.

## Citation

```bibtex
@misc{ho2026controllerladder,
  title  = {Splitting the Credit Between Estimation and Scoring:
            A Case Study on a Simulated Whip},
  author = {Ho, Hao-Ting},
  year   = {2026},
  note   = {Technical report},
  url    = {https://github.com/Jadiouo/controller-ladder}
}
```

Citation metadata: [`CITATION.cff`](CITATION.cff).

## License

MIT, see [`LICENSE`](LICENSE). Vendored third-party files keep their own licenses: [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md).
