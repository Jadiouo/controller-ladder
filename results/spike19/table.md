# spike19 results (tag new, set new, N_planned 800, N_used 800, bootstrap 20000 paired, rng 19)

Excluded seeds (excluded from EVERY condition): 0 (0.0 %) []
Confirmatory verdicts allowed (N_used >= 640 and exclusion <= 5 %): **True**

## 1. Success of the selected candidate (%, 95% CI)

| rule | definition | success |
|---|---|---|
| FS | R0 retuned at dt/4, centre score only, c8 | 63.5 [60.1, 66.9] |
| FM | C-ens: FS centre + 3 Laplace members, c11, hit06 | 77.8 [74.9, 80.6] |
| FM8 | same, c8 pool | 70.8 [67.6, 73.9] |
| LS | L-ens: learned centre, centre score only, c8 | 72.0 [68.9, 75.1] |
| LM | B: learned centre + 3 nets, c11, max | 81.6 [78.9, 84.2] |
| LM8 | same, c8 pool | 77.6 [74.8, 80.5] |
| LMh | LM with hit06 (common aggregator) | 82.8 [80.1, 85.2] |
| FMmax | FM with max | 77.2 [74.2, 80.1] |
| FMmean | FM with mean | 78.0 [75.1, 80.9] |
| FSold | R0 tuned at dt/2 (the paper configuration), ordinary episode | 66.4 [63.0, 69.6] |
| FSpop4 | FS, CMA-ES population x4 | 61.1 [57.8, 64.4] |
| FSrst4 | FS, CMA-ES restarts x4 | 64.6 [61.4, 67.9] |
| FSx4 | FS + 3 more complete plannings (other CMA seeds), c11, centre score only (CPU-matched; spike17a F) | 68.9 [65.6, 72.0] |
| FMx4 | the same 11 candidates scored FM-style (spike17a Fm) | 76.4 [73.4, 79.2] |
| FMpop4 | pop4 candidates, scored FM-style (c8-type pool) | 66.6 [63.4, 69.9] |
| FSps2 | FS with another planner seed | 60.0 [56.6, 63.4] |
| LSps2 | LS with another planner seed | 68.0 [64.8, 71.2] |
| R1 | true parameters, centre score only, c8 | 83.6 [81.0, 86.1] |
| SH1 | ONE held-out small (x0.1) Laplace member, no centre, c8 (mean of the 9 members) | 63.1 [60.9, 65.3] |
| SH3 | THREE held-out small members of one draw, no centre, hit06, c8 (mean of 3 draws) | 66.8 [64.1, 69.5] |
| SH1w1 | ONE held-out member of the C-ens width (x1), c8 | 62.6 [60.6, 64.5] |
| SH3w1 | three held-out members of the C-ens width, no centre, c8 | 70.9 [68.5, 73.2] |

## 2. The 2x2 (replication of spike15/17a/TEST-C/D on fresh seeds; pp [95% CI]). Rule = single estimate -> multi-model scoring (FM, LM as defined in the card); estimator = fitted -> learned

| contrast | pp |
|---|---|
| rule_on_fitted | +14.2 [+10.6, +18.0] |
| rule_on_learned | +9.6 [+6.1, +13.1] |
| estimator_without_rule | +8.5 [+4.1, +12.8] |
| estimator_with_rule | +3.9 [+0.1, +7.6] |
| rule_main | +11.9 [+9.3, +14.6] |
| estimator_main | +6.2 [+3.0, +9.4] |
| interaction | -4.6 [-9.6, +0.5] |
| FM_minus_LS | +5.8 [+1.8, +9.9] |
| LM_minus_FM | +3.9 [+0.1, +7.6] |
| sens_LMh_minus_FM | +5.0 [+1.1, +8.9] |
| sens_FS_old_rule | +11.4 [+7.1, +15.8] |
| sens_FS_old_estimator | +5.6 [+1.2, +10.1] |

## 3. Pre-registered hypotheses (v11 card) 

**H19a (selection optimism = winner's curse, R0 centre)**: excess optimism of the centre-only pick on independent Laplace members (FM.k2) = +0.065 [+0.057, +0.074] m; prior (MECH, post hoc) +0.075. Replicated if the 95% CI lower bound > +0.03 m and Holm p < 0.05. raw p 0.0000. Expected to be positive by construction (a minimum over noisy scores); it is NOT by itself evidence of model exploitation.
**H19b (selection optimism, true-parameter centre)**: same, centre R1, independent members R1i1.k2 (spike17a D1.k2 family) = +0.054 [+0.047, +0.062] m; prior +0.054 [+0.046, +0.062]. Replicated if lower bound > +0.02 m and Holm p < 0.05. raw p 0.0000
Sensitivity (m): R0|FM.k3 +0.058 [+0.050, +0.066]; R0|FM (k0) +0.061 [+0.053, +0.069]; R1|R1i1.k0 (learned-size, other draw) +0.051 [+0.044, +0.058]; R1|R1i2.k2 (Laplace-size) +0.080 [+0.071, +0.090]; R1|R1i2.k0 (Laplace-size) +0.079 [+0.070, +0.089]
**Specificity gate for the words "model exploitation"** (not a Holm test; it only licenses wording): optimism of the pick made by the CENTRE +0.065 [+0.057, +0.074] m, by ONE held-out small member (same independent set) +0.073 [+0.067, +0.080] m; difference (centre - held-out) -0.008 [-0.017, +0.000] m. Gate met if the 95% CI lower bound > +0.02 m: **False**. (MECH: -0.000 [-0.012, +0.012], i.e. not met.)
**H19c (does ONE held-out, nearly centre-accurate model (Laplace x0.1, c8, no centre) recover at least half of the multi-model gain FM8 - FS?)**: G_FM8 +7.2 [+3.9, +10.8]; G1 (one held-out) -0.4 [-3.1, +2.3]; share G1/G_FM8 -0.06 [-0.68, +0.25]; D' = (SH1 - FS) - 0.5 (FM8 - FS) -4.1 [-6.1, -2.0] (two-sided; D' > 0 = at least half; D' < 0 = less than half). Premise: G_FM8 CI lower bound > 0 (True). Holm p input = max(two-sided p of D', p(G_FM8 <= 0)) = 0.0002. Descriptive: G3 (three held-out) +3.3 [+0.4, +6.3]; x1 width: one -0.9 [-3.9, +2.1], three +7.4 [+4.2, +10.6]
  (MECH, post hoc, seen before this card: G_FM8 +8.8, G1 +1.8 [-1.6, +5.3], D' -2.6 [-5.3, +0.1]; the width x0.1 was chosen after looking at five widths; these are selected estimates and probably optimistic. The card does not assume the direction.)
**H19h (averaging reading: the score of one model is noisy, so several models do better)**: G3 - G1 = SH3 - SH1 +3.8 [+2.3, +5.2] pp; supported if the 95% CI lower bound > +3.0 pp (H0: <= +3.0) and Holm p < 0.05. raw p 0.1494. (MECH, post hoc, seen: +7.7 [+5.5, +9.8].) Descriptive (used only by the explanation table): D3 = SH3 - 0.5 FM8 - 0.5 FS -0.3 [-2.7, +2.1]; THREE held-out models recover at least half of FM8 - FS: False.

  Number-of-models curve (c8, hit06, gain over FS in pp [95% CI]) -- descriptive; held-out = small Laplace members unless marked x1:

  | models used in the selection | gain over FS |
  |---|---|
  | centre only (FS) | +0.0 [+0.0, +0.0] |
  | 1 held-out | -0.4 [-3.1, +2.3] |
  | 2 held-out | +3.0 [+0.2, +5.8] |
  | 3 held-out | +3.3 [+0.4, +6.3] |
  | 4 held-out | +4.2 [+1.2, +7.2] |
  | 6 held-out | +4.9 [+1.7, +8.1] |
  | 9 held-out | +4.6 [+1.1, +8.1] |
  | centre + 1 held-out | +2.3 [+0.2, +4.3] |
  | centre + 3 held-out | +4.6 [+2.0, +7.3] |
  | 1 held-out, x1 | -0.9 [-3.9, +2.1] |
  | 3 held-out, x1 | +7.4 [+4.2, +10.6] |
  | 4 held-out, x1 | +8.6 [+5.4, +11.8] |
  | centre + 3 held-out, x1 (= FM8) | +8.9 [+6.0, +11.8] |
  | 4 held-out minus centre + 3 (equal model count, x1) | -0.3 [-1.6, +1.0] |

**H19e (2x2 replication, the paper's original definitions: FM - LS = rule main effect minus estimator main effect)** +5.8 [+1.8, +9.9]; supported if the 95% CI lower bound > 0 and Holm p < 0.05. raw p 0.0038. (prior: C-ens - L-ens +6.2 [1.0, 11.4] on TEST-D.) The two "rules" differ (Laplace members + hit06 against nets + max, each chosen on CAL), so this is a comparison of the two original methods, not a clean factor decomposition.

**H19f (equal compute: none of a 4x CMA-ES population, 4x restarts (about 4x rollouts and about the CPU of FM) or 3 further complete plannings (CPU-matched), each with centre-only scoring, comes within 4 pp of multi-model scoring)**: FM - FSpop4 +16.6 [+12.6, +20.8]; FM - FSrst4 +13.1 [+9.0, +17.2]; FM - FSx4 +8.9 [+5.0, +12.8]; supported if H0: FM - baseline <= +4 pp is rejected for ALL THREE (Holm p, p = max of the three one-sided p). raw p 0.0069
  Pre-registered baseline readings (per baseline; 90% CI upper bound < +4 pp = caught up; 95% CI lower bound > +4 pp = leads by more than 4 pp; otherwise not determined): FM - FSpop4: 90% +16.6 [+13.2, +20.1] -> leads by more than 4 pp; FM - FSrst4: 90% +13.1 [+9.8, +16.6] -> leads by more than 4 pp; FM - FSx4: 90% +8.9 [+5.6, +12.1] -> leads by more than 4 pp
  descriptive: FSpop4_minus_FS -2.4 [-6.9, +2.0]; FSrst4_minus_FS +1.1 [-3.0, +5.2]; FSx4_minus_FS +5.4 [+1.6, +9.0]; FMpop4_minus_FSpop4 +5.5 [+2.0, +9.0]; FMx4_minus_FSx4 +7.5 [+3.9, +11.1]

**H19d (DESCRIPTIVE, scoring stage only; not in the Holm family)**: flagged = a scoring cell with an unstable MuJoCo warning, a clock reset or a non-finite value. Analytic argument (written before the run): a diverged scoring rollout is recorded as the clipped worst value 1.0, which can only make a candidate be REJECTED by argmin / hit06, never selected, so unstable scoring cannot create the multi-model gain; in the CAL smoke every flagged cell was also raw >= 1 and the centre columns of FS, FM, LS, LM and FMs had none (R1 and FSrst4 had a few). Search-stage (CMA-ES) warnings are not covered.
  Candidates with a flagged cell in the centre or any FM member are removed from the pools of BOTH FS and FM8 (symmetric). G_raw +7.2 [+3.9, +10.8]; G_clean +7.5 [+4.1, +10.9]; D = G_clean - 0.5 G_raw +3.9 [+2.0, +5.8] -> retained. G_raw - G_clean (paired, how much is lost) -0.2 [-1.4, +0.9]. Clip-flag (raw >= 1 m) removal: +7.5 [+4.1, +10.9]. Direct evidence: share of episodes in which the FS pick has a flag in an FM member 6.50%; the FM8 pick is flagged 1.75%; removal changes the FS pick in 6.25% and the FM8 pick in 1.50% of episodes.

| hypothesis | raw p | Holm p | verdict |
|---|---|---|---|
| H19a | 0.0000 | 0.0003 | SUPPORTED |
| H19b | 0.0000 | 0.0003 | SUPPORTED |
| H19c | 0.0002 | 0.0008 | one<half |
| H19e | 0.0038 | 0.0114 | SUPPORTED |
| H19f | 0.0069 | 0.0138 | SUPPORTED |
| H19h | 0.1494 | 0.1494 | not supported |

**Pre-written explanation row E8**: ONE held-out model recovers less than half and three do not gain 3 pp more either: neither reading explains the gain (it may need the centre model or the larger pool); no mechanism sentence. Status: selection optimism replicated (expected by construction, not itself evidence of exploitation); centre-specificity gate not met. Scoring-stage instability (descriptive): the gain is retained after symmetric removal of flagged candidates (search-stage warnings not covered).

## 4. Descriptive (not in the Holm family)

**dt asymmetry (retuned dt/4 R0 against the dt/2-tuned R0 on the same episodes)**: FS_minus_FSold -2.9 [-7.5, +1.9]; FM_minus_FSold +11.4 [+7.1, +15.8]; FM_minus_FS +14.2 [+10.6, +18.0]; LS_minus_FSold +5.6 [+1.2, +10.1]; LS_minus_FS +8.5 [+4.1, +12.8]. Disagreement FS vs FSold: 44.6% of episodes.
**planner-seed noise, FS** (same episode, another CMA seed; descriptive): FS 63.5 [60.1, 66.9], other seed 60.0 [56.6, 63.4]; diff -3.5 [-8.0, +1.0] pp; outcome flips in 43.0% of episodes; SD of the paired difference 0.655; planner-seed-only 95% half-width of a 800-episode rate 3.2 pp (inference: sd(diff)/sqrt(2) per episode)
**planner-seed noise, LS** (same episode, another CMA seed; descriptive): LS 72.0 [68.9, 75.1], other seed 68.0 [64.8, 71.2]; diff -4.0 [-8.1, +0.1] pp; outcome flips in 35.5% of episodes; SD of the paired difference 0.595; planner-seed-only 95% half-width of a 800-episode rate 2.9 pp (inference: sd(diff)/sqrt(2) per episode)

**Instability records** (share of scoring cells; "flag" = warning / clock reset / non-finite; "clip" = raw score >= 1 m): FS: flag 3.31% (centre 3.31%, members nan%), clip 3.31%, episodes with a flag 21%; FM: flag 3.63% (centre 3.17%, members 3.79%), clip 3.66%, episodes with a flag 60%; FM.k2: flag 3.84% (centre 3.17%, members 4.06%), clip 3.88%, episodes with a flag 61%; FMs: flag 3.50% (centre 3.17%, members 3.61%), clip 3.51%, episodes with a flag 53%; LS: flag 3.86% (centre 3.86%, members nan%), clip 3.86%, episodes with a flag 24%; LM: flag 3.33% (centre 3.43%, members 3.30%), clip 3.34%, episodes with a flag 53%; R1: flag 3.86% (centre 3.86%, members nan%), clip 3.86%, episodes with a flag 26%; R1i1.k2: flag 3.84% (centre 3.86%, members 3.84%), clip 3.86%, episodes with a flag 50%; proxy (stage-1 simulator) candidates with a reset 0.21%; true-plant executions with INST>0 0.00%

**Aggregator sensitivity of FM (gain over FS, pp; c8 / c11)**: mean: +7.2 [+3.8, +10.8] / +14.5 [+10.8, +18.2]; cmean: +7.2 [+3.9, +10.8] / +14.4 [+10.6, +18.1]; hit04: +6.0 [+2.6, +9.4] / +13.9 [+10.1, +17.6]; hit06: +7.2 [+3.9, +10.8] / +14.2 [+10.6, +18.0]; max: +8.8 [+5.1, +12.2] / +13.8 [+9.9, +17.6]

**Effective candidates**: FM pool (11 nominal): 10.86 unique, exact duplicates in 12.1% of episodes, 0.13 of the 3 member-own candidates within 0.05 rad (max-abs over the 4x3 knots) of a c8 candidate; FSx4 pool: 11.00 unique, duplicates in 0.0% of episodes.

**CPU (s per episode, mean)**: total 126.1, fs_old 17.2, fit 12.4, nets 0.1, stage1_centres 11.6, plan_score_total 88.4, exec 8.1. CMA-ES rollouts actually run (0 = cache hit): stage1_L 168, stage1_R0 166, stage1_R1 162, FM_members 503, FSx4 503, FSpop4 301, FSrst4 690, FSps2 169, LM_members 497, LSps2 164
