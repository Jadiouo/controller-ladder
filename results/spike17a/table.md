# spike17a results (tag new, set new, N_planned 500, N_used 500, primary aggregator hit06, bootstrap 20000 paired)

Excluded seeds (excluded from EVERY condition): 0 (0.0 %) []
Confirmatory verdicts allowed (N_used >= 400 and exclusion <= 5 %): **True**

## 1. Success of the selected candidate (%, 95% CI), by condition and pool (K=2 conditions: mean of the two member draws)

| condition | centre | members | c8 (scoring only) | c11 (+ 3 member-own-best / restart candidates) |
|---|---|---|---|---|
| A | R0 | - | 65.2 [61.0, 69.4] | - |
| Bw0.1 | R0 | lap | 73.7 [70.3, 77.1] | - |
| Bw0.25 | R0 | lap | 73.6 [70.2, 76.9] | - |
| Bw0.5 | R0 | lap | 73.7 [70.4, 76.9] | - |
| Bw1 | R0 | lap | 74.0 [70.8, 77.2] | 79.6 [76.0, 83.0] |
| Bw2 | R0 | lap | 70.6 [67.1, 74.0] | - |
| Bw0.01 | R0 | lap | 70.4 [66.4, 74.4] | - |
| Bw0.001 | R0 | lap | 68.0 [63.8, 72.0] | - |
| C1 | R0 | iso | 74.2 [70.7, 77.6] | 79.6 [76.0, 83.0] |
| C2 | R0 | iso | 73.4 [69.6, 77.2] | - |
| D1 | R1 | iso | 88.0 [85.6, 90.4] | 94.6 [92.6, 96.6] |
| D2 | R1 | iso | 79.2 [75.6, 82.8] | - |
| R1 | R1 | - | 83.4 [80.0, 86.6] | - |
| Lb | L | nets | 76.6 [72.8, 80.2] | 84.8 [81.6, 87.8] |
| L0 | L | - | 69.6 [65.6, 73.6] | - |
| E1 | L | lapoff | 75.2 [71.4, 79.0] | - |
| E2 | R0 | netoff | 69.8 [65.8, 73.8] | - |
| F | R0 | restart | 65.2 [61.0, 69.4] | 65.8 [61.6, 70.0] |
| Fm | R0 | lap | 74.0 [70.2, 77.8] | 80.4 [76.8, 83.8] |
| Bw0.1.k2 | R0 | lap | 71.8 [67.8, 75.8] | - |
| Bw0.25.k2 | R0 | lap | 73.4 [69.6, 77.2] | - |
| Bw0.5.k2 | R0 | lap | 74.8 [71.0, 78.6] | - |
| Bw1.k2 | R0 | lap | 74.0 [70.2, 77.8] | - |
| Bw2.k2 | R0 | lap | 70.8 [66.8, 74.8] | - |
| C1.k2 | R0 | iso | 73.8 [70.0, 77.6] | - |
| D1.k2 | R1 | iso | 87.0 [84.0, 89.8] | - |
| C1th | R0 | iso/th | 71.2 [67.2, 75.0] | - |
| C1x | R0 | iso/x | 72.6 [68.6, 76.4] | - |
| D1th | R1 | iso/th | 89.4 [86.6, 92.0] | - |
| D1x | R1 | iso/x | 87.8 [84.8, 90.6] | - |

## 2. Paired gain over the centre-only base of the same centre (pp [95% CI]): A for R0-centred, R1 for R1-centred, L0 for learned-centred

| condition | c8 gain | c11 gain |
|---|---|---|
| Bw0.1 | +8.5 [+4.9, +12.1] | n/a |
| Bw0.25 | +8.4 [+4.6, +12.3] | n/a |
| Bw0.5 | +8.5 [+4.6, +12.4] | n/a |
| Bw1 | +8.8 [+4.9, +12.8] | +14.4 [+9.6, +19.2] |
| Bw2 | +5.4 [+1.1, +9.7] | n/a |
| Bw0.01 | +5.2 [+1.6, +8.8] | n/a |
| Bw0.001 | +2.8 [+0.0, +5.8] | n/a |
| C1 | +9.0 [+5.3, +12.8] | +14.4 [+9.8, +19.2] |
| C2 | +8.2 [+3.8, +12.6] | n/a |
| D1 | +4.6 [+1.7, +7.6] | +11.2 [+7.8, +14.6] |
| D2 | -4.2 [-8.2, -0.2] | n/a |
| Lb | +7.0 [+3.2, +11.0] | +15.2 [+10.8, +19.6] |
| E1 | +5.6 [+1.4, +9.8] | n/a |
| E2 | +4.6 [+0.4, +8.8] | n/a |
| F | +0.0 [+0.0, +0.0] | +0.6 [-4.4, +5.6] |
| Fm | +8.8 [+4.4, +13.4] | +15.2 [+10.2, +20.4] |
| C1th | +6.0 [+2.2, +10.0] | n/a |
| C1x | +7.4 [+3.4, +11.4] | n/a |
| D1th | +6.0 [+2.6, +9.4] | n/a |
| D1x | +4.4 [+1.0, +7.6] | n/a |

## 3. Pre-registered hypotheses (v10 card) 

**H17a** (c8 scoring gain vs Laplace width, R0 centre, K=2 mean): gain by width x0.1: +8.5 [+4.9, +12.1], x0.25: +8.4 [+4.6, +12.3], x0.5: +8.5 [+4.6, +12.4], x1: +8.8 [+4.9, +12.8], x2: +5.4 [+1.1, +9.7].
Delta (fitted change x0.1 -> x2) = -2.3 [-5.6, +1.0] (90% CI [-5.1, +0.5]); Psi = mean(G.25,G.5,G1) - mean(G.1,G2) = +1.6 [-0.2, +3.5] (90% [+0.1, +3.2]); mean gain +7.9 [+4.5, +11.4]; adjacent steps -0.1, +0.1, +0.3, -3.4; monotone = False; raw p (two-sided, on Delta) 0.1801.
varies (|Delta| >= 5.0, CI excludes 0) = False; degenerate (every width gain CI contains 0) = False; peak (Psi CI lower > 0) = False; FLAT (Delta 90% in +-5.0 AND Psi 90% in +-3.0 AND mean-gain CI lower > 0) = False.  **Label: unclear**

**H17b** (isotropic small members vs Laplace w=1, c8, K=2 mean): C1 - Bw1 = +0.2 [-2.9, +3.2] (90% [-2.4, +2.7]); C2 - Bw1 = -0.6 [-4.3, +3.0] (C2's chain-state scatter is about 1.4x Bw1's, so 'same size' holds in prior units only); C1 gain +9.0 [+5.3, +12.8], Bw1 gain +8.8 [+4.9, +12.8]. Non-inferior (90% lower > -5.0) = True; C1 gain >= 4 pp with CI lower > 0 = True; Laplace better (<= -5.0, CI upper < 0) = False; IUT raw p = max(0.0004, 0.0000) = 0.0004.  **Label: non-inferior**

**H17c** (R1 + isotropic members vs R1, c8, K=2 mean; PARAMETER uncertainty only, execution noise and model-class error are not excluded): D1 - R1 = +4.6 [+1.7, +7.6] (90% [+2.1, +7.1]); D2 - R1 = -4.2 [-8.2, -0.2]. Failure reduction (% of the remaining failures): D1 +27.7 [+11.3, +41.1], C1 +25.9 [+16.5, +34.6]. Supported (>= 4 and CI lower > 0) = True; below bar in pp (90% upper < 4) = False; below bar AND ratio CI upper (+41.1) < C1 ratio (+25.9) = False; raw one-sided p 0.0012.  **Label: supported**

**H17e** (same models and rule, only the candidate source differs): Bw1(c11) - Fm = -0.8 [-4.6, +3.0] (90% [-4.0, +2.4]). Descriptive: Bw1(c11) - F +13.8 [+8.8, +18.6]; Bw1(c11, centre-only scoring) - F +3.8 [-1.2, +8.6]; Fm - F +14.6 [+10.0, +19.2]; gains over A: F +0.6 [-4.4, +5.6], Fm +15.2 [+10.2, +20.4], Bw1(c11) +14.4 [+9.6, +19.2]. Supported (>= 4, CI lower > 0) = False; equivalent (90% inside +-5) = True; restart better (<= -4, CI upper < 0) = False; raw one-sided p 0.6826.  **Label: equivalent**

Holm (family H17a, H17b, H17c, H17e; alpha 0.05 family-wise): H17a raw 0.1801 adj 0.3602, H17b raw 0.0004 adj 0.0018, H17c raw 0.0012 adj 0.0036, H17e raw 0.6826 adj 0.6826

**Summary of labels** : H17a = unclear, H17b = non-inferior, H17c = supported  ->  report numbers and intervals; no mechanism is claimed

**2x2 shape vs size (c8)**: shape at small size C1 - Bw0.1 +0.5 [-2.0, +3.1]; shape at large size C2 - Bw1 -0.6 [-4.3, +3.0]; size with Laplace shape Bw1 - Bw0.1 +0.3 [-2.7, +3.4]; size with isotropic shape C2 - C1 -0.8 [-4.6, +3.0]; (Bw1 - Bw0.1) - (C2 - C1) = +1.1 [-3.2, +5.5] (CI lower > 0 = False).

**Sensitivities (descriptive)**

- first member draw only (K=1): Delta -4.2 [-8.4, +0.1], Psi +0.5 [-2.1, +3.0], C1 - Bw1 +0.6 [-3.4, +4.6], D1 - R1 +5.6 [+2.4, +8.8]
- secondary estimator, mean of 3 execution-noise streams (R0/R1-centred c8 only): Delta -2.6 [-5.7, +0.5], Psi +1.7 [+0.2, +3.3], C1 - Bw1 +0.2 [-2.5, +2.9], D1 - R1 +4.9 [+2.6, +7.3]; gains C1 +9.0 [+5.9, +12.2], Bw1 +8.8 [+5.4, +12.3], D1 +4.9 [+2.6, +7.3]; A level 65.5, R1 level 82.7; fraction of executions that flip with a new noise stream: 18.5 %

**Delta and Psi by aggregator (descriptive, 95% CI)**

| aggregator | Delta | Psi | mean gain |
|---|---|---|---|
| mean | -2.7 [-6.2, +0.9] | +2.1 [+0.2, +4.0] | +7.8 [+4.4, +11.2] |
| cmean | -1.2 [-4.7, +2.3] | +2.0 [+0.1, +3.9] | +8.1 [+4.8, +11.5] |
| hit04 | -1.3 [-4.4, +1.9] | +2.4 [+0.5, +4.3] | +6.8 [+3.6, +10.0] |
| hit06 | -2.3 [-5.6, +1.0] | +1.6 [-0.2, +3.5] | +7.9 [+4.5, +11.4] |
| max | -4.2 [-7.6, -0.7] | +2.1 [+0.2, +4.0] | +7.1 [+3.4, +10.8] |

## 4. Descriptive (not in Holm)

**H17d** (2x2 on c8 levels; learned vs Laplace): cells R0xLap 74.0, R0xnets 69.8, LxLap 75.2, Lxnets (=B members, hit06) 76.6. Total gap +2.6 [-2.2, +7.3]; centre effect +4.0 [-0.2, +8.2]; member effect -1.4 [-4.0, +1.2]; interaction +5.6 [+0.3, +10.9].

**H17f** (learned lead; Lb = the B members but scored with hit06): Lb - Bw_w (c8) x0.1: +2.9 [-2.1, +7.9], x0.25: +3.0 [-1.7, +7.8], x0.5: +2.9 [-1.9, +7.7], x1: +2.6 [-2.2, +7.3], x2: +6.0 [+1.2, +10.9]; c11 same rule Lb - Bw1 +5.2 [+0.6, +9.8]; v9 pairing (Lb c11/max - Bw1 c11/hit06) +5.2 [+0.6, +9.8].
Width rescue (same centre, same candidates; lead(w) = lead(1) - rescue(w)): Bw_w - Bw1 x0.1: -0.3 [-3.4, +2.7], x0.25: -0.4 [-3.3, +2.4], x0.5: -0.3 [-3.1, +2.4], x2: -3.4 [-6.4, -0.5].  **Reading: width alone does not recover the whole TEST-D lead (every Bw_w - Bw1 CI upper bound < 5.6)** (TEST-D lead of B over C-ens = 5.6 pp)

**Additional descriptive conditions (c8 gains over base, pp; NOT in the fit of H17a)**

| condition | what is perturbed | gain | gain with first draw only |
|---|---|---|---|
| Bw0.001 | Laplace x0.001 | +2.8 [+0.0, +5.8] | +2.8 [+0.0, +5.8] |
| Bw0.01 | Laplace x0.01 | +5.2 [+1.6, +8.8] | +5.2 [+1.6, +8.8] |
| Bw0.1 | Laplace x0.1 | +8.5 [+4.9, +12.1] | +10.4 [+6.4, +14.4] |
| C1 | iso sigma_C, theta + chain state | +9.0 [+5.3, +12.8] | +9.4 [+5.4, +13.4] |
| C1th | iso sigma_C, theta only (chain state of the centre) | +6.0 [+2.2, +10.0] | +6.0 [+2.2, +10.0] |
| C1x | iso sigma_C, chain state only (centre theta) | +7.4 [+3.4, +11.4] | +7.4 [+3.4, +11.4] |
| D1 | iso sigma_C around R1, theta + chain state | +4.6 [+1.7, +7.6] | +5.6 [+2.4, +8.8] |
| D1th | D1 theta only | +6.0 [+2.6, +9.4] | +6.0 [+2.6, +9.4] |
| D1x | D1 chain state only | +4.4 [+1.0, +7.6] | +4.4 [+1.0, +7.6] |

**Secondary continuous metric** (min(min tip distance, 0.5 m); improvement in mm, positive = closer; mean difference with 95% CI and z = mean/SE; read only when the success verdict is "inconclusive")

| contrast | improvement (mm) | z |
|---|---|---|
| Bw1 vs A | -16.9 [-24.4, -9.8] | -4.57 |
| C1 vs A | -11.7 [-19.1, -4.6] | -3.20 |
| D1 vs R1 | -3.0 [-6.1, +0.0] | -1.91 |
| Lb vs L0 | -10.8 [-17.1, -4.6] | -3.36 |
| C1 vs Bw1 | +5.2 [+0.1, +10.6] | +1.95 |
| Bw1(c11) vs Fm | +3.7 [-1.6, +9.3] | +1.34 |
| Bw2 vs Bw0.1 | -0.7 [-6.2, +4.8] | -0.24 |

**Candidate diversity** (pool c11 / restart conditions: number of unique candidates; sensitivity on episodes whose pools of both contrast arms have no duplicates)

| condition | mean unique candidates in the pool | episodes with a duplicate |
|---|---|---|
| Bw1 | 10.88 / 11 | 10.4 % |
| C1 | 10.80 / 11 | 16.2 % |
| D1 | 10.76 / 11 | 18.8 % |
| Lb | 10.74 / 11 | 19.4 % |
| F | 11.00 / 11 | 0.0 % |
| Fm | 11.00 / 11 | 0.0 % |

H17e contrast on the 448 episodes with no duplicate in either pool: Bw1(c11) - Fm -0.9 [-4.9, +3.1] (all episodes: -0.8 [-4.6, +3.0]).

## 5. Aggregator sensitivity (descriptive; gain over base, pp)

| condition | pool | mean | cmean | hit04 | hit06 | max |
|---|---|---|---|---|---|---|
| Bw0.1 | c8 | +8.4 | +8.0 | +6.2 | +8.5 | +8.4 |
| Bw1 | c8 | +8.8 | +9.3 | +7.4 | +8.8 | +7.4 |
| Bw1 | c11 | +14.0 | +13.4 | +13.2 | +14.4 | +13.8 |
| Bw2 | c8 | +4.6 | +5.8 | +4.4 | +5.4 | +3.3 |
| C1 | c8 | +7.4 | +8.0 | +6.8 | +9.0 | +10.4 |
| C1 | c11 | +13.2 | +13.4 | +14.6 | +14.4 | +15.6 |
| C2 | c8 | +8.2 | +9.0 | +5.0 | +8.2 | +4.6 |
| D1 | c8 | +4.4 | +4.8 | +2.6 | +4.6 | +4.2 |
| D1 | c11 | +10.8 | +10.8 | +10.4 | +11.2 | +11.2 |
| E1 | c8 | +5.0 | +4.4 | +6.0 | +5.6 | +4.2 |
| E2 | c8 | +4.4 | +4.2 | +3.0 | +4.6 | +6.2 |
| Lb | c8 | +8.0 | +8.0 | +6.8 | +7.0 | +7.6 |
| Lb | c11 | +15.2 | +15.0 | +14.0 | +15.2 | +15.2 |
| F | c8 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 |
| F | c11 | +0.6 | +0.6 | +0.6 | +0.6 | +0.6 |
| Fm | c8 | +10.2 | +10.4 | +8.2 | +8.8 | +7.4 |
| Fm | c11 | +15.2 | +15.4 | +15.2 | +15.2 | +13.0 |

## 6. Checks and CPU

executions with MuJoCo instability on the true plant: 0.00% of executions; CPU per episode mean 143 s (median 143), total 19.87 CPU-h; fit 38 s, centre stage-1 12 s, executions 7 s, extra-stream executions 6 s; per-condition plan+score CPU (s): Bw0.1 0.6, Bw0.25 0.6, Bw0.5 0.6, Bw1 13.7, Bw2 0.6, Bw0.01 0.6, Bw0.001 0.6, C1 13.7, C2 0.6, D1 13.7, D2 0.6, Lb 13.7, E1 0.6, E2 0.6, F 12.5, Bw0.1.k2 0.6, Bw0.25.k2 0.6, Bw0.5.k2 0.6, Bw1.k2 0.6, Bw2.k2 0.6, C1.k2 0.6, D1.k2 0.6, C1th 0.6, C1x 0.6, D1th 0.6, D1x 0.6