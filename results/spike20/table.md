# spike20 formal result (seeds 711000..712999; n_valid 2000, excluded 0, planned 2000)

**Decision: continue**  basis: ['a:X', 'a:P', 'b']  data_ok: True  G_pass: True

## Tests (fine mode, hit06; pp; 99 % CI except G 95 %)

| quantity | estimate [interval] | SD | label |
|---|---|---|---|
| G  Mbar (M - S, mean of the pools), 95 % | +10.8 [+9.3, +12.4] | 35.9 | pass |
| Q1  D_NP = NPbar - Mbar/2 | +1.5 [+0.0, +3.0] | 25.8 | undecidable |
| Q1  D_X = Xbar - Mbar/2 | +5.3 [+3.9, +6.8] | 25.4 | ge_half |
| Q1  D_P = Pbar - Mbar/2 | +2.9 [+1.4, +4.5] | 26.4 | ge_half |
| Q2  H3 - H1 (vs 3) | +10.2 [+8.9, +11.6] | 23.1 | holds |
| Q3  E = M(F) - S(L) | +5.0 [+1.7, +8.3] (98 %: [+1.9, +8.1]) | 58.5 | larger_scoring |

## Sensitivities (point estimates; the decision uses coarse / hit08 / mean)

| quantity | fine hit06 | coarse | hit08 | mean | fine+coarse replay |
|---|---|---|---|---|---|
| D_NP | +1.5 | +2.0 | +0.9 | +1.1 | +0.9 |
| D_X | +5.3 | +4.9 | +4.8 | +5.1 | +4.6 |
| D_P | +2.9 | +3.5 | +2.8 | +2.9 | +3.2 |
| E | +5.0 | +3.5 | +5.1 | +4.5 | +5.8 |
| Mbar | +10.8 | +9.8 | +11.1 | +10.8 | +11.1 |

## Per pool (fine, hit06; pp, 99 % CI)

| quantity | F pool | L pool |
|---|---|---|
| M - S | +12.4 [+9.4, +15.5] | +9.3 [+6.7, +12.0] |
| NP - S | +6.5 [+3.9, +9.0] | +7.4 [+4.9, +9.8] |
| X - S | +12.6 [+9.7, +15.6] | +8.9 [+6.4, +11.7] |
| P - S | +8.9 [+5.9, +11.9] | +7.8 [+5.5, +10.2] |
| N - S (descriptive) | +3.0 [+0.9, +5.1] | +2.9 [+0.9, +4.9] |
| Xi - S (descriptive) | +8.3 [+5.5, +11.2] | +10.6 [+8.0, +13.2] |

Interaction (M_F - S_F) - (M_L - S_L), descriptive: +3.1 [-0.9, +7.0]. Reported but not a main finding: ['Q2_holds'].

## Execution

CPU: {"n": 2000, "mean_s": 187.60490651974, "sd_s": 33.30073999405452, "min_s": 123.26480232700004, "max_s": 297.3177390679999, "exec_mean_s": 6.743074955126998, "total_h": 104.22494806652223}

Unstable scoring cells: {"F.coarse": 0.0339, "F.fcr": 0.0001, "F.fine": 0.0, "L.coarse": 0.0299, "L.fcr": 0.0, "L.fine": 0.0, "T.coarse": 0.0374, "T.fine": 0.0, "orig": 0.0325}
