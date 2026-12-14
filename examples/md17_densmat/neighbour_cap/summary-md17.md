Conformers: for each baseline, the three evaluations use identical test and downstream conformers

## Matrix metrics, full test set

| model | graph | dataset | epoch | val loss | MAE | relative Frobenius error | R² per matrix | electron count error | overlap-weighted relative error | count |
|---|---|---|---|---|---|---|---|---|---|---|
| dense c1 | baseline | MD17ethanol_pbe_def2svp_delta_uptr_overlap.pickle | 48 | 0.00959 | 0.00965 | 0.388 | 0.843 | -3.64 | 0.333 | 3001 |
| dense c1 | old graph | MD17ethanol_pbe_def2svp_delta_uptr_overlap.pickle | 48 | 0.00960 | 0.00963 | 0.386 | 0.844 | -3.65 | 0.332 | 3001 |
| dense c1 | nearest 7 | MD17ethanol_pbe_def2svp_delta_uptr_overlap_nearest7.pickle | 44 | 0.01014 | 0.0102 | 0.403 | 0.834 | -3.98 | 0.348 | 3001 |
| Schur c1 | baseline | MD17ethanol_pbe_def2svp_delta_uptr_overlap.pickle | 47 | 0.00617 | 0.0111 | 0.416 | 0.826 | -3.93 | 0.351 | 3001 |
| Schur c1 | old graph | MD17ethanol_pbe_def2svp_delta_uptr_overlap.pickle | 48 | 0.00616 | 0.0113 | 0.42 | 0.822 | -4.07 | 0.365 | 3001 |
| Schur c1 | nearest 7 | MD17ethanol_pbe_def2svp_delta_uptr_overlap_nearest7.pickle | 47 | 0.00631 | 0.0114 | 0.428 | 0.816 | -4.67 | 0.38 | 3001 |

## Downstream metrics, test subset

| model | graph | epoch | density, absolute fractional error | density, integrated L² error | dipole error, au | count |
|---|---|---|---|---|---|---|
| dense c1 | baseline | 48 | 0.147 | 0.0329 | 2.88 | 300 |
| dense c1 | old graph | 48 | 0.146 | 0.0327 | 2.78 | 300 |
| dense c1 | nearest 7 | 44 | 0.157 | 0.0349 | 3.15 | 300 |
| Schur c1 | baseline | 47 | 0.158 | 0.0377 | 2.11 | 300 |
| Schur c1 | old graph | 48 | 0.164 | 0.039 | 1.53 | 300 |
| Schur c1 | nearest 7 | 47 | 0.196 | 0.0442 | 3.55 | 300 |

## Relative change of the error magnitude, nearest 7 against the old graph control

| model | MAE | relative Frobenius error | electron count error | overlap-weighted relative error | density, absolute fractional error | density, integrated L² error | dipole error, au |
|---|---|---|---|---|---|---|---|
| dense c1 | +6.0 % | +4.5 % | +8.9 % | +4.8 % | +7.7 % | +6.6 % | +13.3 % |
| Schur c1 | +0.9 % | +1.9 % | +14.7 % | +4.3 % | +19.2 % | +13.5 % | +131.5 % |

## Per conformer relative Frobenius error, full test set: difference between two evaluations

| model | pair | median relative difference | largest absolute difference |
|---|---|---|---|
| dense c1 | baseline against old graph | 0.038 | 0.23 |
| dense c1 | old graph against nearest 7 | 0.067 | 0.34 |
| Schur c1 | baseline against old graph | 0.012 | 0.024 |
| Schur c1 | old graph against nearest 7 | 0.023 | 0.06 |

Jobs: dense c1 baseline: 61238938, 61238939; dense c1 old graph: 62320028, 62320029; dense c1 nearest 7: 62320063, 62320064; Schur c1 baseline: 61236587, 61236588; Schur c1 old graph: 62324176, 62324177; Schur c1 nearest 7: 62324120, 62324122
