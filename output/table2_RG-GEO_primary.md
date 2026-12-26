# Table 2 (W test, 1,440 rows): RG-GEO as the physical baseline

| Method | MAE_u | MAE_v | MAE_vec | Input regime | Source |
|---|---:|---:|---:|---|---|
| Marble | 0.25708 | 0.21335 | 0.38212 | coordinate/time | baseline_rerun_W |
| ViT | 0.14740 | 0.14423 | 0.23019 | coordinate/time | baseline_rerun_W |
| UNet | 0.16350 | 0.12364 | 0.23128 | coordinate/time | baseline_rerun_W |
| FNO | 0.17721 | 0.15437 | 0.26463 | coordinate/time | baseline_rerun_W |
| 4DVarNet | 0.00066 | 0.00049 | 0.00089 | observations at evaluated cells (hard data consistency) | baseline_rerun_W |
| THC (sparse EOF+AR1) | 0.09759 | 0.11888 | 0.17062 | training-period 4-variable history + AR(1) | baseline_rerun_W |
| RG-GEO (primary physical) | 0.16704 | 0.18665 | 0.29093 | W test z0 field + training-only T/S for g' (no test T/S, no test u/v) | mar_GEO/RG-GEO |
| TBL-Net (W, lead-provided reference, not rerun) | 0.12885 | 0.11234 |  | lead-provided | lead |

RG-GEO uses only the W test-time thermocline-depth field z0 and a training-only g'; it does not use test T/S or test u/v. GEO-130/GEO-0/GEO-CLIM (which require test-time raw T/S) are kept only as supplementary diagnostics in `table2_with_RG-GEO.csv`.