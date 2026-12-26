# W-region comparison with RG-GEO as the primary physical baseline

| Method | MAE_u | MAE_v | MAE_vec | Input regime | Source |
|---|---:|---:|---:|---|---|
| Marble | 0.25708 | 0.21335 | 0.38212 | coordinate/time | baseline_rerun_W |
| ViT | 0.14740 | 0.14423 | 0.23019 | coordinate/time | baseline_rerun_W |
| UNet | 0.16350 | 0.12364 | 0.23128 | coordinate/time | baseline_rerun_W |
| FNO | 0.17721 | 0.15437 | 0.26463 | coordinate/time | baseline_rerun_W |
| 4DVarNet | 0.00066 | 0.00049 | 0.00089 | observations at evaluated cells (hard data consistency) | baseline_rerun_W |
| THC (sparse EOF+AR1) | 0.09759 | 0.11888 | 0.17062 | training-period 4-variable history + AR(1) | baseline_rerun_W |
| RG-GEO (primary physical) | 0.16704 | 0.18665 | 0.29093 | W test z0 field + training-only T/S for g' (no test T/S, no test u/v) | mar_GEO/RG-GEO |
| GEO-130 (supplementary) | 0.08911 | 0.11936 | 0.17114 | test raw T/S (+ train u/v for GEO-CLIM); supplementary only | mar_GEO/GEO |
| GEO-0 (supplementary) | 0.28798 | 0.19799 | 0.40523 | test raw T/S (+ train u/v for GEO-CLIM); supplementary only | mar_GEO/GEO |
| GEO-CLIM (supplementary) | 0.08849 | 0.09166 | 0.14464 | test raw T/S (+ train u/v for GEO-CLIM); supplementary only | mar_GEO/GEO |
| TBL-Net (W, lead-provided reference, not rerun) | 0.12885 | 0.11234 |  | lead-provided | lead |

`RG-GEO` is the primary pure-physics baseline from suggestion 2. It uses only the W test-time thermocline-depth field z0 and a reduced-gravity g' estimated from training-period raw T/S. The GEO-130/GEO-0/GEO-CLIM rows are retained as supplementary diagnostics; they require test-time raw T/S and are not the same input regime as the coordinate/time baselines.