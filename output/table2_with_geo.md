# W-region comparison including the geostrophic physical baseline

| Method | MAE_u | MAE_v | MAE_vec | Source |
|---|---:|---:|---:|---|
| Marble | 0.25708 | 0.21335 | 0.38212 | baseline_rerun_W |
| ViT | 0.14740 | 0.14423 | 0.23019 | baseline_rerun_W |
| UNet | 0.16350 | 0.12364 | 0.23128 | baseline_rerun_W |
| FNO | 0.17721 | 0.15437 | 0.26463 | baseline_rerun_W |
| 4DVarNet | 0.00066 | 0.00049 | 0.00089 | baseline_rerun_W |
| THC (sparse EOF+AR1) | 0.09759 | 0.11888 | 0.17062 | baseline_rerun_W |
| GEO-130 | 0.08911 | 0.11936 | 0.17114 | mar_GEO (this project) |
| GEO-0 | 0.28798 | 0.19799 | 0.40523 | mar_GEO (this project) |
| GEO-CLIM | 0.08849 | 0.09166 | 0.14464 | mar_GEO (this project) |
| TBL-Net (W, lead-provided reference, not rerun) | 0.12885 | 0.11234 |  | lead-provided |

The six `baseline_rerun_W` rows and the TBL-Net reference are read-only comparisons; only the GEO rows are produced by this project. See `README.md` for the input-regime caveat: GEO uses test-time raw T/S, while Marble/ViT/UNet/FNO use coordinates/time only.