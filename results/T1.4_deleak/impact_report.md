# T1.4 impact of removing the oracle leak

Runs aggregated: 132  |  masks: R0 `*_MAR_30per.csv`  |  metrics: `sni/metrics.py`

## Coverage and caveats

* MeanMode, MICE, MissForest, GAIN, MIWAE, HyperImpute: full 5 seeds x 2 datasets x 2 modes.
* KNN: 2 seeds. R0's own across-seed SD for KNN is exactly 0 on every metric (it takes no seed; `registry.py:393-395`), so extra seeds are replicates. The two seeds confirm it.
* **TabCSDI: 1 seed, and run on CPU rather than R0's GPU.** The shared RTX A6000 entered a fault state during this task (`nvidia-smi` reported `ERR!`; a bare `torch.randn(...).cuda()` followed by `synchronize()` did not return within 120 s). Both arms therefore ran on CPU, which keeps the legacy-vs-de-leaked contrast internally valid but breaks comparability with R0: the legacy arm does NOT reproduce R0's published TabCSDI numbers (see r0_crosscheck.csv). **TabCSDI's row of the impact table must be treated as provisional and re-run in P2.**
* All MICE runs were executed with `PYTHONHASHSEED=0`. Without it MICE is not reproducible at all (see hashseed_sensitivity.csv).

## MIMIC (MAR 30%)

_Delta/SD_R0 = the NRMSE change divided by R0's own across-seed standard deviation for that (dataset, method). `n/a` means R0's seed SD is exactly zero, i.e. the method is deterministic given the mask, so the delta -- however small -- is fully reproducible and not noise._

| method | seeds | NRMSE legacy | NRMSE de-leaked | Delta | Delta/SD_R0 | MAE legacy | MAE de-leaked | Delta | R2 legacy | R2 de-leaked | Delta | Acc legacy | Acc de-leaked | Delta | F1 legacy | F1 de-leaked | Delta |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| MeanMode | 5 | 0.12928 | 0.13083 | 0.00156 | n/a | 6.722 | 6.979 | 0.257 | -0.0270 | -0.0547 | -0.0277 | 0.5062 | 0.5062 | 0.0000 | 0.0995 | 0.0995 | 0.0000 |
| KNN | 2 | 0.08471 | 0.08472 | 0.00001 | n/a | 3.517 | 3.518 | 0.001 | 0.5373 | 0.5371 | -0.0002 | 0.7549 | 0.7549 | 0.0000 | 0.4091 | 0.4091 | 0.0000 |
| MICE | 5 | 0.09301 | 0.09172 | -0.00129 | -1.11 | 3.505 | 3.496 | -0.009 | 0.3293 | 0.3542 | 0.0248 | 0.5961 | 0.5932 | -0.0029 | 0.3149 | 0.3142 | -0.0008 |
| MissForest | 5 | 0.04460 | 0.04460 | 0.00000 | 0.00 | 1.633 | 1.633 | 0.000 | 0.8505 | 0.8505 | 0.0000 | 0.8360 | 0.8360 | 0.0000 | 0.5387 | 0.5387 | 0.0000 |
| GAIN | 5 | 0.18474 | 0.19238 | 0.00763 | 0.22 | 10.723 | 11.294 | 0.571 | -1.7881 | -1.7807 | 0.0074 | 0.2272 | 0.2298 | 0.0026 | 0.1241 | 0.1290 | 0.0049 |
| MIWAE | 5 | 0.04204 | 0.04204 | 0.00000 | 0.00 | 1.690 | 1.690 | 0.000 | 0.8538 | 0.8538 | 0.0000 | 0.8151 | 0.8151 | 0.0000 | 0.4913 | 0.4913 | 0.0000 |
| HyperImpute | 5 | 0.06065 | 0.06019 | -0.00046 | -0.10 | 2.584 | 2.576 | -0.008 | 0.7253 | 0.7328 | 0.0075 | 0.6019 | 0.6029 | 0.0010 | 0.3275 | 0.3268 | -0.0007 |
| TabCSDI | 1 | 0.08586 | 0.05314 | -0.03272 | -4.46 | 3.702 | 2.072 | -1.630 | 0.3927 | 0.7646 | 0.3719 | 0.6684 | 0.6916 | 0.0232 | 0.3352 | 0.3512 | 0.0161 |

Rank changes on MIMIC: NRMSE: HyperImpute 4->5; NRMSE: KNN 5->6; NRMSE: TabCSDI 6->3; NRMSE: SNI 3->4; MAE: HyperImpute 4->5; MAE: KNN 6->7; MAE: MICE 5->6; MAE: TabCSDI 7->3; MAE: SNI 3->4; R2: HyperImpute 4->5; R2: KNN 5->6; R2: TabCSDI 6->4

## NHANES (MAR 30%)

_Delta/SD_R0 = the NRMSE change divided by R0's own across-seed standard deviation for that (dataset, method). `n/a` means R0's seed SD is exactly zero, i.e. the method is deterministic given the mask, so the delta -- however small -- is fully reproducible and not noise._

| method | seeds | NRMSE legacy | NRMSE de-leaked | Delta | Delta/SD_R0 | MAE legacy | MAE de-leaked | Delta | R2 legacy | R2 de-leaked | Delta | Acc legacy | Acc de-leaked | Delta | F1 legacy | F1 de-leaked | Delta |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| MeanMode | 5 | 0.13958 | 0.13968 | 0.00010 | n/a | 14.710 | 14.717 | 0.007 | -0.0011 | -0.0022 | -0.0011 | 0.3517 | 0.3517 | 0.0000 | 0.1944 | 0.1944 | 0.0000 |
| KNN | 2 | 0.12795 | 0.12827 | 0.00032 | n/a | 13.611 | 13.609 | -0.002 | 0.0771 | 0.0729 | -0.0042 | 0.4542 | 0.4550 | 0.0007 | 0.4486 | 0.4490 | 0.0005 |
| MICE | 5 | 0.13448 | 0.13688 | 0.00239 | 1.21 | 15.035 | 15.353 | 0.318 | -0.0911 | -0.1634 | -0.0723 | 0.5592 | 0.5498 | -0.0094 | 0.5587 | 0.5490 | -0.0097 |
| MissForest | 5 | 0.09208 | 0.09208 | 0.00000 | 0.00 | 10.210 | 10.210 | 0.000 | 0.4852 | 0.4852 | 0.0000 | 0.6941 | 0.6941 | 0.0000 | 0.6928 | 0.6928 | 0.0000 |
| GAIN | 5 | 0.19970 | 0.19991 | 0.00022 | 0.03 | 27.189 | 27.346 | 0.157 | -1.8261 | -1.7435 | 0.0826 | 0.3368 | 0.3453 | 0.0085 | 0.2637 | 0.2851 | 0.0214 |
| MIWAE | 5 | 0.08844 | 0.08844 | 0.00000 | 0.00 | 9.974 | 9.974 | 0.000 | 0.5064 | 0.5064 | 0.0000 | 0.7011 | 0.7011 | 0.0000 | 0.6990 | 0.6990 | 0.0000 |
| HyperImpute | 5 | 0.10473 | 0.10414 | -0.00059 | -0.31 | 12.098 | 11.963 | -0.135 | 0.3448 | 0.3514 | 0.0066 | 0.6125 | 0.6127 | 0.0001 | 0.5860 | 0.5838 | -0.0021 |
| TabCSDI | 1 | 0.52240 | 0.14327 | -0.37914 | -3.64 | 235.708 | 15.988 | -219.720 | -236.3578 | -3.8800 | 232.4777 | 0.5336 | 0.5769 | 0.0433 | 0.5376 | 0.5702 | 0.0326 |

Rank changes on NHANES: NRMSE: GAIN 8->9; NRMSE: TabCSDI 9->8; MAE: GAIN 8->9; MAE: TabCSDI 9->8; Accuracy: MICE 5->6; Accuracy: TabCSDI 6->5; Macro-F1: MICE 5->6; Macro-F1: TabCSDI 6->5
