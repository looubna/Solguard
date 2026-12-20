# Section B — Phase 3 (synthetic software validation)

**SYNTHETIC data only. These results show the validators measure correctly and give the documented verdicts; they are not a measurement of SOLGUARD's real-world accuracy.**

Software fingerprint `062c3843013fab05`. B1 vertical limit 0.1 m used for tests only (real limit pending field requirements: default verdict INCONCLUSIVE).

| Test | Case | Kind | Expected | Got | Key numbers | Measurement vs truth | Note |
|---|---|---|---|---|---|---|---|
| B1 | good | positive | PASS | PASS | H RMSE 0.0576 m | 0.009 m | 4 layout warning(s) |
| B1 | shift_0p26 | boundary | PASS | PASS | H RMSE 0.267 m | 0.009 m | 4 layout warning(s) |
| B1 | shift_0p34 | boundary | FAIL | FAIL | H RMSE 0.3467 m | 0.009 m | 4 layout warning(s) |
| B1 | shift_0p5 | negative | FAIL | FAIL | H RMSE 0.5175 m | 0.0156 m | 4 layout warning(s) |
| B1 | rotated_0p4 | boundary | PASS | PASS | H RMSE 0.292 m | 0.0095 m | 4 layout warning(s) |
| B1 | rotated_0p5 | boundary | FAIL | FAIL | H RMSE 0.3662 m | 0.0129 m | 4 layout warning(s) |
| B1 | vbias_0p8 | positive | PASS | PASS | H RMSE 0.0438 m | 0.0058 m | 4 layout warning(s) |
| B1 | few_checks | insufficient data | INCONCLUSIVE | INCONCLUSIVE | H RMSE 0.0221 m | 0.0065 m | 3 layout warning(s) |
| B1 | occluded | insufficient data | INCONCLUSIVE | INCONCLUSIVE | H RMSE 0.0217 m | 0.0065 m | targets not found (kept in the list, not used): GCP6, GCP7 |
| B1 | typo_1m | error injection | FAIL | FAIL | H RMSE 0.5092 m | 0.0065 m | 4 layout warning(s) |
| B1 | en_swapped | error injection | REFUSED | REFUSED | H RMSE None m |  | surveyed points outside the product (wrong CRS or units?): GCP1, GCP2, GCP3, GCP4, GCP5, GCP6, GCP7, GCP8 |
| B1 | id_swap_checks | documented limit (not detectable) | PASS | PASS | H RMSE 0.0223 m | 0.0065 m | 4 layout warning(s) |
| B1 | wgs84 | positive | PASS | PASS | H RMSE 0.0223 m | 0.0065 m | 4 layout warning(s) |
| B1 | feet | positive | PASS | PASS | H RMSE 0.0223 m | 0.0065 m | 4 layout warning(s) |
| B1 | feet_undeclared | error injection | REFUSED | REFUSED | H RMSE None m |  | surveyed points outside the product (wrong CRS or units?): GCP1, GCP2, GCP3, GCP4, GCP5, GCP6, GCP7, GCP8 |
| B1 | check_used | error injection | REFUSED | REFUSED | H RMSE None m |  | check points used by the reconstruction (not independent): GCP8 |
| B1 | datum_mismatch | insufficient data (vertical) | PASS | PASS | H RMSE 0.0223 m | 0.0065 m | 4 layout warning(s) |
| B1 | recommended_5_5 | positive (approved layout) | PASS | PASS | H RMSE 0.0164 m | 0.0205 m |  |
| B1 | small_layout | layout warning | PASS | PASS | H RMSE 0.0159 m | 0.0212 m | 6 layout warning(s) |
| B1 | bunched_checks | layout warning | PASS | PASS | H RMSE 0.0157 m | 0.0205 m | 2 layout warning(s) |
| B1 | datum_with_separation | positive | PASS | PASS | H RMSE 0.0223 m | 0.0065 m | 4 layout warning(s) |
| B2 | good | positive | PASS | PASS | RMSE 0.1909 m, bias -0.0719 m, 15/16 within 0.5 m |  | TRE3: vegetation: crown top not fully reconstructed (photogrammetry misses thin branches) |
| B2 | dtm_offset_0p4 | negative | FAIL | FAIL | RMSE 0.504 m, bias -0.4719 m, 11/16 within 0.5 m |  | TRE1: vegetation: crown top not fully reconstructed (photogrammetry misses thin branches); TRE2: vegetation: crown top not fully reconstruct |
| B2 | dtm_offset_0p1 | boundary | FAIL | FAIL | RMSE 0.2466 m, bias -0.1719 m, 14/16 within 0.5 m |  | TRE1: vegetation: crown top not fully reconstructed (photogrammetry misses thin branches); TRE3: vegetation: crown top not fully reconstruct |
| B2 | dsm_shift_1m | negative | FAIL | FAIL | RMSE 0.1851 m, bias -0.0671 m, 16/16 within 0.5 m |  | the DSM fits the outlines best when moved -1.0 m east, -0.6 m north: outlines and DSM are not aligned (or the outlines were drawn offset) |
| B2 | dsm_shift_0p4 | boundary | PASS | PASS | RMSE 0.1871 m, bias -0.0673 m, 16/16 within 0.5 m |  | the DSM fits the outlines best when moved -0.4 m east, +0.0 m north: outlines and DSM are not aligned (or the outlines were drawn offset) |
| B2 | ground_misclass | error injection | FAIL | FAIL | RMSE 2.3863 m, bias -0.9026 m, 13/16 within 0.5 m |  | BLD1: ground misclassified: the DTM under the object is +9.43 m from the ground around it; BLD2: ground misclassified: the DTM under the obj |
| B2 | veg_loss | negative | FAIL | FAIL | RMSE 0.6141 m, bias -0.2741 m, 12/16 within 0.5 m |  | TRE1: vegetation: crown top not fully reconstructed (photogrammetry misses thin branches); TRE2: vegetation: crown top not fully reconstruct |
| B2 | smoothing | negative | FAIL | FAIL | RMSE 0.4691 m, bias -0.3794 m, 10/16 within 0.5 m |  | CON3: interpolation: the object's edges are 1.6 m wide (object 2.4 m wide): the reconstruction smoothed it and its top is lost; TRE1: vegeta |
| B2 | holes | insufficient data | INCONCLUSIVE | INCONCLUSIVE | RMSE 0.1788 m, bias -0.0688 m, 9/9 within 0.5 m |  | BLD3: occluded / no data: 0 % of the outline has DSM values; CON1: occluded / no data: 0 % of the outline has DSM values |
| B2 | feet | positive | FAIL | FAIL | RMSE 11.9453 m, bias -10.7676 m, 0/16 within 0.5 m |  | BLD1: measured height looks like feet (see warning); BLD2: measured height looks like feet (see warning) |
| B2 | height_swap | error injection | FAIL | FAIL | RMSE 2.1915 m, bias -0.0719 m, 13/16 within 0.5 m |  | BLD1: unexplained by the twin data (full coverage, ground consistent, sharp edges): check the field measurement and the object id; BLD3: une |
| B2 | few | insufficient data | INCONCLUSIVE | INCONCLUSIVE | RMSE 0.156 m, bias -0.0201 m, 8/8 within 0.5 m |  |  |
| B3 | good | positive | PASS | PASS | ground median 0.0334 / max 0.0523 m, pose 0.06 m, 0.167 deg, coverage 0.312 | 0.0091 m |  |
| B3 | nadir_like | positive | PASS | PASS | ground median 0.1097 / max 0.146 m, pose 0.12 m, 0.146 deg, coverage 0.332 | 0.0035 m |  |
| B3 | shallow_yaw | positive | PASS | PASS | ground median 0.0761 / max 0.2222 m, pose 0.06 m, 0.273 deg, coverage 0.312 | 0.0059 m |  |
| B3 | shallow_pitch_0p25 | boundary | PASS | PASS | ground median 0.2791 / max 0.7464 m, pose 0.06 m, 0.158 deg, coverage 0.312 | 0.0224 m |  |
| B3 | shallow_pitch_0p5 | negative | FAIL | FAIL | ground median 0.5378 / max 1.6911 m, pose 0.06 m, 0.408 deg, coverage 0.312 | 0.0248 m | B3-G FAIL; B3-R FAIL |
| B3 | wide_lens_ok | positive | PASS | PASS | ground median 0.1551 / max 0.4054 m, pose 0.12 m, 0.018 deg, coverage 0.337 | 0.0184 m |  |
| B3 | wide_lens_low_cov | boundary | INCONCLUSIVE | INCONCLUSIVE | ground median 0.1409 / max 0.2257 m, pose 0.12 m, 0.051 deg, coverage 0.263 | 0.0113 m | B3-C INCONCLUSIVE; B3-P INCONCLUSIVE |
| B3 | distortion_ignored | error injection | FAIL | FAIL | ground median 2.5341 / max 21.1883 m, pose 0.12 m, 4.318 deg, coverage 0.337 | 0.0125 m | B3-G FAIL; B3-P FAIL; B3-R FAIL |
| B3 | focal_3pct | boundary | PASS | PASS | ground median 0.1834 / max 0.4483 m, pose 0.06 m, 0.288 deg, coverage 0.312 | 0.0064 m |  |
| B3 | focal_8pct | negative | FAIL | FAIL | ground median 0.4838 / max 1.1728 m, pose 0.06 m, 0.465 deg, coverage 0.312 | 0.0097 m | B3-G FAIL; B3-R FAIL |
| B3 | pose_shift_0p6 | negative | FAIL | FAIL | ground median 0.3054 / max 0.4356 m, pose 0.56 m, 1.308 deg, coverage 0.312 | 0.0099 m | B3-P FAIL |
| B3 | pose_shift_1p5 | negative | FAIL | FAIL | ground median 0.8258 / max 1.1054 m, pose 1.46 m, 3.326 deg, coverage 0.312 | 0.0099 m | B3-G FAIL; B3-P FAIL; B3-R FAIL |
| B3 | height_0p8 | negative | FAIL | FAIL | ground median 1.0795 / max 1.6005 m, pose 0.85 m, 0.167 deg, coverage 0.312 | 0.0129 m | B3-G FAIL; B3-R FAIL |
| B3 | yaw_1p5 | negative | FAIL | FAIL | ground median 0.3981 / max 0.5887 m, pose 0.06 m, 1.524 deg, coverage 0.312 | 0.0009 m | B3-P FAIL; B3-R FAIL |
| B3 | clustered | insufficient data | INCONCLUSIVE | INCONCLUSIVE | ground median 0.05 / max 0.0873 m, pose 0.12 m, None deg, coverage 0.018 | 0.0034 m | B3-N INCONCLUSIVE; B3-C INCONCLUSIVE; B3-P INCONCLUSIVE |
| B3 | line | insufficient data | INCONCLUSIVE | INCONCLUSIVE | ground median 0.073 / max 0.1377 m, pose 0.12 m, 1.627 deg, coverage 0.005 | 0.0084 m | B3-N INCONCLUSIVE; B3-C INCONCLUSIVE; B3-P INCONCLUSIVE |
| B3 | occluded | insufficient data | INCONCLUSIVE | INCONCLUSIVE | ground median 0.0312 / max 0.0473 m, pose 0.06 m, 0.186 deg, coverage 0.273 | 0.0024 m | B3-N INCONCLUSIVE; B3-C INCONCLUSIVE; B3-P INCONCLUSIVE |
| B3 | no_camera_survey | insufficient data | INCONCLUSIVE | INCONCLUSIVE | ground median 0.0334 / max 0.0523 m, pose None m, 0.167 deg, coverage 0.312 | 0.0091 m | B3-P INCONCLUSIVE |
| B3 | clicks_swapped | error injection | FAIL | FAIL | ground median 0.0444 / max 18.4022 m, pose 0.06 m, 13.77 deg, coverage 0.312 | 0.0091 m | B3-G FAIL; B3-P FAIL; B3-R FAIL |
| B3 | mark_typo | error injection | FAIL | FAIL | ground median 0.0334 / max 2.0299 m, pose 0.06 m, 2.671 deg, coverage 0.312 | 0.0083 m | B3-G FAIL; B3-P FAIL; B3-R FAIL |
| B4 | good | positive | PASS | PASS | kappa 0.9735 (simulated), before 0.86, after 0.97 |  |  |
| B4 | before_low | positive | PASS | PASS | kappa 0.9735 (simulated), before 0.64, after 0.9 |  |  |
| B4 | after_poor | negative | FAIL | FAIL | kappa 0.9735 (simulated), before 0.66, after 0.66 |  | accuracy after corrections 66 % (< 80 %); before corrections 66 % (reported, not judged) |
| B4 | low_kappa | insufficient data | INCONCLUSIVE | INCONCLUSIVE | kappa 0.579 (simulated), before 0.86, after 0.97 |  | SIMULATED annotators: kappa 0.579 < 0.8: the reference labels are not reliable enough to judge the map |
| B4 | unresolved | insufficient data | INCONCLUSIVE | INCONCLUSIVE | kappa 0.9735 (simulated), before 0.8673, after 0.9694 |  | 100 of 100 points labelled by both; 2 disagreements unresolved |
| B4 | one_annotator | insufficient data | INCONCLUSIVE | INCONCLUSIVE | kappa None (simulated), before None, after None |  | 1 annotator(s); two independent annotators are needed |
| B4 | copied | error injection | INCONCLUSIVE | INCONCLUSIVE | kappa 1.0 (simulated), before 0.86, after 0.96 |  | the two annotation files have the same labels and the same time stamps on every point: one is a copy, there is no independent second annotat |
| B4 | class_permuted | error injection | FAIL | FAIL | kappa 0.9735 (simulated), before 0.86, after 0.46 |  | accuracy after corrections 46 % (< 80 %); before corrections 86 % (reported, not judged) |
| B4 | map_shifted | error injection | FAIL | FAIL | kappa 0.9735 (simulated), before 0.86, after 0.46 |  | accuracy after corrections 46 % (< 80 %); before corrections 86 % (reported, not judged) |
| B4 | real_with_sim | error injection | REFUSED | REFUSED | kappa None (simulated), before None, after None |  | simulated annotators or reviewer cannot be used for a real-world validation |
| B4 | unknown_points | error injection | REFUSED | REFUSED | kappa None (simulated), before None, after None |  | SIM-ANNOTATOR-1: labels for points that are not in the sample (1) |
