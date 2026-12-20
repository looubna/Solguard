"""Digital-twin validation (Section B): is the twin geometrically, spatially and semantically right?

  b1_gcp        orthophoto + DSM against surveyed ground control / check points (horizontal and vertical separately)
  b2_heights    object heights (DSM - DTM) against measured heights; DSM/DTM alignment
  b3_camera     camera calibration: projected ground marks and recovered pose against surveyed marks and camera position
  b4_materials  material map against two independent annotators (before and after the user's corrections)

Validators only read a product (the twin files) and a reference (survey / annotations); they never create their own
ground truth. Verdicts (PASS / FAIL / INCONCLUSIVE) come from the numbered rules in common.RULES with the thresholds in
common.DEFAULTS; no AI decides anything. Every run records whether its data is synthetic or real-world.
"""
