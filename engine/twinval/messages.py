"""Every sentence the digital-twin validation writes for people (warnings, refusals, per-item reasons, route errors).

One template per code; values are filled in already formatted. The dashboard keeps the same templates translated
(web/src/twinMessages.ts) and recognises a stored English sentence by its template, so runs saved earlier are
translated too. tests/test_twinval.py checks that both lists stay identical. Terminology matches the rule texts:
check points / control points, marks, outlines, DSM / DTM, orthophoto.
"""

MESSAGES = {
    # B1 survey layout (advisory)
    'b1.ctl_min': '{n} control points: WebODM needs at least 3 (5 recommended) to georeference with them',
    'b1.ctl_few': '{n} control points: 5 recommended (4 corners + centre)',
    'b1.chk_min': '{n} check points: at least {need} are needed for a verdict (5 recommended)',
    'b1.chk_few': '{n} check points: the RMSE rests on few points; 5 or more recommended',
    'b1.too_few_targets': 'too few targets to judge their spread over the site',
    'b1.small_layout': 'small layout: the targets enclose {p} % of the mapped area; errors elsewhere are not tested',
    'b1.extrapolation': 'check points outside the area enclosed by the control points (extrapolation, larger errors expected): {ids}',
    'b1.near_control': "check point {id} is {d} m from a control point (< 0.3 x the site's target spacing {s} m): it tests little beyond that control point",
    'b1.bunched': 'check points bunched: they enclose {p} % of the target area',
    'b1.quarters': 'check points lie in {n} of the 4 quarters of the site: part of the site is untested',
    'b1.swap_limit': 'known limit: if two check-point labels were exchanged in the survey file, this cannot be detected',
    'b1.not_found_list': 'targets not found (kept in the list, not used): {ids}',
    # B1 target finding (per point)
    'b1.outside_ortho': 'outside the orthophoto',
    'b1.no_target': 'no target centre (contrast {c}, {k} dark/light changes, need 4)',
    # B1 refusals
    'b1.dup_id': 'the same point id appears twice in the survey',
    'b1.bad_role': "every point needs role 'control' or 'check'",
    'b1.leaked': 'check points used by the reconstruction (not independent): {ids}',
    'b1.outside_product': 'surveyed points outside the product (wrong CRS or units?): {ids}',
    'b1.geo_units': '{crs} is geographic: x/y must be degrees, not {unit}',
    'b1.geo_range': '{crs} expects lon/lat degrees; got {x}, {y}',
    'row': '{id}: {detail}',
    'unknown_unit': 'unknown unit {unit}',
    'inputs_refused': 'inputs refused: {detail}',
    # B2
    'b2.grids': 'DSM and DTM grids differ (CRS {a} / {b}, size {sa} / {sb}); resample first',
    'b2.dup_id': 'the same object id appears twice',
    'b2.outside_product': 'outline outside the product',
    'b2.occluded': 'occluded / no data: {p} % of the outline has DSM values',
    'b2.ground_misclass': 'ground misclassified: the DTM under the object is {d} m from the ground around it',
    'b2.vegetation': 'vegetation: crown top not fully reconstructed (photogrammetry misses thin branches)',
    'b2.interpolation': "interpolation: the object's edges are {e} m wide (object {w} m wide): the reconstruction smoothed it and its top is lost",
    'b2.offset_warning': 'the DSM fits the outlines best when moved {dx} m east, {dy} m north: outlines and DSM are not aligned (or the outlines were drawn offset)',
    'b2.offset': 'outline offset: best DSM fit {d} m away',
    'b2.feet_warning': 'twin / measured height is {r} for most objects: the measured heights look like feet, not metres',
    'b2.feet': 'measured height looks like feet (see warning)',
    'b2.unexplained': 'unexplained by the twin data (full coverage, ground consistent, sharp edges): check the field measurement and the object id',
    # B3
    'b3.dup_id': 'the same mark id appears twice',
    'b3.not_visible': 'marks not visible in the image (not used): {ids}',
    'b3.outside_image': 'clicked pixels outside the {w} x {h} image: {ids}',
    'b3.no_hit': 'rays that never meet the terrain (sky / beyond the model): {ids}',
    # B4
    'b4.sim_real': 'simulated annotators or reviewer cannot be used for a real-world validation',
    'b4.not_submitted': 'annotations not submitted yet (not used): {names}',
    'b4.no_id': 'each annotation file needs its own annotator id',
    'b4.extra_points': '{name}: labels for points that are not in the sample ({n})',
    'b4.bad_classes': '{name}: unknown classes {classes}',
    'b4.more_than_two': '{n} annotators: kappa uses the first two ({a}, {b})',
    'b4.all_agree': 'the two annotators agree on every point: check that they labelled independently',
    'b4.changed_after': 'an annotator changed labels after the other had submitted: independence not guaranteed',
    'b4.outside_map': '{n} reference points fall outside the material map (no data)',
    # automatic twin quality check (quality.py): one instruction each; {where} = a part of the site
    'q.no_dsm': 'The surface model is missing. Generate the digital twin again.',
    'q.holes': 'Part of the site has no surface model ({where} part). Add drone photos covering this area and generate the twin again.',
    'q.holes_critical': 'A large part of the site has no surface model ({where} part). Add drone photos covering this area and generate the twin again before using the heat results.',
    'q.no_dtm': 'The ground model is missing, so heights could not be checked. Generate the digital twin again.',
    'q.grids': 'The ground and surface models do not line up. Generate the digital twin again.',
    'q.ground': 'The ground model is wrong in part of the site ({where} part): it lies on top of objects. Generate the digital twin again.',
    'q.ground_critical': 'The ground model is wrong in a large part of the site ({where} part). Generate the digital twin again before using the heat results.',
    'q.coverage': 'Drone photos do not cover the {where} part of the site well. Add images covering this zone and generate the twin again.',
    'q.position_unconfirmed': 'Position not confirmed with survey points. Optional: upload ground-control measurements.',
    'q.position_failed': 'The model is not where the survey points are. Process the photos again with the ground control points.',
    'q.heights_failed': 'Some heights do not match the measured ones ({ids}). Check the elevation data and the measurements.',
    'q.heights_offset': 'The surface model is shifted from the measured outlines. Process the photos again with ground control points.',
    'q.camera_failed': 'Camera {cam} places points in the wrong spot. Calibrate this camera again.',
    'q.camera_weak': 'The calibration of camera {cam} is uncertain. Calibrate this camera again.',
    'q.camera_unconfirmed': 'Camera {cam} is calibrated with 4 points only. Optional: run the automatic calibration.',
    'q.materials_unknown': 'Much of the ground has no material ({where} part). Mark these surfaces on the materials map.',
    'q.materials_failed': 'The material map disagrees with the checked points. Correct the materials map.',
    # routes (refusals shown on the page)
    'api.unknown_run': 'Unknown run',
    'api.unknown_file': 'Unknown file',
    'api.unknown_case': 'Unknown synthetic case',
    'api.too_large': 'File too large (20 MB at most).',
    'api.no_site_file': 'This site has no {name}.',
    'api.unreadable': 'The file could not be read: {detail}',
    'api.missing_column': 'a required column or field is missing: {name}',
    'api.b3_no_auto': 'B3 needs a camera with a full (automatic) calibration; 4-point calibrations are not supported yet.',
    'api.b3_no_scene': 'The camera scene of this site is missing (calibrate the camera again).',
    'api.b4_no_session': 'No annotation session for this site yet: start the annotation tool first.',
}


def msg(code: str, **p) -> str:
    return MESSAGES[code].format(**p)
