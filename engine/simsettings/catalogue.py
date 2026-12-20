"""Every SOLWEIG choice Agent 5 handles: the UMEP SOLWEIG dialog (UMEP for processing 3.0, solweig_algorithm.py) plus the
pre-processing choices around it (cell size, margin, wall limit, sky view factor), in the order of the UMEP tutorial
"UMEP 2: Outdoor Thermal Comfort Modelling – Introducing SOLWEIG for QGIS" (input data, sky view factor, walls,
weather, points of interest).

`how` says who may set the value:
  fixed  a property of the person or the model's standard method; never tuned to make a site fit
  rule   chosen from facts about the site with a published rule
  fit    a default checked against field measurements (V1–V3) and changed only if it wins on held-out data
  site   checked against this site's own measurements when the station has them
"""

# key: (group, plain name, unit, UMEP default, how, plain meaning)
SETTINGS = {
    # model grid
    'CELL': ('grid', 'Map square size', 'm', 1.0, 'rule', 'Size of one map square. Smaller shows narrow shade; larger runs faster.'),
    'MARGIN': ('grid', 'Area modelled around the site', 'm', 40.0, 'rule',
               'Buildings outside the site still cast shade onto it, so they are modelled too.'),
    'WALL_LIMIT': ('grid', 'Smallest wall', 'm', 1.0, 'rule', 'Anything at least this tall counts as a wall that shades and heats.'),
    # trees
    'TRANS_VEG': ('trees', 'Sun through tree crowns', '%', 3, 'rule', 'Share of sunlight that passes through leaves.'),
    'CONIFER_TREES': ('trees', 'Trees keep their leaves all year', '', False, 'rule', 'Evergreen trees shade all year; deciduous ones lose their leaves.'),
    'LEAF_START': ('trees', 'First day with leaves', 'day of year', 97, 'rule', 'For trees that lose their leaves.'),
    'LEAF_END': ('trees', 'Last day with leaves', 'day of year', 300, 'rule', 'For trees that lose their leaves.'),
    'INPUT_THEIGHT': ('trees', 'Trunk height', '% of tree height', 25.0, 'rule', 'Open space under the crown where the sun reaches.'),
    # surfaces
    'LANDCOVER': ('surfaces', 'Ground by material', '', True, 'fit',
                  'Each ground material (asphalt, soil, grass…) gets its own reflection and heating, from the material map.'),
    'ALBEDO_GROUND': ('surfaces', 'Ground reflection', '0–1', 0.15, 'fit', 'Share of sunlight the ground reflects (when one value is used for all ground).'),
    'EMIS_GROUND': ('surfaces', 'Ground heat glow', '0–1', 0.95, 'fit', 'How well the ground gives off its heat (when one value is used for all ground).'),
    'ALBEDO_WALLS': ('surfaces', 'Wall reflection', '0–1', 0.20, 'fit', 'Share of sunlight walls reflect.'),
    'EMIS_WALLS': ('surfaces', 'Wall heat glow', '0–1', 0.90, 'fit', 'How well walls give off their heat.'),
    'WALL_SCHEME': ('surfaces', 'Wall temperature model', '', False, 'fixed',
                    'Models each wall\'s temperature from its material (brick, concrete, wood). Needs a 3D wall survey; not used yet.'),
    # sky and sun
    'ANISO': ('sky', 'Uneven sky', '', True, 'fixed', 'The sky is brighter near the sun and the horizon; on is the more accurate method.'),
    'ONLYGLOBAL': ('sky', 'Split sunlight into direct and scattered', '', True, 'rule',
                   'Estimated from total sunlight unless the station measures both parts.'),
    'UTC': ('sky', 'Time zone', 'h', 0, 'rule', 'Puts the sun in the right place for each hour.'),
    # the person
    'POSTURE': ('person', 'Posture', '', 0, 'fixed', 'Standing (workers on site).'),
    'CYL': ('person', 'Body shape', '', True, 'fixed', 'A standing person as a cylinder, which matches measurements better than a box.'),
    'ABS_S': ('person', 'Body: sunlight absorbed', '0–1', 0.70, 'fixed', 'Standard for a clothed person.'),
    'ABS_L': ('person', 'Body: heat absorbed', '0–1', 0.95, 'fixed', 'Standard for skin and clothing.'),
    # comfort at points (PET, UTCI)
    'POIS': ('points', 'Comfort at points', '', 0, 'rule', 'Rest areas, the weather station and work areas get PET and UTCI.'),
    'ACTIVITY': ('points', 'Effort', 'W', 80, 'rule', 'How hard the body works (from Agent 1 when cameras see the crew).'),
    'CLO': ('points', 'Clothing', 'clo', 0.9, 'rule', 'Insulation of the clothes worn.'),
    'AGE': ('points', 'Age', 'years', 35, 'rule', 'From the worker register.'),
    'WEIGHT': ('points', 'Weight', 'kg', 75, 'rule', 'From the worker register.'),
    'HEIGHT': ('points', 'Height', 'cm', 180, 'rule', 'From the worker register.'),
    'SENSOR_HEIGHT': ('points', 'Wind sensor height', 'm', 10, 'rule', 'Wind is weaker near the ground; this corrects it to body height.'),
}

GROUPS = {'grid': 'Model grid', 'trees': 'Trees', 'surfaces': 'Surfaces', 'sky': 'Sky and sun', 'person': 'The person', 'points': 'Comfort at points'}

# where a rule or value comes from (shown behind the (i))
SOURCES = {
    'umep': 'UMEP SOLWEIG default (Lindberg et al. 2008; 2016; UMEP manual)',
    'konarska': 'Konarska et al. 2014, transmissivity of tree crowns (UMEP default 3 %)',
    'aniso': 'Wallenberg et al. 2019: anisotropic sky improves Tmrt in SOLWEIG',
    'holmer': 'Holmer et al. 2015: a standing person is better described as a cylinder',
    'iso7726': 'ISO 7726 / Kim & Ham 2024 Eq. 2-3: body absorption 0.70 sunlight, 0.97 heat',
    'iso9920': 'ISO 9920: work clothes about 0.6–1.0 clo',
    'shadow': 'Sun geometry: a shadow is height ÷ tan(sun height) long; at 15° sun height that is 3.7 × the height',
    'kimham': 'Kim & Ham 2024: SOLWEIG with UMEP defaults on a construction site',
    'met': 'UMEP manual: estimate direct and diffuse from global radiation only when they were not measured',
    'site': 'This site: drone survey, material map, weather and worker register',
    'fit': 'Fitted on field measurements V1–V3 (leave-one-dataset-out)',
}

# Physical range of each value the agent may set (anything outside is refused), and which ones a sandbox trial can test:
# a trial re-runs SOLWEIG on the saved site model, so settings that change the model itself (grid, margin, walls, sky
# view factor) can only be proposed with reasons, not trialled.
RANGES = {
    'CELL': (0.5, 2.0), 'MARGIN': (10, 200), 'WALL_LIMIT': (0.5, 3.0), 'TRANS_VEG': (0, 50), 'LEAF_START': (1, 366), 'LEAF_END': (1, 366),
    'CONIFER_TREES': (0, 1), 'INPUT_THEIGHT': (5, 90), 'LANDCOVER': (0, 1), 'ALBEDO_GROUND': (0.05, 0.6), 'EMIS_GROUND': (0.8, 1.0),
    'ALBEDO_WALLS': (0.05, 0.6), 'EMIS_WALLS': (0.8, 1.0), 'ONLYGLOBAL': (0, 1), 'ACTIVITY': (80, 600), 'CLO': (0.3, 1.5),
    'SENSOR_HEIGHT': (1, 20),
}
TRIALABLE = ('LEAF_START', 'LEAF_END', 'CONIFER_TREES', 'INPUT_THEIGHT', 'LANDCOVER', 'ALBEDO_GROUND', 'EMIS_GROUND',
             'ALBEDO_WALLS', 'EMIS_WALLS', 'ONLYGLOBAL')
BOOLEAN = ('CONIFER_TREES', 'LANDCOVER', 'ONLYGLOBAL')
