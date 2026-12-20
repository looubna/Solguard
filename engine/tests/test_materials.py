

def test_solweig_classes_give_each_common_material_its_own_values():
    from heatsim.materials import solweig_classes
    t = solweig_classes({'concrete': 20, 'asphalt': 7, 'metal': 3, 'roofing': 25, 'grass': 20, 'soil': 5, 'unknown': 10})
    by, cl = t['byMaterial'], t['classes']
    assert set(cl) <= {'1', '2', '5', '6', '7'}                                        # SOLWEIG refuses 3 and 4 (tree classes)
    assert len({by['1'], by['2'], by['6'], by['3']}) == 4                              # concrete, grass, soil, asphalt apart
    assert by['10'] == by['3'] and by['7'] == by['6'] and by['5'] == by['12'] == '2' or by['5'] == 2
    metal_code = str(by['4'])                                                          # 5th material: shares the closest code
    assert 'metal' in cl[metal_code]['materials']
    assert cl[str(by['1'])]['albedo'] == 0.20 and cl[str(by['2'])]['Tstart'] == -9.78  # concrete and asphalt keep own values
    only_metal = solweig_classes({'metal': 30, 'concrete': 10, 'roofing': 40})
    m = only_metal['classes'][str(only_metal['byMaterial']['4'])]
    assert m['albedo'] == 0.55 and m['emissivity'] == 0.30                            # a common material keeps its values
