# -- one-hot possitional encoding maps --
label_encoding_possitions_lateral_3classes = {
    0 : 'right',
    1 : 'left'
}

label_encoding_possitions_lateral_4classes = {
    0 : 'right',
    1 : 'left',
    2 : 'non-limb'
}

# -- extended multiclass encoding maps --
extended_label_map_lateral_3classes_pure = {
    0: 'no movement',
    1: 'right limb',
    2: 'left limb',
    3: 'both limbs',
}

extended_label_map_lateral_3classes_mixed = {
    0: 'no limb',
    1: 'right limb',
    2: 'left limb',
    3: 'both limbs',
}

extended_label_map_lateral_4classes = {
    0: 'no movement',
    1: 'right limb',
    2: 'left limb',
    3: 'both limbs',
    4: 'non-limb',
    5: 'right limb + non-limb',
    6: 'left limb + non-limb',
    7: 'both limbs + non-limb',
}