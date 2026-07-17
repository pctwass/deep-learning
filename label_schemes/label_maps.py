binary_movement_map = {
    0: 'no movement',
    1: 'movement'
}

label_map_lateral_2classes = {
    0: 'right',
    1: 'left'
}

label_map_jaw_rest = {
    0: 'rest',
    1: 'jaw'
}

label_map_selecteer_rest = {
    0: 'rest',
    1: 'selecteer'
}

follow_task_map = {
    0: 'no movement',
    1: 'movement'
}

label_map_index = {
    'limb_rest': binary_movement_map,
    'lateral_2classes': label_map_lateral_2classes,
    'jaw_rest': label_map_jaw_rest,
    'selecteer_rest': label_map_selecteer_rest,
    'velocity_movement': binary_movement_map,
    'follow': follow_task_map,
}