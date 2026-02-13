import os
import math
import numpy as np
import pandas as pd
from pynwb import read_nwb
from dandi.dandiapi import DandiAPIClient


download_data = False
subject = '01'
session = '7'

asset_dir = f'sub-{subject}'
asset_file = f'sub-{subject}_ses-{session}_behavior+ecephys.nwb'
download_path = '/home/peter/Scripts/deep-learning/data/AJILE12'

label_start_idx = 920832 # If None, infer from data
target_bodypart = 'R_Wrist'
target_electrodes = [
    2,3,4,5,6,7,
    9,10,11,12,13,14,
    25,26,27,28,29,30,
    33,34,35,37,38,39   # 36 is a bad channel
]


def first_non_nan_entry(outer_list): 
    for i, sub in enumerate(outer_list): 
        if np.any(~np.isnan(sub)): 
            return i, sub 
    return None, None


if download_data:
    client = DandiAPIClient()
    dandiset = client.get_dandiset("000055", "draft")

    if asset_file is not None:
        asset_path = os.path.join(asset_dir, asset_file)
        print(f"downloading assset {asset_path}..")
        dandiset.get_asset_by_path(asset_path)
    else:
        print(f"downloading assets {asset_dir}..")
        dandiset.download_directory(asset_dir, download_path)

print("reading nwb file..")
data_path = os.path.join(download_path, asset_file)
nwbfile = read_nwb(data_path)
electrode_info = nwbfile.electrodes

print("loading ECoG data (this might take some time)..")
ECoG = nwbfile.acquisition['ElectricalSeries']
ECoG_data = ECoG.data
# ECoG_data = ECoG_data[label_start_idx:label_start_idx+1000]
ECoG_data = pd.DataFrame(ECoG_data[()])

ECoG_count = len(ECoG_data)
ECoG_rate = ECoG.fields['rate']
ECoG_duration_s = ECoG_count / ECoG_rate

target_electrodes = [electorde_idx for electorde_idx in target_electrodes if electrode_info['good'][electorde_idx]]
ECoG_data = ECoG_data.iloc[:, target_electrodes]

print("loading positional data..")
labels = nwbfile.processing['behavior']['Position'][target_bodypart] 
labels_data = labels.data 
# labels_data = labels_data[label_start_idx:label_start_idx+250]

if label_start_idx is None:
    label_start_idx, start_pos = first_non_nan_entry(labels_data)
    print(f"First positioal label found at index {label_start_idx}")
labels_data = labels_data[label_start_idx:]

labels_count = len(labels_data)
labels_rate = labels.fields['rate']
labels_duration_s = labels_count / labels_rate

duration_diff = abs(ECoG_duration_s - labels_duration_s)

print("merging EcoG and labels")
if ECoG_duration_s > labels_duration_s:
    trailing_measurement_count = duration_diff * ECoG_rate
    ECoG_data = ECoG_data[math.ceil(trailing_measurement_count):]
else:
    trailing_measurement_count = duration_diff * labels_rate
    labels_data = labels_data[math.ceil(trailing_measurement_count):]

label_per_ECoG_datapoint = ECoG_rate / labels_rate
positions_x = [labels_data[int(i/(label_per_ECoG_datapoint))][0] for i in range(len(ECoG_data))]
positions_y = [labels_data[int(i/(label_per_ECoG_datapoint))][1] for i in range(len(ECoG_data))]

print("saving data as csv..")
ECoG_data['x'] = positions_x
ECoG_data['y'] = positions_y
ECoG_data.to_csv(os.path.join(download_path, f'subject-{subject}_session-{session}.csv'), index=0)

print("done!")
# test_df = pd.read_csv(os.path.join(download_path, f'subject-{subject}_session-{session}.csv'), index_col=None, header=0)