import os
from pathlib import Path
import json
import pandas as pd

recording_name = 'S1A1D1'
project_folder = Path.cwd().parent
labels_json_path = os.path.join(project_folder, f'data/SPED/raw/S1/{recording_name}.json')
labels_df_path = os.path.join(project_folder, f'data/SPED/labels_{recording_name}.csv')
frames_dir_path = os.path.join(project_folder, f'data/SPED/raw/C1{recording_name}')

# Step 1: Load JSON file
with open(labels_json_path, "r") as f:
    data = json.load(f)

# Step 2: Collect rows
frames = []
for entry in data:
    frame_num = entry["frame_num"]
    
    # Find index of "CentreOfMass" in point_ids
    if "CentreOfMass" in entry["point_ids"]:
        idx = entry["point_ids"].index("CentreOfMass")
        xyz_tuple = entry["xyz"][idx]
        
        # Add row: frame_num + xyz tuple
        frame_path = os.path.join(frames_dir_path, f"C1{recording_name}_{frame_num:03d}.jpg")
        if os.path.exists(frame_path):
            frames.append((frame_path, *xyz_tuple))

# Step 3: Create DataFrame
df = pd.DataFrame(frames, columns=["frame_path", "x", "y", "z"])

df.to_csv(labels_df_path, header=True, index=False)
print(df)
