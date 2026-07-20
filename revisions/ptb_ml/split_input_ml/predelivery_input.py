"""
Build pre-delivery-only versions of the full ICD-code tensor.

Loads the full tensor (phecodes x binned_years x GRIDs) along with its
phecode, grid, and binned-years axes, then keeps only timepoints at or before
delivery (binned_years <= 0). Saves this pre-delivery tensor and its
axes, then repeats after excluding multiple-gestation GRIDs to produce
a singletons-only version. No train/held-out split is performed.
"""

# %%
import os
import numpy as np
import pandas as pd
import pickle




### PATHS
input_data_dir ="/home/abrahama6/Documents/research/latent_topics_ptb/revisions/ptb_ml/split_input_ml/data/full_data"
input_file = os.path.join(input_data_dir, "tensor_preterm_term_all_race_icd9_no_preg_within_5yr.pickle")
grid_axis_file = os.path.join(input_data_dir, "grids_axis_preterm_term_all_race_icd9_no_preg_within_5yr.pickle")
binned_years_axis_file = os.path.join(input_data_dir, "binned_years_axis_preterm_term_all_race_icd9_no_preg_within_5yr.pickle")
phecode_axis_file = os.path.join(input_data_dir, "phecode_axis_preterm_term_all_race_icd9_no_preg_within_5yr.pickle")
MULT_GEST_FILE ="/home/abrahama6/Documents/research/latent_topics_ptb/revisions/mult_gestations/data/gestation_grids.tsv"


out_dir = "/home/abrahama6/Documents/research/latent_topics_ptb/revisions/ptb_ml/split_input_ml/data"



# %% 
### MAIN

# load files
with open(input_file, 'rb') as f:
    tensor_data = pickle.load(f)

with open(grid_axis_file, 'rb') as f:
    grid_axis = pickle.load(f)
    # Note: grid_axis contains patient IDs for the third axis of tensor_data

with open(binned_years_axis_file, 'rb') as f:
    binned_years_axis = pickle.load(f)
    # Note: binned_years_axis contains years relative to delivery for the second axis of tensor_data

with open(phecode_axis_file, 'rb') as f:
    phecode_axis = pickle.load(f)
    # Note: phecode_axis contains phecodes for the first axis of tensor_data


print(tensor_data.shape)
print(len(grid_axis))
print(len(phecode_axis))

# %%
### Keep only timepoints at or before delivery (binned year <= 0)
predelivery_indices = np.where(binned_years_axis <= 0)[0]
tensor_data = tensor_data[:, predelivery_indices, :]
binned_years_axis = binned_years_axis[predelivery_indices]

print(f"Kept pre-delivery timepoints: {binned_years_axis}")
print(tensor_data.shape)

# %%
# Create a dataframe from grid_axis to track tensor indices
grid_df = pd.DataFrame({'GRID': grid_axis})
grid_df['tensor_index'] = grid_df.index

### Save the pre-delivery tensor and grid axis
predelivery_data_dir = os.path.join(out_dir, "predelivery_data")
os.makedirs(predelivery_data_dir, exist_ok=True)

tensor_out = os.path.join(predelivery_data_dir, "tensor.pickle")
grid_out = os.path.join(predelivery_data_dir, "grids_axis.pickle")
binned_years_out = os.path.join(predelivery_data_dir, "binned_years_axis.pickle")
phecode_out = os.path.join(predelivery_data_dir, "phecode_axis.pickle")

print("Saving pre-delivery tensor and grid axis...")

for out_path, obj in [
    (tensor_out, tensor_data),
    (grid_out, grid_axis),
    (binned_years_out, binned_years_axis),
    (phecode_out, phecode_axis),
]:
    if os.path.exists(out_path):
        print(f"Skipping (already exists): {out_path}")
        continue
    with open(out_path, 'wb') as f:
        pickle.dump(obj, f)

print(f"Done! Files saved in: {predelivery_data_dir}")


