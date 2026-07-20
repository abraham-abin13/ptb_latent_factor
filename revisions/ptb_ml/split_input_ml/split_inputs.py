



import os
import pandas as pd
import pickle
from sklearn.model_selection import train_test_split





### PATHS 
input_data_dir ="/home/abrahama6/Documents/research/latent_topics_ptb/revisions/ptb_ml/split_input_ml/data/full_data"
input_file = os.path.join(input_data_dir, "tensor_preterm_term_all_race_icd9_no_preg_within_5yr.pickle")
grid_axis_file = os.path.join(input_data_dir, "grids_axis_preterm_term_all_race_icd9_no_preg_within_5yr.pickle")
delivery_file = "/home/abrahama6/Documents/research/latent_topics_ptb/revisions/ptb_ml/eval_ml/est_delivery_date_at_least_one_icd_cpt_ega.tsv"
MULT_GEST_FILE ="/home/abrahama6/Documents/research/latent_topics_ptb/revisions/mult_gestations/data/gestation_grids.tsv"


out_dir = "/home/abrahama6/Documents/research/latent_topics_ptb/revisions/ptb_ml/split_input_ml/data"




### MAIN 

# load files 
with open(input_file, 'rb') as f:
    tensor_data = pickle.load(f)

with open(grid_axis_file, 'rb') as f:
    grid_axis = pickle.load(f)
    # Note: grid_axis contains patient IDs for the third axis of tensor_data


print(tensor_data.shape)
print(len(grid_axis))


### Load and merge delivery label
delivery_df = pd.read_csv(delivery_file, sep="\t")

# Use 'consensus_delivery' column to sort and then keep the earliest delivery per 'GRID'
delivery_df['consensus_delivery'] = pd.to_datetime(delivery_df['consensus_delivery'])
delivery_df = delivery_df.sort_values('consensus_delivery').drop_duplicates(subset=['GRID'], keep='first')

# Create a dataframe from grid_axis and map consensus_label
grid_df = pd.DataFrame({'GRID': grid_axis})
grid_df['tensor_index'] = grid_df.index
grid_df = pd.merge(grid_df, delivery_df[['GRID', 'consensus_label']], on='GRID', how='left')

# Convert consensus label to 'preterm' or 'not-preterm'
grid_df['consensus_label'] = grid_df['consensus_label'].apply(lambda x: 'preterm' if x == 'preterm' else 'not-preterm')

# Split into 90% train and 10% test, stratified by consensus_label
train_df, test_df = train_test_split(grid_df, test_size=0.10, stratify=grid_df['consensus_label'], random_state=42)

# Combine train and test into a single dataframe with a split label
train_df = train_df.copy()
train_df['split_group'] = 'train'

test_df = test_df.copy()
test_df['split_group'] = 'held_out'

combined_df = pd.concat([train_df, test_df], ignore_index=True)

### Split the tensor based on train and holdout 
train_indices = train_df['tensor_index'].values
held_out_indices = test_df['tensor_index'].values

# Since GRID corresponds to the third axis (index = 2)
# We can extract the corresponding slices along that axis
train_tensor = tensor_data[:, :, train_indices]
held_out_tensor = tensor_data[:, :, held_out_indices]

train_grid_axis = train_df['GRID'].values.tolist()
held_out_grid_axis = test_df['GRID'].values.tolist()

### Save the train and held-out tensors and grids
split_data_dir = os.path.join(out_dir, "split_data")
os.makedirs(split_data_dir, exist_ok=True)

train_tensor_out = os.path.join(split_data_dir, "train_tensor.pickle")
held_out_tensor_out = os.path.join(split_data_dir, "held_out_tensor.pickle")
train_grid_out = os.path.join(split_data_dir, "train_grids_axis.pickle")
held_out_grid_out = os.path.join(split_data_dir, "held_out_grids_axis.pickle")

print("Saving train and held-out tensors and grid axes...")

for out_path, obj in [
    (train_tensor_out, train_tensor),
    (held_out_tensor_out, held_out_tensor),
    (train_grid_out, train_grid_axis),
    (held_out_grid_out, held_out_grid_axis),
]:
    if os.path.exists(out_path):
        print(f"Skipping (already exists): {out_path}")
        continue
    with open(out_path, 'wb') as f:
        pickle.dump(obj, f)

print(f"Done! Files saved in: {split_data_dir}")


### -------------------------------------------------------------
### Repeat the split, excluding multiple gestation GRIDs
### -------------------------------------------------------------

print("Creating a second train/held-out split that excludes multiple gestation GRIDs...")

# Load mult gestation labels and identify GRIDs to exclude
mult_gest_df = pd.read_csv(MULT_GEST_FILE, sep="\t")
multiple_gest_grids = set(mult_gest_df.loc[mult_gest_df['gestation'] == 'multiple', 'GRID'])

# Filter out multiple gestation GRIDs before splitting
grid_df_no_mult = grid_df[~grid_df['GRID'].isin(multiple_gest_grids)].copy()

print(f"Excluded {grid_df['GRID'].isin(multiple_gest_grids).sum()} multiple gestation GRIDs "
      f"({len(grid_df)} -> {len(grid_df_no_mult)})")

# Split into 90% train and 10% test, stratified by consensus_label
train_df_no_mult, test_df_no_mult = train_test_split(
    grid_df_no_mult, test_size=0.10, stratify=grid_df_no_mult['consensus_label'], random_state=42
)

# Combine train and test into a single dataframe with a split label
train_df_no_mult = train_df_no_mult.copy()
train_df_no_mult['split_group'] = 'train'

test_df_no_mult = test_df_no_mult.copy()
test_df_no_mult['split_group'] = 'held_out'

combined_df_no_mult = pd.concat([train_df_no_mult, test_df_no_mult], ignore_index=True)

### Split the tensor based on train and holdout
train_indices_no_mult = train_df_no_mult['tensor_index'].values
held_out_indices_no_mult = test_df_no_mult['tensor_index'].values

# Since GRID corresponds to the third axis (index = 2)
# We can extract the corresponding slices along that axis
train_tensor_no_mult = tensor_data[:, :, train_indices_no_mult]
held_out_tensor_no_mult = tensor_data[:, :, held_out_indices_no_mult]

train_grid_axis_no_mult = train_df_no_mult['GRID'].values.tolist()
held_out_grid_axis_no_mult = test_df_no_mult['GRID'].values.tolist()

### Save the train and held-out tensors and grids (multiple gestations excluded)
out_dir_no_mult_gest = os.path.join(out_dir, "singletons_split_data")
os.makedirs(out_dir_no_mult_gest, exist_ok=True)

train_tensor_out_no_mult = os.path.join(out_dir_no_mult_gest, "train_tensor.pickle")
held_out_tensor_out_no_mult = os.path.join(out_dir_no_mult_gest, "held_out_tensor.pickle")
train_grid_out_no_mult = os.path.join(out_dir_no_mult_gest, "train_grids_axis.pickle")
held_out_grid_out_no_mult = os.path.join(out_dir_no_mult_gest, "held_out_grids_axis.pickle")

print("Saving train and held-out tensors and grid axes (multiple gestations excluded)...")

for out_path, obj in [
    (train_tensor_out_no_mult, train_tensor_no_mult),
    (held_out_tensor_out_no_mult, held_out_tensor_no_mult),
    (train_grid_out_no_mult, train_grid_axis_no_mult),
    (held_out_grid_out_no_mult, held_out_grid_axis_no_mult),
]:
    if os.path.exists(out_path):
        print(f"Skipping (already exists): {out_path}")
        continue
    with open(out_path, 'wb') as f:
        pickle.dump(obj, f)

print(f"Done! Files saved in: {out_dir_no_mult_gest}")

