import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap


# 1. LOAD SAVED PREDICTIONS + DATA FROM main.py
# ---------------------------------------------------------
print("📥 Loading saved predictions...")

with open("saved_files.txt", "r") as f:
    file_list = [line.strip() for line in f if line.strip()]
if len(file_list) == 0:
    raise RuntimeError("saved_files.txt is empty — nothing to load.")

filename = file_list[-1]   # <<< THIS is the last file in the list
print(f">>> Loading saved file: {filename} ...")
saved = torch.load(filename, map_location="cpu", weights_only=False)
print(">>> File loaded.")

class_logits          = saved["class_logits"]
categorical_features  = saved["categorical_features"]
df_tensor             = saved["df_tensor"]
mask                  = saved["mask"]
target_binary         = saved["target_binary"]
known_mask_binary     = saved["known_mask_binary"]
pred_binary           = saved["pred_binary"]
true_binary           = saved["true_binary"]
particle_names        = saved["particle_names"] 

# 2. REBUILD DATAFRAME EXACTLY LIKE main.py
# ---------------------------------------------------------
df_np = df_tensor.squeeze(0).cpu().numpy()
df = pd.DataFrame(df_np, columns=categorical_features)
df["Particle"] = particle_names

# 3. PREPARE TRUE + PREDICTIONS
# ---------------------------------------------------------
binary_cols = categorical_features
true_binary = df[binary_cols].astype(float).values
binary_probs = pred_binary  # already numpy from main.py
# Align shapes
true_binary = true_binary[:, :binary_probs.shape[1]]


# 4. ERROR METRICS
# ---------------------------------------------------------
print("📊 Computing error metrics...")
binary_error = np.mean(np.abs(true_binary - binary_probs))
print("\n==================== ERROR METRICS ====================")
print(f"Average binary error : {binary_error:.6f}")
print("=======================================================\n")


# 5. BUILD TRUE TABLE COLORS
# ---------------------------------------------------------
print("🎨 Preparing TRUE table...")
cmap_blue   = LinearSegmentedColormap.from_list("blue_map", ["white", "blue"])
cmap_indigo = LinearSegmentedColormap.from_list("indigo_map", ["white", "#4b0082"])
binary_vals = df[binary_cols].astype(float).values
true_color_table = []
for i in range(len(df)):
    row = []
    row_cmap = cmap_blue if i % 2 == 0 else cmap_indigo
    for v in binary_vals[i]:
        row.append(row_cmap(v))
    true_color_table.append(row)
true_color_table = np.array(true_color_table)

# 6. BUILD PREDICTION TABLE COLORS
# ---------------------------------------------------------
print("🎨 Preparing PREDICTION table...")
pred_color_table = []
for i in range(binary_probs.shape[0]):
    row = []
    row_cmap = cmap_blue if i % 2 == 0 else cmap_indigo
    for p in binary_probs[i]:
        row.append(row_cmap(p))
    pred_color_table.append(row)
pred_color_table = np.array(pred_color_table)

# 7. PLOT TRUE + PREDICTION TABLES
# ---------------------------------------------------------
print("🎨 Plotting TRUE + PREDICTION tables...")
fig, axes = plt.subplots(1, 2, figsize=(32, 12))

axes[0].imshow(true_color_table, aspect="auto")
axes[0].set_title("TRUE Particle Table")
axes[0].set_xticks(np.arange(len(binary_cols)))
axes[0].set_xticklabels(list(binary_cols), rotation=45, ha="right")
axes[0].set_yticks(np.arange(len(df)))
axes[0].set_yticklabels(df["Particle"])

axes[1].imshow(pred_color_table, aspect="auto")
axes[1].set_title("PREDICTED Particle Table")
axes[1].set_xticks(np.arange(binary_probs.shape[1]))
axes[1].set_xticklabels(list(binary_cols[:binary_probs.shape[1]]), rotation=45, ha="right")
axes[1].set_yticks(np.arange(len(df)))
axes[1].set_yticklabels(df["Particle"])

plt.tight_layout()
plt.show()
#plt.show(block=True)


print("Donatello is DONE!")