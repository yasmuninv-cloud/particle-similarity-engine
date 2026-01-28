
import torch
import numpy as np
from sklearn.cluster import KMeans
import torch.serialization
from sklearn.metrics import calinski_harabasz_score
import pandas as pd
from sklearn.metrics import silhouette_score

print(">>> Starting program...")

torch.serialization.add_safe_globals([np.core.multiarray._reconstruct])

# ---------------------------------------------------------
# 1. Read saved_files.txt and collect layer files
# ---------------------------------------------------------
print(">>> Reading saved_files.txt ...")

with open("saved_files.txt", "r") as f:
    file_list = [line.strip() for line in f if line.strip()]

layer_files = [fn for fn in file_list if fn.startswith("layer")]
if len(layer_files) == 0:
    raise RuntimeError("No layer files found in saved_files.txt (expected filenames starting with 'layer').")

print(">>> Found layer files:")
for fn in layer_files:
    print("   ", fn)

# ---------------------------------------------------------
# Helper: cluster a single layer with best k (Calinski–Harabasz)
# ---------------------------------------------------------
def cluster_layer(embeddings, k_min=2, k_max=10, random_state=0):
    emb_norm = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
    best_k, best_model, best_score = None, None, -1
    for k in range(k_min, k_max + 1):
        model = KMeans(n_clusters=k, n_init='auto', random_state=random_state)
        labels = model.fit_predict(emb_norm)
        #score = calinski_harabasz_score(emb_norm, labels)
        score = silhouette_score(emb_norm, labels)# - 0.02 * k
        if score > best_score:
            best_k, best_model, best_score = k, model, score
    return best_k, best_model.labels_

all_layer_groups = {}   # layer_name -> {group_idx: [particle names]}
layer_order = []        # preserve order of layers

for filename in layer_files:
    print(f"\n>>> Loading layer file: {filename} ...")
    saved = torch.load(filename, map_location="cpu", weights_only=False)
    print(">>> File loaded.")
    # Extract what we need
    layer_output = saved["layer_output"]          # (1, N, D)
    particle_names = saved["particle_names"]      # list of N names

    # FIX: remove batch dimension
    emb = layer_output.squeeze(0).cpu().numpy()   # now (N, D)
    print(">>> Embeddings shape:", emb.shape)

    # Cluster this layer
    print(">>> Running KMeans with CH-based k selection...")
    best_k, labels = cluster_layer(emb, k_min=2, k_max=15, random_state=0)
    print(f">>> Best k for {filename}: {best_k}")
    # Build groups: label -> list of particle names
    groups = {}
    for label, name in zip(labels, particle_names):
        groups.setdefault(label, []).append(name)
    # Sort groups by label index
    sorted_groups = {g: groups[g] for g in sorted(groups.keys())}

    # Store
    layer_name = filename.replace(".pt", "")
    all_layer_groups[layer_name] = sorted_groups
    layer_order.append(layer_name)

# ---------------------------------------------------------
# 3. Build a DataFrame: rows = group index, cols = layers
# ---------------------------------------------------------
print("\n>>> Building comparison table...")

max_groups = max(len(gdict) for gdict in all_layer_groups.values())

data = {}
for layer_name in layer_order:
    groups = all_layer_groups[layer_name]
    col_values = []
    for g_idx in range(max_groups):
        if g_idx in groups:
            particles = ", ".join(groups[g_idx])
        else:
            particles = ""
        col_values.append(particles)
    data[layer_name] = col_values

df = pd.DataFrame(data)
df.index.name = "Group index"

# ---------------------------------------------------------
# 4. Display the table nicely
# ---------------------------------------------------------
print("\n==================== LAYER-WISE PARTICLE GROUPS ====================\n")
try:
    from IPython.display import display
    display(df)
except ImportError:
    print(df.to_string())

print("\n>>> Done. Group comparison table generated.")
