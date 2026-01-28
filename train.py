import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
from io import StringIO

data = """Particle,C+4/3,C+1,C+2/3,C+1/3,C0,C-1/3,C-2/3,C-1,C-4/3,C+1/2,C-1/2,S0,S1/2,S1,S3/2,S2,Sx,lepton,g_boson,scal_boson,baryon,meson,Strong,EM,Weak,G,M_e
u,0,0,1,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,1,1,1,1,4.304
d,0,0,0,0,0,1,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,1,1,1,1,9.198
c,0,0,1,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,1,1,1,1,2485.323
s,0,0,0,0,0,1,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,1,1,1,1,187.868
t,0,0,1,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,1,1,1,1,338551.86
b,0,0,0,0,0,1,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,1,1,1,1,8180.431
e-,0,0,0,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,0,1,1,1,0.978
μ-,0,0,0,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,0,1,1,1,206.86
τ-,0,0,0,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,0,1,1,1,3477.70
νe,0,0,0,0,1,0,0,0,0,0,0,0,1,0,0,0,0,1,0,0,0,0,0,0,1,1,NaN
νμ,0,0,0,0,1,0,0,0,0,0,0,0,1,0,0,0,0,1,0,0,0,0,0,0,1,1,NaN
ντ,0,0,0,0,1,0,0,0,0,0,0,0,1,0,0,0,0,1,0,0,0,0,0,0,1,1,NaN
γ,0,0,0,0,1,0,0,0,0,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1,0,1,0.0
g,0,0,0,0,1,0,0,0,0,0,0,0,0,1,0,0,0,0,1,0,0,0,1,0,0,1,0.0
W+,0,1,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,1,0,0,0,0,1,1,1,157273.0
W-,0,0,0,0,0,0,0,1,0,0,0,0,1,0,0,0,0,0,1,0,0,0,0,1,1,1,157273.0
Z0,0,0,0,0,1,0,0,0,0,0,0,0,1,0,0,0,0,0,1,0,0,0,0,1,1,1,178450.0
H0,0,0,0,0,1,0,0,0,0,0,0,1,0,0,0,0,0,0,0,1,0,0,0,1,1,1,244236.0
p,0,1,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,1,0,1,1,1,1,1836.0
n,0,0,0,0,1,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,1,0,1,0,1,1,1839.0
π+,0,1,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,1,1,1,1,1,273.3
π-,0,0,0,0,0,0,0,1,0,0,0,1,0,0,0,0,0,0,0,0,0,1,1,1,1,1,273.3
π0,0,0,0,0,1,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,1,1,0,1,1,264.2
K+,0,1,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,1,1,1,1,1,966.1
K-,0,0,0,0,0,0,0,1,0,0,0,1,0,0,0,0,0,0,0,0,0,1,1,1,1,1,966.1
K0,0,0,0,0,1,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,1,1,0,1,1,974.0
anti-K0,0,0,0,0,1,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,1,1,0,1,1,974.0
DM,NaN,NaN,NaN,NaN,1,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,0,0,NaN,1,NaN
"""


# ----------------------------------------------------------------------
# Data prep
# ----------------------------------------------------------------------
df = pd.read_csv(StringIO(data))
Qnrs = df.columns.tolist()
categorical_features = Qnrs[1:-1]

all_columns = ["Particle"] + categorical_features
df = df[all_columns]

all_features = categorical_features
mask = torch.tensor(df[all_features].isna().to_numpy(), dtype=torch.bool)

df = df.replace("NaN", np.nan).fillna(-1)
df[categorical_features] = df[categorical_features].astype(int)

df_tensor = torch.tensor(df[all_features].to_numpy(), dtype=torch.float32).unsqueeze(0)
mask = mask.unsqueeze(0)

target_binary = df_tensor[:, :, :len(categorical_features)]
known_mask_binary = (~mask[:, :, :len(categorical_features)]).float()

# ----------------------------------------------------------------------
# Encoder
# ----------------------------------------------------------------------
class ParticleEncoder(nn.Module):
    def __init__(self, binary_features, d_model):
        super().__init__()
        self.binary_features = binary_features
        self.d_model = d_model
        self.F = len(binary_features)

        self.proj = nn.Linear(self.F, d_model)
        self.mask_embedding = nn.Parameter(torch.randn(d_model))
        self.layernorm = nn.LayerNorm(d_model)

    def forward(self, df_tensor, mask):
        x = torch.where(mask, torch.zeros_like(df_tensor), df_tensor)
        reps = self.proj(x)
        particle_missing = mask.any(dim=-1).unsqueeze(-1)
        reps = torch.where(particle_missing, self.mask_embedding, reps)
        return self.layernorm(reps)


# ----------------------------------------------------------------------
# Transformer Model
# ----------------------------------------------------------------------
class ParticleTransformerWithTraining(nn.Module):
    def __init__(self, binary_features, d_model=64, nhead=16, num_layers=1,
                 lambda_l1=1e-4, lambda_l0=1e-4, lambda_soft=1e-4,
                 tau=1e-6, eps=1e-6):
        super().__init__()
        self.lambda_l1 = lambda_l1
        self.lambda_l0 = lambda_l0
        self.lambda_soft = lambda_soft
        self.tau = tau
        self.eps = eps
        self.binary_features = binary_features

        self.encoder = ParticleEncoder(binary_features, d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.class_head = nn.Linear(d_model, len(binary_features))

    def forward(self, df_tensor, mask):
        x = self.encoder(df_tensor, mask)

        # COLLECT ALL LAYERS (this is the only modification)
        intermediate_layers = [x]  # layer 0 = encoder input

        for layer in self.transformer.layers:
            x = layer(x)
            intermediate_layers.append(x)

        return self.class_head(x), intermediate_layers
    def compute_loss(self, class_logits, target_binary, known_mask_binary):
        bce = F.binary_cross_entropy_with_logits(
            class_logits, target_binary, reduction="none"
        ) * known_mask_binary
        bce_loss = bce.sum() / (known_mask_binary.sum() + 1e-8)

        probs = torch.sigmoid(class_logits)

        l1_binT = (target_binary.abs() * known_mask_binary).sum()
        l1_bin = (probs.abs() * known_mask_binary).sum()
        l1_error = (l1_bin - l1_binT) / (l1_binT + 1e-8)

        tau = 0.2
        l0_target = (target_binary.abs() * known_mask_binary).sum()
        l0_pred = ((probs.abs() > tau).float() * known_mask_binary).sum()
        l0_error = (l0_pred - l0_target).abs() / (l0_target + 1e-8)

        soft_bin = (probs**2 / (probs**2 + self.eps)) * known_mask_binary
        soft_pred = soft_bin.sum()
        soft_binT = (target_binary.abs() * known_mask_binary).sum()
        soft_error = (soft_pred - soft_binT) / (soft_binT + 1e-8)

        total_loss = (
            bce_loss
            + self.lambda_l1 * l1_error
            + self.lambda_l0 * l0_error
            + self.lambda_soft * soft_error
        )

        return total_loss, bce_loss, l1_error.abs(), l0_error, soft_error.abs()


# ----------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------
def train_model(model, df_tensor, mask, target_binary, known_mask_binary,
                optimizer, num_epochs=20):
    print('I am in TRAIN')
    for epoch in range(num_epochs):
        class_logits, _ = model(df_tensor, mask)
        total_loss, recon_loss, l1_error, l0_error, soft_error = model.compute_loss(
            class_logits, target_binary, known_mask_binary
        )
        optimizer.zero_grad()
        recon_loss.backward()
        optimizer.step()

        if (epoch + 1) % 50 == 0:
            print(
                f"\rEpoch {epoch+1:03d} | "
                f"Total: {total_loss.item():.6f} | "
                f"Recon: {recon_loss.item():.6f} | "
                f"L1: {l1_error.item():.6f} | "
                f"L0: {l0_error.item():.6f} | "
                f"Soft: {soft_error.item():.6f}",
            )
    print()


model = ParticleTransformerWithTraining(
    binary_features=categorical_features,
    d_model=128*4,
    nhead=16,
    num_layers=5,
    lambda_l1=0.20,
    lambda_l0=0.1,
    lambda_soft=0.1,
    tau=0,
    eps=0.1
)

optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
train_model(model, df_tensor, mask, target_binary, known_mask_binary, optimizer, num_epochs=350)

# ----------------------------------------------------------------------
# Evaluation
# ----------------------------------------------------------------------
class_logits, intermediate_layers = model(df_tensor, mask)

pred_binary = torch.sigmoid(class_logits)[0].detach().cpu().numpy()
F = pred_binary.shape[1]
true_binary = df_tensor[0, :, :F].cpu().numpy()
bin_error = np.abs(pred_binary - true_binary)
avg_binary_error = bin_error.mean()
print("Binary error:", avg_binary_error)

# ----------------------------------------------------------------------
# FINAL SAVING BLOCK — MATCHES GROUPING PROGRAM FORMAT EXACTLY
# ----------------------------------------------------------------------
"""
d_model = model.encoder.d_model
particle_names = df["Particle"].tolist()

def build_grouping_dict(layer_tensor):
    return {
        "categorical_features": categorical_features,
        "df_tensor": df_tensor.detach().cpu(),
        "mask": mask.detach().cpu(),
        "target_binary": target_binary.detach().cpu(),
        "known_mask_binary": known_mask_binary.detach().cpu(),
        "class_logits": class_logits.detach().cpu(),
        "pred_binary": pred_binary,
        "true_binary": true_binary,
        "model_state_dict": model.state_dict(),   # REQUIRED by grouping program
        "particle_names": particle_names,
        "layer_output": layer_tensor.detach().cpu(),  # REQUIRED by grouping program
    }

# Save each layer separately
for i, layer_tensor in enumerate(intermediate_layers):
    filename = f"layer{i}_output_d{d_model}.pt"
    torch.save(build_grouping_dict(layer_tensor), filename)
    print(f"Saved: {filename}")
"""
d_model = model.encoder.d_model
particle_names = df["Particle"].tolist()

def build_grouping_dict(layer_tensor):
    return {
        "categorical_features": categorical_features,
        "df_tensor": df_tensor.detach().cpu(),
        "mask": mask.detach().cpu(),
        "target_binary": target_binary.detach().cpu(),
        "known_mask_binary": known_mask_binary.detach().cpu(),
        "class_logits": class_logits.detach().cpu(),
        "pred_binary": pred_binary,
        "true_binary": true_binary,
        "model_state_dict": model.state_dict(),   # REQUIRED by grouping program
        "particle_names": particle_names,
        "layer_output": layer_tensor.detach().cpu(),  # REQUIRED by grouping program
    }

# >>> ADDED: list to collect filenames <<<
saved_filenames = []   # >>> ADDED <<<

# Save each layer separately
for i, layer_tensor in enumerate(intermediate_layers):
    filename = f"layer{i}_output_d{d_model}.pt"
    torch.save(build_grouping_dict(layer_tensor), filename)
    print(f"Saved: {filename}")
    saved_filenames.append(filename)   # >>> ADDED <<<

# >>> ADDED: FINAL SAVE FOR EVAL.PY <<<
final_output = {
    "categorical_features": categorical_features,
    "df_tensor": df_tensor.detach().cpu(),
    "mask": mask.detach().cpu(),
    "target_binary": target_binary.detach().cpu(),
    "known_mask_binary": known_mask_binary.detach().cpu(),
    "class_logits": class_logits.detach().cpu(),
    "pred_binary": pred_binary,
    "true_binary": true_binary,
    "particle_names": particle_names,
    "model_state_dict": model.state_dict()
}

final_filename = "particle_model_output.pt"   # >>> ADDED <<<
torch.save(final_output, final_filename)      # >>> ADDED <<<
print(f"Saved FINAL model output: {final_filename}")   # >>> ADDED <<<
saved_filenames.append(final_filename)        # >>> ADDED <<<

# >>> ADDED: write all filenames to a text document <<<
with open("saved_files.txt", "w") as f:      # >>> ADDED <<<
    for name in saved_filenames:             # >>> ADDED <<<
        f.write(name + "\n")                 # >>> ADDED <<<

print(">>> Saved file list to saved_files.txt")   # >>> ADDED <<<
