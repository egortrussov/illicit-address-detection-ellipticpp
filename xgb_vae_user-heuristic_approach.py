
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_score, recall_score, accuracy_score, confusion_matrix
from xgboost import XGBClassifier
import warnings
warnings.filterwarnings('ignore')

# ------------------------------
# 1. Paths (adjust to your corrected dataset location)
# ------------------------------
TRAIN_PATH = "../dataset/custom/train_test_split/wallets_features_agg__train.csv"
TEST_PATH  = "../dataset/custom/train_test_split/wallets_features_agg__test.csv"
USER_TRAIN_PATH = "../dataset/custom/train_test_split/users_features__train.csv"
USER_TEST_PATH  = "../dataset/custom/train_test_split/users_features__test.csv"
ADDR_USER_PATH  = "../dataset/custom/train_test_split/AddrUser.csv"   # mapping address -> userId

# ------------------------------
# 2. Load and merge features (wallets + users + exchange flag)
# ------------------------------
def load_merged_data(train_path, test_path, user_train_path, user_test_path):
    # Load wallet-level aggregated features
    train_w = pd.read_csv(train_path)
    test_w = pd.read_csv(test_path)
    
    # Load user-level features (already includes addr_cnt, btc sums, fee ratios, exchange_interaction, etc.)
    train_u = pd.read_csv(user_train_path)
    test_u = pd.read_csv(user_test_path)
    
    # Merge wallet features with user features on userId (both have userId column)
    # First, ensure wallet data has userId (from AddrUser mapping)
    addr_user = pd.read_csv(ADDR_USER_PATH)
    train_w = train_w.merge(addr_user, left_on="address", right_on="addrId", how="left")
    test_w = test_w.merge(addr_user, left_on="address", right_on="addrId", how="left")
    
    # Drop address columns after merge
    train_w.drop(columns=["address", "addrId"], inplace=True)
    test_w.drop(columns=["address", "addrId"], inplace=True)
    
    # Merge with user features
    train = train_w.merge(train_u, on="userId", how="left")
    test = test_w.merge(test_u, on="userId", how="left")
    
    # Separate features and labels
    y_train = train["class"].values
    y_test = test["class"].values
    X_train = train.drop(columns=["class", "userId"])
    X_test = test.drop(columns=["class", "userId"])
    
    # Keep userId for heuristic later
    user_train = train["userId"].values
    user_test = test["userId"].values
    
    return X_train, X_test, y_train, y_test, user_train, user_test

X_train, X_test, y_train, y_test, user_train, user_test = load_merged_data(
    TRAIN_PATH, TEST_PATH, USER_TRAIN_PATH, USER_TEST_PATH
)

print(f"Train size: {X_train.shape}, Test size: {X_test.shape}")
print(f"Train illicit ratio: {y_train.mean():.4f}, Test illicit: {y_test.mean():.4f}")

# ------------------------------
# 3. VAE definition and training (on non-illicit data only)
# ------------------------------
class VAE(nn.Module):
    def __init__(self, input_dim, latent_dim=16):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 64), nn.ReLU(),
            nn.Linear(64, 48), nn.ReLU(),
            nn.Linear(48, 32), nn.ReLU()
        )
        self.fc_mu = nn.Linear(32, latent_dim)
        self.fc_logvar = nn.Linear(32, latent_dim)
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 32), nn.ReLU(),
            nn.Linear(32, 48), nn.ReLU(),
            nn.Linear(48, 64), nn.ReLU(),
            nn.Linear(64, input_dim)
        )
    
    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def forward(self, x):
        h = self.encoder(x)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        z = self.reparameterize(mu, logvar)
        recon = self.decoder(z)
        return recon, mu, logvar

def vae_loss(recon, x, mu, logvar, beta=1.0):
    recon_loss = nn.MSELoss()(recon, x)
    kl = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
    return recon_loss + beta * kl

def train_vae(model, train_loader, val_loader, epochs=100, lr=1e-3, device='cuda'):
    model = model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for batch, _ in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            recon, mu, logvar = model(batch)
            loss = vae_loss(recon, batch, mu, logvar)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * batch.size(0)
        avg_loss = total_loss / len(train_loader.dataset)
        if (epoch+1) % 20 == 0:
            print(f"Epoch {epoch+1}/{epochs}, Train loss: {avg_loss:.4f}")
    return model

def compute_vae_scores(model, X_np, device='cuda'):
    model.eval()
    X_tensor = torch.tensor(X_np, dtype=torch.float32).to(device)
    with torch.no_grad():
        recon, mu, logvar = model(X_tensor)
        recon_loss = torch.mean((X_tensor - recon) ** 2, dim=1)
        kl_div = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1)
        scores = (recon_loss + kl_div).cpu().numpy()
    return scores

# Prepare VAE training data: only non-illicit (licit+unknown) from training set
non_illicit_idx = (y_train != 1)  # class 1 = illicit, 0/2/3 = licit/unknown
X_train_vae = X_train.values[non_illicit_idx]
print(f"VAE training on {X_train_vae.shape[0]} non-illicit samples")

# Scale VAE training data (use same scaler later for test)
scaler_vae = StandardScaler()
X_train_vae_scaled = scaler_vae.fit_transform(X_train_vae)
X_test_scaled = scaler_vae.transform(X_test.values)

# Create DataLoaders
train_dataset = TensorDataset(torch.tensor(X_train_vae_scaled, dtype=torch.float32), torch.zeros(len(X_train_vae_scaled)))
train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
val_loader = DataLoader(train_dataset, batch_size=64, shuffle=False)  # use same for simplicity

# Train VAE
device = 'cuda' if torch.cuda.is_available() else 'cpu'
vae = VAE(input_dim=X_train.shape[1], latent_dim=16)
vae = train_vae(vae, train_loader, val_loader, epochs=100, lr=1e-3, device=device)

# Compute VAE anomaly scores for all training and test samples
# (including illicit – we need scores for all to add as feature)
X_train_all_scaled = scaler_vae.transform(X_train.values)
X_test_scaled = scaler_vae.transform(X_test.values)

vae_scores_train = compute_vae_scores(vae, X_train_all_scaled, device=device)
vae_scores_test = compute_vae_scores(vae, X_test_scaled, device=device)

print("VAE scores computed.")

# ------------------------------
# 4. XGBoost with VAE score as extra feature
# ------------------------------
# Add VAE score as a new column
X_train_xgb = np.column_stack([X_train.values, vae_scores_train])
X_test_xgb = np.column_stack([X_test.values, vae_scores_test])
feature_names = list(X_train.columns) + ["vae_score"]

xgb = XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.05, random_state=42)
xgb.fit(X_train_xgb, y_train)

y_pred = xgb.predict(X_test_xgb)
prec = precision_score(y_test, y_pred)
rec = recall_score(y_test, y_pred)
acc = accuracy_score(y_test, y_pred)
print(f"XGBoost + VAE score (no heuristic): Prec={prec:.4f}, Rec={rec:.4f}, Acc={acc:.4f}")

# ------------------------------
# 5. User heuristic (propagation)
# ------------------------------
# We need mapping from each test sample (address) to its userId.
# The user IDs are already stored in user_test (from load_merged_data).
# Create a DataFrame with predictions and userIds
test_df = pd.DataFrame({"userId": user_test, "pred": y_pred})
# For each user, if any wallet is predicted illicit -> all become illicit
user_pred = test_df.groupby("userId")["pred"].max().reset_index()
user_pred.columns = ["userId", "user_pred"]
test_df = test_df.merge(user_pred, on="userId")
y_pred_heuristic = test_df["user_pred"].values

prec_h = precision_score(y_test, y_pred_heuristic)
rec_h = recall_score(y_test, y_pred_heuristic)
acc_h = accuracy_score(y_test, y_pred_heuristic)
print(f"XGBoost + VAE + user heuristic: Prec={prec_h:.4f}, Rec={rec_h:.4f}, Acc={acc_h:.4f}")

# ------------------------------
# 6. Confusion matrix and detailed report
# ------------------------------
cm = confusion_matrix(y_test, y_pred_heuristic)
tn, fp, fn, tp = cm.ravel()
print("\nConfusion Matrix (Heuristic):")
print(f"\t\tPred Illicit\tPred Licit")
print(f"True Illicit\t{tp}\t\t{fn}")
print(f"True Licit\t{fp}\t\t{tn}")
print(f"\nPrecision = {tp/(tp+fp):.4f}, Recall = {tp/(tp+fn):.4f}, Accuracy = {(tp+tn)/(tp+tn+fp+fn):.4f}")

# Optional: save the trained VAE and XGBoost model for later use
# torch.save(vae.state_dict(), "vae_best.pth")
# xgb.save_model("xgb_vae.json")
