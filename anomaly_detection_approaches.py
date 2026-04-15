
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_score, recall_score, fbeta_score
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

sns.set_style('whitegrid')
plt.rcParams.update({'font.size': 12})

# ------------------------------
# 1. Dataset and DataLoader
# ------------------------------

class TabularDataset(Dataset):
    def __init__(self, data):
        self.data = torch.tensor(data, dtype=torch.float32)
    def __len__(self):
        return len(self.data)
    def __getitem__(self, idx):
        return self.data[idx], 0  # dummy label

def get_dataloader(data, batch_size=64, shuffle=True):
    return DataLoader(TabularDataset(data), batch_size=batch_size, shuffle=shuffle)

# ------------------------------
# 2. Autoencoder Model
# ------------------------------

class Autoencoder(nn.Module):
    def __init__(self, input_dim, latent_dim=16):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 64), nn.ReLU(),
            nn.Linear(64, 48), nn.ReLU(),
            nn.Linear(48, 32), nn.ReLU(),
            nn.Linear(32, latent_dim)
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 32), nn.ReLU(),
            nn.Linear(32, 48), nn.ReLU(),
            nn.Linear(48, 64), nn.ReLU(),
            nn.Linear(64, input_dim)
        )
    def forward(self, x):
        return self.decoder(self.encoder(x))

# ------------------------------
# 3. Variational Autoencoder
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

def vae_loss(recon_x, x, mu, logvar, beta=1.0):
    recon_loss = nn.MSELoss()(recon_x, x)
    kl_div = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
    return recon_loss + beta * kl_div

# ------------------------------
# 4. Training Functions
# ------------------------------

def train_autoencoder(model, train_loader, val_loader, num_epochs=50, lr=1e-3, device='cuda'):
    model = model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    train_losses, val_losses = [], []
    for epoch in tqdm(range(num_epochs), desc='Training AE'):
        model.train()
        total_loss = 0
        for batch, _ in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            recon = model(batch)
            loss = criterion(recon, batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * batch.size(0)
        avg_train_loss = total_loss / len(train_loader.dataset)
        model.eval()
        total_val_loss = 0
        with torch.no_grad():
            for batch, _ in val_loader:
                batch = batch.to(device)
                recon = model(batch)
                loss = criterion(recon, batch)
                total_val_loss += loss.item() * batch.size(0)
        avg_val_loss = total_val_loss / len(val_loader.dataset)
        train_losses.append(avg_train_loss)
        val_losses.append(avg_val_loss)
    print("✅ Autoencoder training complete.")
    return train_losses, val_losses

def train_vae(model, train_loader, val_loader, num_epochs=50, lr=1e-3, beta=1.0, device='cuda'):
    model = model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    train_losses, val_losses = [], []
    for epoch in tqdm(range(num_epochs), desc='Training VAE'):
        model.train()
        total_loss = 0
        for batch, _ in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            recon, mu, logvar = model(batch)
            loss = vae_loss(recon, batch, mu, logvar, beta)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * batch.size(0)
        avg_train_loss = total_loss / len(train_loader.dataset)
        model.eval()
        total_val_loss = 0
        with torch.no_grad():
            for batch, _ in val_loader:
                batch = batch.to(device)
                recon, mu, logvar = model(batch)
                loss = vae_loss(recon, batch, mu, logvar, beta)
                total_val_loss += loss.item() * batch.size(0)
        avg_val_loss = total_val_loss / len(val_loader.dataset)
        train_losses.append(avg_train_loss)
        val_losses.append(avg_val_loss)
    print("✅ VAE training complete.")
    return train_losses, val_losses

# ------------------------------
# 5. Anomaly Score Computation
# ------------------------------

def compute_ae_scores(model, X_np, device='cuda'):
    model.eval()
    X_tensor = torch.tensor(X_np, dtype=torch.float32).to(device)
    with torch.no_grad():
        recon = model(X_tensor)
        scores = torch.mean((X_tensor - recon) ** 2, dim=1).cpu().numpy()
    return scores

def compute_vae_scores(model, X_np, device='cuda'):
    model.eval()
    X_tensor = torch.tensor(X_np, dtype=torch.float32).to(device)
    with torch.no_grad():
        recon, mu, logvar = model(X_tensor)
        recon_loss = torch.mean((X_tensor - recon) ** 2, dim=1)
        kl_div = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1)
        scores = (recon_loss + kl_div).cpu().numpy()
    return scores

# ------------------------------
# 6. Threshold Selection (F3 score)
# ------------------------------

def find_best_threshold(val_scores_licit, val_scores_illicit, beta=3):
    """
    Given anomaly scores for licit (normal) and illicit (anomaly) validation samples,
    find the threshold that maximises F_beta score.
    Returns best threshold and corresponding precision, recall, fbeta.
    """
    all_scores = np.concatenate([val_scores_licit, val_scores_illicit])
    all_true = np.concatenate([np.zeros(len(val_scores_licit)), np.ones(len(val_scores_illicit))])
    thresholds = np.linspace(all_scores.min(), all_scores.max(), 100)
    best_fbeta = -1
    best_thr = None
    best_prec, best_rec = 0, 0
    for thr in thresholds:
        y_pred = (all_scores >= thr).astype(int)
        prec = precision_score(all_true, y_pred, zero_division=0)
        rec = recall_score(all_true, y_pred, zero_division=0)
        if prec + rec == 0:
            fbeta = 0
        else:
            fbeta = fbeta_score(all_true, y_pred, beta=beta)
        if fbeta > best_fbeta:
            best_fbeta = fbeta
            best_thr = thr
            best_prec = prec
            best_rec = rec
    return best_thr, best_prec, best_rec, best_fbeta

# ------------------------------
# 7. Data Loading (Corrected Temporal Split)
# ------------------------------

def load_corrected_data(train_path, test_path, use_user_features=False):
    """
    Load the corrected Elliptic++ dataset with temporal split.
    Returns:
        X_train, X_test, y_train, y_test (numpy arrays, scaled)
        Also returns raw test DataFrame for user-level evaluation (if needed)
    """
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    
    # Columns to drop (non-features)
    drop_cols = ['addrId', 'Time step', 'last_block_appeared_in', 'class']
    if not use_user_features:
        user_cols = [c for c in train_df.columns if c.startswith('user_')]
        drop_cols.extend(user_cols)
    
    X_train = train_df.drop(columns=drop_cols, errors='ignore')
    X_test = test_df.drop(columns=drop_cols, errors='ignore')
    y_train = (train_df['class'] == 1).astype(int).values
    y_test = (test_df['class'] == 1).astype(int).values
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    return X_train_scaled, X_test_scaled, y_train, y_test, test_df

# For anomaly detection: train only on non-illicit (licit + unknown)
def get_non_illicit_data(X, y):
    return X[y == 0]

# ------------------------------
# 8. Main Experiment
# ------------------------------

def main():
    train_path = "../dataset/custom/features_fixed/wallets_features_with_users__train.csv"
    test_path  = "../dataset/custom/features_fixed/wallets_features_with_users__test.csv"
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    X_train, X_test, y_train, y_test, test_df = load_corrected_data(train_path, test_path, use_user_features=True)
    print(f"Train shape: {X_train.shape}, Test shape: {X_test.shape}")
    print(f"Train illicit ratio: {y_train.mean():.4f}, Test illicit ratio: {y_test.mean():.4f}")
    
    X_train_nonil = get_non_illicit_data(X_train, y_train) 
    from sklearn.model_selection import train_test_split
    X_test_val, X_test_final, y_test_val, y_test_final = train_test_split(
        X_test, y_test, test_size=0.7, stratify=y_test, random_state=42
    )
    
    # For anomaly detection training, use all non-illicit training data
    X_train_ae = X_train_nonil
    X_train_ae, X_val_ae = train_test_split(X_train_ae, test_size=0.15, random_state=42)
    
    train_loader = get_dataloader(X_train_ae, batch_size=64)
    val_loader = get_dataloader(X_val_ae, batch_size=64)
    
    # ------------------------------
    # Autoencoder
    # ------------------------------
    print("\n" + "="*50)
    print("Training Autoencoder")
    print("="*50)
    ae = Autoencoder(input_dim=X_train.shape[1], latent_dim=16)
    train_autoencoder(ae, train_loader, val_loader, num_epochs=50, lr=1e-3, device=device)
    
    # Compute scores on validation set (licit + illicit from test split)
    val_licit = X_test_val[y_test_val == 0]
    val_illicit = X_test_val[y_test_val == 1]
    ae_scores_val_licit = compute_ae_scores(ae, val_licit, device)
    ae_scores_val_illicit = compute_ae_scores(ae, val_illicit, device)
    
    # Find best threshold using F3 score
    best_thr_ae, prec_ae, rec_ae, fbeta_ae = find_best_threshold(ae_scores_val_licit, ae_scores_val_illicit, beta=3)
    print(f"Autoencoder - best threshold: {best_thr_ae:.4f}, Prec: {prec_ae:.4f}, Rec: {rec_ae:.4f}, F3: {fbeta_ae:.4f}")
    
    # Evaluate on final test set
    X_test_final_licit = X_test_final[y_test_final == 0]
    X_test_final_illicit = X_test_final[y_test_final == 1]
    ae_scores_test_licit = compute_ae_scores(ae, X_test_final_licit, device)
    ae_scores_test_illicit = compute_ae_scores(ae, X_test_final_illicit, device)
    y_pred_ae = (np.concatenate([ae_scores_test_licit, ae_scores_test_illicit]) >= best_thr_ae).astype(int)
    y_true_ae = np.concatenate([np.zeros(len(ae_scores_test_licit)), np.ones(len(ae_scores_test_illicit))])
    prec_ae_test = precision_score(y_true_ae, y_pred_ae)
    rec_ae_test = recall_score(y_true_ae, y_pred_ae)
    print(f"Autoencoder - Final test: Prec={prec_ae_test:.4f}, Rec={rec_ae_test:.4f}")
    
    # Plot score distributions
    plt.figure(figsize=(8,5))
    sns.histplot(ae_scores_test_licit, bins=50, label='Licit (normal)', stat='density', alpha=0.6)
    sns.histplot(ae_scores_test_illicit, bins=50, label='Illicit (anomaly)', stat='density', alpha=0.6)
    plt.axvline(best_thr_ae, color='red', linestyle='--', label=f'Threshold = {best_thr_ae:.3f}')
    plt.title('Autoencoder Anomaly Scores (Test Set)')
    plt.xlabel('Reconstruction Error (MSE)')
    plt.legend()
    plt.show()
    
    # ------------------------------
    # Variational Autoencoder
    # ------------------------------
    print("\n" + "="*50)
    print("Training Variational Autoencoder")
    print("="*50)
    vae = VAE(input_dim=X_train.shape[1], latent_dim=16)
    train_vae(vae, train_loader, val_loader, num_epochs=50, lr=1e-3, beta=1.0, device=device)
    
    vae_scores_val_licit = compute_vae_scores(vae, val_licit, device)
    vae_scores_val_illicit = compute_vae_scores(vae, val_illicit, device)
    best_thr_vae, prec_vae, rec_vae, fbeta_vae = find_best_threshold(vae_scores_val_licit, vae_scores_val_illicit, beta=3)
    print(f"VAE - best threshold: {best_thr_vae:.4f}, Prec: {prec_vae:.4f}, Rec: {rec_vae:.4f}, F3: {fbeta_vae:.4f}")
    
    vae_scores_test_licit = compute_vae_scores(vae, X_test_final_licit, device)
    vae_scores_test_illicit = compute_vae_scores(vae, X_test_final_illicit, device)
    y_pred_vae = (np.concatenate([vae_scores_test_licit, vae_scores_test_illicit]) >= best_thr_vae).astype(int)
    y_true_vae = np.concatenate([np.zeros(len(vae_scores_test_licit)), np.ones(len(vae_scores_test_illicit))])
    prec_vae_test = precision_score(y_true_vae, y_pred_vae)
    rec_vae_test = recall_score(y_true_vae, y_pred_vae)
    print(f"VAE - Final test: Prec={prec_vae_test:.4f}, Rec={rec_vae_test:.4f}")
    
    plt.figure(figsize=(8,5))
    sns.histplot(vae_scores_test_licit, bins=50, label='Licit (normal)', stat='density', alpha=0.6)
    sns.histplot(vae_scores_test_illicit, bins=50, label='Illicit (anomaly)', stat='density', alpha=0.6)
    plt.axvline(best_thr_vae, color='red', linestyle='--', label=f'Threshold = {best_thr_vae:.3f}')
    plt.title('VAE Anomaly Scores (Test Set)')
    plt.xlabel('Negative ELBO (Recon + KL)')
    plt.legend()
    plt.show()
    
    torch.save(ae, "autoencoder.pth")
    torch.save(vae, "vae.pth")

if __name__ == "__main__":
    main()