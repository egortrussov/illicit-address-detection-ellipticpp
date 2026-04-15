
import torch
import torch.nn as nn
import torch.optim as optim
from torch.nn import BatchNorm1d, Dropout, LeakyReLU, Linear, Module, ReLU, Sequential
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_score, recall_score, fbeta_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# ------------------------------
# 1. CTGAN Components (adapted from official implementation)
# ------------------------------

class Discriminator(Module):
    def __init__(self, input_dim, discriminator_dim, pac=10):
        super().__init__()
        dim = input_dim * pac
        self.pac = pac
        self.pacdim = dim
        seq = []
        for item in list(discriminator_dim):
            seq += [Linear(dim, item), LeakyReLU(0.2), Dropout(0.5)]
            dim = item
        seq += [Linear(dim, 1)]
        self.seq = Sequential(*seq)

    def calc_gradient_penalty(self, real_data, fake_data, device='cpu', lambda_=10):
        alpha = torch.rand(real_data.size(0) // self.pac, 1, 1, device=device)
        alpha = alpha.repeat(1, self.pac, real_data.size(1))
        alpha = alpha.view(-1, real_data.size(1))
        interpolates = alpha * real_data + ((1 - alpha) * fake_data)
        disc_interpolates = self(interpolates)
        gradients = torch.autograd.grad(
            outputs=disc_interpolates,
            inputs=interpolates,
            grad_outputs=torch.ones(disc_interpolates.size(), device=device),
            create_graph=True,
            retain_graph=True,
            only_inputs=True,
        )[0]
        gradients_view = gradients.view(-1, self.pac * real_data.size(1)).norm(2, dim=1) - 1
        gradient_penalty = ((gradients_view) ** 2).mean() * lambda_
        return gradient_penalty

    def forward(self, input_):
        assert input_.size()[0] % self.pac == 0
        return self.seq(input_.view(-1, self.pacdim))


class Residual(Module):
    def __init__(self, i, o):
        super().__init__()
        self.fc = Linear(i, o)
        self.bn = BatchNorm1d(o)
        self.relu = ReLU()

    def forward(self, input_):
        out = self.fc(input_)
        out = self.bn(out)
        out = self.relu(out)
        return torch.cat([out, input_], dim=1)


class Generator(Module):
    def __init__(self, embedding_dim, generator_dim, data_dim):
        super().__init__()
        dim = embedding_dim
        seq = []
        for item in list(generator_dim):
            seq += [Residual(dim, item)]
            dim += item
        seq.append(Linear(dim, data_dim))
        self.seq = Sequential(*seq)

    def forward(self, input_):
        return self.seq(input_)


class DataTransformer:
    """Simple MinMaxScaler for continuous data (no categorical handling for simplicity)."""
    def __init__(self):
        self.min = None
        self.max = None

    def fit(self, data):
        self.min = data.min(axis=0)
        self.max = data.max(axis=0)

    def transform(self, data):
        return (data - self.min) / (self.max - self.min + 1e-8)

    def inverse_transform(self, data):
        return data * (self.max - self.min + 1e-8) + self.min


class CTGAN:
    def __init__(self, input_dim, embedding_dim=128, generator_dim=(256,256),
                 discriminator_dim=(256,256), batch_size=500, epochs=300,
                 lr=2e-4, device='cuda'):
        self.input_dim = input_dim
        self.embedding_dim = embedding_dim
        self.generator_dim = generator_dim
        self.discriminator_dim = discriminator_dim
        self.batch_size = batch_size
        self.epochs = epochs
        self.lr = lr
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.transformer = DataTransformer()
        self.generator = None
        self.discriminator = None

    def fit(self, X):
        # Transform data to [0,1]
        self.transformer.fit(X)
        data = self.transformer.transform(X).astype(np.float32)

        self.generator = Generator(self.embedding_dim, self.generator_dim, self.input_dim).to(self.device)
        self.discriminator = Discriminator(self.input_dim, self.discriminator_dim, pac=10).to(self.device)

        optimizerG = optim.Adam(self.generator.parameters(), lr=self.lr, betas=(0.5,0.9))
        optimizerD = optim.Adam(self.discriminator.parameters(), lr=self.lr, betas=(0.5,0.9))

        dataset = torch.utils.data.TensorDataset(torch.from_numpy(data))
        loader = torch.utils.data.DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

        for epoch in range(self.epochs):
            for batch in loader:
                real = batch[0].to(self.device)
                # Train discriminator
                for _ in range(5):
                    z = torch.randn(real.size(0), self.embedding_dim, device=self.device)
                    fake = self.generator(z)
                    real_cat = real
                    fake_cat = fake
                    y_real = self.discriminator(real_cat)
                    y_fake = self.discriminator(fake_cat)
                    gp = self.discriminator.calc_gradient_penalty(real_cat, fake_cat, self.device)
                    loss_d = -(y_real.mean() - y_fake.mean()) + gp
                    optimizerD.zero_grad()
                    loss_d.backward()
                    optimizerD.step()
                # Train generator
                z = torch.randn(real.size(0), self.embedding_dim, device=self.device)
                fake = self.generator(z)
                y_fake = self.discriminator(fake)
                loss_g = -y_fake.mean()
                optimizerG.zero_grad()
                loss_g.backward()
                optimizerG.step()
            if (epoch+1) % 50 == 0:
                print(f"Epoch {epoch+1}/{self.epochs} | G loss: {loss_g.item():.4f} | D loss: {loss_d.item():.4f}")

    def sample(self, n):
        self.generator.eval()
        with torch.no_grad():
            z = torch.randn(n, self.embedding_dim, device=self.device)
            fake = self.generator(z).cpu().numpy()
        return self.transformer.inverse_transform(fake)


# ------------------------------
# 2. Anomaly Scoring via Latent Optimisation
# ------------------------------

def compute_gan_anomaly_score(model, x_real, steps=200, lr=1e-2, lambda_feat=0.1):
    """
    Given a CTGAN model and a single real sample x_real (numpy array, shape (input_dim,)),
    find latent vector z that minimises:
        residual_loss = MSE(generator(z), x_real)
        feature_loss = MSE(discriminator features of real and fake)
    Returns the final loss as anomaly score.
    """
    model.generator.eval()
    model.discriminator.eval()

    x_tensor = torch.tensor(x_real, dtype=torch.float32, device=model.device).unsqueeze(0)

    # Initialise latent vector
    z = torch.randn(1, model.embedding_dim, device=model.device, requires_grad=True)
    optimizer = optim.Adam([z], lr=lr)

    # Hook to capture intermediate features from discriminator
    features_real = {}
    features_fake = {}

    def hook_real(module, inp, out):
        features_real['feat'] = out.detach()
    def hook_fake(module, inp, out):
        features_fake['feat'] = out

    # Register hook on the last layer before the final linear layer
    # In our Discriminator, the last layer is the final Linear. The previous is the last Dropout/LeakyReLU.
    # We'll hook the second-last layer (index -2)
    handle = model.discriminator.seq[-2].register_forward_hook(hook_fake)

    # Pass real sample through discriminator to get its features
    with torch.no_grad():
        _ = model.discriminator(x_tensor)
    real_feat = features_real['feat']

    loss_hist = []
    for _ in range(steps):
        optimizer.zero_grad()
        fake = model.generator(z)
        _ = model.discriminator(fake)
        fake_feat = features_fake['feat']

        residual_loss = torch.nn.functional.mse_loss(fake, x_tensor)
        feature_loss = torch.nn.functional.mse_loss(fake_feat, real_feat)
        total_loss = residual_loss + lambda_feat * feature_loss

        total_loss.backward()
        optimizer.step()
        loss_hist.append(total_loss.item())

    handle.remove()
    return loss_hist[-1]


# ------------------------------
# 3. Data Loading (Corrected Temporal Split)
# ------------------------------

def load_corrected_data(train_path, test_path, use_user_features=False):
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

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


# ------------------------------
# 4. Main Experiment
# ------------------------------

def main():
    # Paths (adjust to your corrected dataset)
    train_path = "../dataset/custom/features_fixed/wallets_features_with_users__train.csv"
    test_path = "../dataset/custom/features_fixed/wallets_features_with_users__test.csv"

    print("Loading corrected dataset...")
    X_train, X_test, y_train, y_test, test_df = load_corrected_data(train_path, test_path, use_user_features=True)
    print(f"Train: {X_train.shape}, Test: {X_test.shape}")

    # Use only licit (class 2) for training GAN
    licit_idx_train = (y_train == 0)  # 0 = non-illicit (licit+unknown)
    X_train_licit = X_train[licit_idx_train]

    # Split test into validation (for threshold tuning) and final test
    X_test_val, X_test_final, y_test_val, y_test_final = train_test_split(
        X_test, y_test, test_size=0.7, stratify=y_test, random_state=42
    )

    print(f"Training CTGAN on {X_train_licit.shape[0]} licit samples...")
    ctgan = CTGAN(input_dim=X_train.shape[1], embedding_dim=128, epochs=100, device='cuda')
    ctgan.fit(X_train_licit)

    # Compute anomaly scores for validation set
    print("Computing anomaly scores on validation set...")
    val_licit = X_test_val[y_test_val == 0]
    val_illicit = X_test_val[y_test_val == 1]

    scores_val_licit = [compute_gan_anomaly_score(ctgan, x) for x in tqdm(val_licit)]
    scores_val_illicit = [compute_gan_anomaly_score(ctgan, x) for x in tqdm(val_illicit)]

    # Find best threshold using F3 score
    all_scores = np.concatenate([scores_val_licit, scores_val_illicit])
    all_true = np.concatenate([np.zeros(len(scores_val_licit)), np.ones(len(scores_val_illicit))])
    thresholds = np.linspace(np.min(all_scores), np.max(all_scores), 100)
    best_f3 = -1
    best_thr = None
    for thr in thresholds:
        y_pred = (all_scores >= thr).astype(int)
        f3 = fbeta_score(all_true, y_pred, beta=3, zero_division=0)
        if f3 > best_f3:
            best_f3 = f3
            best_thr = thr
    print(f"Best threshold: {best_thr:.4f} (F3={best_f3:.4f})")

    # Evaluate on final test set
    print("Evaluating on final test set...")
    test_licit = X_test_final[y_test_final == 0]
    test_illicit = X_test_final[y_test_final == 1]

    scores_test_licit = [compute_gan_anomaly_score(ctgan, x) for x in tqdm(test_licit)]
    scores_test_illicit = [compute_gan_anomaly_score(ctgan, x) for x in tqdm(test_illicit)]

    all_test_scores = np.concatenate([scores_test_licit, scores_test_illicit])
    all_test_true = np.concatenate([np.zeros(len(scores_test_licit)), np.ones(len(scores_test_illicit))])
    y_pred_test = (all_test_scores >= best_thr).astype(int)

    prec = precision_score(all_test_true, y_pred_test)
    rec = recall_score(all_test_true, y_pred_test)
    acc = (all_test_true == y_pred_test).mean()
    print(f"\nTest performance: Precision={prec:.4f}, Recall={rec:.4f}, Accuracy={acc:.4f}")

    # Confusion matrix
    tn, fp, fn, tp = confusion_matrix(all_test_true, y_pred_test).ravel()
    print("\nConfusion Matrix:")
    print(f"\t\tPred Illicit\tPred Licit")
    print(f"True Illicit\t{tp}\t\t{fn}")
    print(f"True Licit\t{fp}\t\t{tn}")

    # Plot score distributions
    plt.figure(figsize=(8,5))
    sns.histplot(scores_test_licit, bins=50, label='Licit (normal)', stat='density', alpha=0.6)
    sns.histplot(scores_test_illicit, bins=50, label='Illicit (anomaly)', stat='density', alpha=0.6)
    plt.axvline(best_thr, color='red', linestyle='--', label=f'Threshold = {best_thr:.3f}')
    plt.title('CTGAN Anomaly Scores (Test Set)')
    plt.xlabel('Anomaly Score (Residual + Feature Loss)')
    plt.legend()
    plt.show()

if __name__ == "__main__":
    main()
