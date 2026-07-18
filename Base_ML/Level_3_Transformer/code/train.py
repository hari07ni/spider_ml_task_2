import os
import argparse
import urllib.request
import zipfile
import io
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, Subset

# Import custom model
from model import TransformerForecaster

def parse_args():
    parser = argparse.ArgumentParser(description="Train Transformer on Jena Climate Dataset")
    parser.add_argument("--epochs", type=int, default=10, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=128, help="Batch size")
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate")
    parser.add_argument("--d_model", type=int, default=64, help="Transformer d_model dimension")
    parser.add_argument("--nhead", type=int, default=4, help="Number of attention heads")
    parser.add_argument("--num_layers", type=int, default=3, help="Number of encoder layers")
    parser.add_argument("--fast", action="store_true", help="Fast execution mode (fewer epochs, subset of data)")
    return parser.parse_args()

class WeatherDataset(Dataset):
    def __init__(self, features, targets, seq_len, target_len):
        self.features = features
        self.targets = targets
        self.seq_len = seq_len
        self.target_len = target_len

    def __len__(self):
        return len(self.features) - self.seq_len - self.target_len + 1

    def __getitem__(self, idx):
        x = self.features[idx : idx + self.seq_len]
        y = self.targets[idx + self.seq_len : idx + self.seq_len + self.target_len]
        return torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)

def download_data():
    url = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/jena_climate_2009_2016.csv.zip"
    data_dir = "./data"
    os.makedirs(data_dir, exist_ok=True)
    csv_path = os.path.join(data_dir, "jena_climate_2009_2016.csv")
    
    if not os.path.exists(csv_path):
        print(f"Jena Climate Dataset not found. Downloading from {url}...")
        try:
            response = urllib.request.urlopen(url)
            zip_file = zipfile.ZipFile(io.BytesIO(response.read()))
            zip_file.extractall(data_dir)
            print("Download and extraction complete.")
        except Exception as e:
            print(f"Error downloading dataset: {e}")
            raise e
    else:
        print("Jena Climate Dataset found locally.")
    return csv_path

def preprocess_data(csv_path):
    print("Reading and preprocessing dataset...")
    df = pd.read_csv(csv_path)
    
    # 1. Downsample to hourly observations by averaging every 6 consecutive 10-minute readings
    # Discard trailing rows that don't form a complete group of 6
    n_samples = (len(df) // 6) * 6
    df = df.iloc[:n_samples]
    
    numeric_cols = [c for c in df.columns if c != 'Date Time']
    
    # Downsample by averaging
    df_hourly_numeric = df[numeric_cols].groupby(df.index // 6).mean()
    df_hourly_datetime = df['Date Time'].iloc[5::6].reset_index(drop=True)
    
    df_hourly = pd.concat([df_hourly_datetime, df_hourly_numeric], axis=1)
    df_hourly = df_hourly.dropna().reset_index(drop=True)
    
    print(f"Downsampled dataset size: {df_hourly.shape}")
    return df_hourly, numeric_cols

def main():
    args = parse_args()
    
    # Setup paths
    script_dir = os.path.dirname(os.path.abspath(__file__))
    weights_dir = os.path.join(script_dir, "..", "model_weights")
    outputs_dir = os.path.join(script_dir, "..", "outputs")
    os.makedirs(weights_dir, exist_ok=True)
    os.makedirs(outputs_dir, exist_ok=True)
    
    # Device configuration
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    csv_path = download_data()
    df_hourly, numeric_cols = preprocess_data(csv_path)
    
    # Split indices (Train: 70%, Val: 20%, Test: 10%)
    n = len(df_hourly)
    num_train = int(n * 0.7)
    num_val = int(n * 0.2)
    
    # Extract feature values and target (temperature: T (degC))
    temp_col_idx = numeric_cols.index("T (degC)")
    
    features_raw = df_hourly[numeric_cols].values
    
    # Fit scaler on train split only (identical scaling to Level 2)
    train_mean = features_raw[:num_train].mean(axis=0)
    train_std = features_raw[:num_train].std(axis=0)
    
    # Handle zero std
    train_std[train_std == 0] = 1e-8
    
    # Normalize features
    features_normalized = (features_raw - train_mean) / train_std
    
    # Target values (temperature) normalized
    targets_normalized = features_normalized[:, temp_col_idx]
    
    # Sequence settings for Level 3:
    # 720 hours lookback, 24 hours forecast
    seq_len = 720
    target_len = 24
    
    # Create dataset splits
    train_feat = features_normalized[:num_train]
    train_targ = targets_normalized[:num_train]
    
    val_feat = features_normalized[num_train : num_train + num_val]
    val_targ = targets_normalized[num_train : num_train + num_val]
    
    # Create datasets
    train_dataset = WeatherDataset(train_feat, train_targ, seq_len, target_len)
    val_dataset = WeatherDataset(val_feat, val_targ, seq_len, target_len)
    
    if args.fast:
        print("Running in FAST MODE: using 5% of training data and 1 epoch")
        args.epochs = 1
        train_dataset = Subset(train_dataset, list(range(0, len(train_dataset), 50))) # subset larger for 720 length to be faster
        val_dataset = Subset(val_dataset, list(range(0, len(val_dataset), 50)))
        
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)
    
    # Save training statistics for comparison script if not already done
    stats_path = os.path.join(script_dir, "train_stats.npz")
    np.savez(stats_path, mean=train_mean, std=train_std, temp_idx=temp_col_idx)
    
    # Initialize model
    model = TransformerForecaster(
        input_size=len(numeric_cols),
        d_model=args.d_model,
        nhead=args.nhead,
        num_layers=args.num_layers,
        output_size=target_len
    ).to(device)
    
    criterion = nn.HuberLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    
    train_losses = []
    val_losses = []
    
    print("Starting training...")
    for epoch in range(args.epochs):
        model.train()
        running_loss = 0.0
        
        for batch_idx, (inputs, targets) in enumerate(train_loader):
            inputs, targets = inputs.to(device), targets.to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * inputs.size(0)
            
            if (batch_idx + 1) % 100 == 0:
                print(f"Epoch [{epoch+1}/{args.epochs}] Step [{batch_idx+1}/{len(train_loader)}] Loss: {loss.item():.6f}")
                
        epoch_loss = running_loss / len(train_loader.dataset)
        train_losses.append(epoch_loss)
        
        # Validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                val_loss += loss.item() * inputs.size(0)
                
        epoch_val_loss = val_loss / len(val_loader.dataset)
        val_losses.append(epoch_val_loss)
        
        print(f"--> Epoch {epoch+1} Complete. Train Loss: {epoch_loss:.6f} | Val Loss: {epoch_val_loss:.6f}")
        
    # Save Model Weights
    weights_path = os.path.join(weights_dir, "transformer_weather.pth")
    torch.save(model.state_dict(), weights_path)
    print(f"Model weights saved to: {weights_path}")
    
    # Plot training loss
    plt.figure(figsize=(8, 5))
    plt.plot(range(1, args.epochs + 1), train_losses, label="Train Loss", color="blue", marker='o')
    plt.plot(range(1, args.epochs + 1), val_losses, label="Val Loss", color="orange", marker='o')
    plt.xlabel("Epoch")
    plt.ylabel("Huber Loss")
    plt.title("Transformer Weather Forecaster Training Loss")
    plt.legend()
    plt.grid(True)
    loss_plot_path = os.path.join(outputs_dir, "training_loss.png")
    plt.savefig(loss_plot_path, dpi=150)
    plt.close()
    print(f"Loss curves saved to: {loss_plot_path}")

if __name__ == "__main__":
    main()
