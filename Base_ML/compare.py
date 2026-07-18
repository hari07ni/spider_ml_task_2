import os
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

# Import models
import sys
# Add code folders to path so we can import model definitions
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "Level_2_LSTM", "code"))
from model import LSTMForecaster as LSTMModel

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "Level_3_Transformer", "code"))
from model import TransformerForecaster as TransformerModel

def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(script_dir, "..", "data")
    csv_path = os.path.join(data_dir, "jena_climate_2009_2016.csv")
    
    # 1. Load scaler stats
    stats_path_lstm = os.path.join(script_dir, "Level_2_LSTM", "code", "train_stats.npz")
    if not os.path.exists(stats_path_lstm):
        # Fallback to current directory or Level 3
        stats_path_lstm = os.path.join(script_dir, "Level_3_Transformer", "code", "train_stats.npz")
        
    if not os.path.exists(stats_path_lstm):
        print("Error: train_stats.npz not found. Please train models first to generate training statistics.")
        return
        
    stats = np.load(stats_path_lstm)
    train_mean = stats['mean']
    train_std = stats['std']
    temp_idx = stats['temp_idx']
    
    temp_mean = train_mean[temp_idx]
    temp_std = train_std[temp_idx]
    
    # 2. Load dataset
    if not os.path.exists(csv_path):
        print(f"Error: Dataset CSV not found at {csv_path}. Please run train.py first.")
        return
        
    df = pd.read_csv(csv_path)
    
    # Downsample
    n_samples = (len(df) // 6) * 6
    df = df.iloc[:n_samples]
    numeric_cols = [c for c in df.columns if c != 'Date Time']
    df_hourly_numeric = df[numeric_cols].groupby(df.index // 6).mean()
    df_hourly_datetime = df['Date Time'].iloc[5::6].reset_index(drop=True)
    df_hourly = pd.concat([df_hourly_datetime, df_hourly_numeric], axis=1).dropna().reset_index(drop=True)
    
    # Extract test split (last 10%)
    n = len(df_hourly)
    num_train = int(n * 0.7)
    num_val = int(n * 0.2)
    test_start_idx = num_train + num_val
    
    # Normalize features
    features_raw = df_hourly[numeric_cols].values
    features_normalized = (features_raw - train_mean) / train_std
    targets_normalized = features_normalized[:, temp_idx]
    
    # 3. Instantiate and load models
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device for comparison: {device}")
    
    num_features = len(numeric_cols)
    
    lstm = LSTMModel(input_size=num_features, hidden_size=64, num_layers=2, output_size=12).to(device)
    transformer = TransformerModel(input_size=num_features, d_model=64, nhead=4, num_layers=3, output_size=24).to(device)
    
    lstm_weights = os.path.join(script_dir, "Level_2_LSTM", "model_weights", "lstm_weather.pth")
    trans_weights = os.path.join(script_dir, "Level_3_Transformer", "model_weights", "transformer_weather.pth")
    
    # Check if weights exist, otherwise create dummy/untrained ones for verification
    if os.path.exists(lstm_weights):
        lstm.load_state_dict(torch.load(lstm_weights, map_location=device))
        print("Loaded trained LSTM weights.")
    else:
        print("WARNING: LSTM weights not found. Using untrained model weights.")
        
    if os.path.exists(trans_weights):
        transformer.load_state_dict(torch.load(trans_weights, map_location=device))
        print("Loaded trained Transformer weights.")
    else:
        print("WARNING: Transformer weights not found. Using untrained model weights.")
        
    lstm.eval()
    transformer.eval()
    
    # 4. Generate predictions on the entire test set
    lstm_seq_len = 72
    trans_seq_len = 720
    out_lstm_len = 12
    out_trans_len = 24
    
    # The common test samples start at test_start_idx + trans_seq_len
    # This ensures both models have sufficient history
    eval_start_idx = test_start_idx + trans_seq_len
    eval_end_idx = n - out_trans_len
    
    if eval_start_idx >= eval_end_idx:
        print("Error: Test split is too small for comparison. Use smaller sequence lengths or larger dataset.")
        return
        
    print(f"Evaluating models on test split over indices {eval_start_idx} to {eval_end_idx}...")
    
    # Lists to store inputs/predictions
    actual_temps_12 = []
    actual_temps_24 = []
    lstm_preds_12 = []
    trans_preds_24 = []
    
    # Step through test set (we can batch it or loop. Since it's evaluation, let's process in batches of 256 for speed)
    batch_size = 256
    
    indices = np.arange(eval_start_idx, eval_end_idx)
    huber_criterion = nn.HuberLoss()
    
    # Accumulate predictions
    with torch.no_grad():
        for i in range(0, len(indices), batch_size):
            batch_indices = indices[i:i+batch_size]
            
            # Prepare inputs
            lstm_batch_in = []
            trans_batch_in = []
            actual_12 = []
            actual_24 = []
            
            for idx in batch_indices:
                # LSTM inputs
                lstm_batch_in.append(features_normalized[idx - lstm_seq_len : idx])
                # Transformer inputs
                trans_batch_in.append(features_normalized[idx - trans_seq_len : idx])
                # Targets (unnormalized)
                actual_12.append(features_raw[idx : idx + out_lstm_len, temp_idx])
                actual_24.append(features_raw[idx : idx + out_trans_len, temp_idx])
                
            lstm_in_tensor = torch.tensor(np.array(lstm_batch_in), dtype=torch.float32).to(device)
            trans_in_tensor = torch.tensor(np.array(trans_batch_in), dtype=torch.float32).to(device)
            
            # Predict
            lstm_out = lstm(lstm_in_tensor).cpu().numpy()
            trans_out = transformer(trans_in_tensor).cpu().numpy()
            
            # Unnormalize predictions
            lstm_out_unnorm = lstm_out * temp_std + temp_mean
            trans_out_unnorm = trans_out * temp_std + temp_mean
            
            lstm_preds_12.extend(lstm_out_unnorm)
            trans_preds_24.extend(trans_out_unnorm)
            actual_temps_12.extend(actual_12)
            actual_temps_24.extend(actual_24)
            
    lstm_preds_12 = np.array(lstm_preds_12)
    trans_preds_24 = np.array(trans_preds_24)
    actual_temps_12 = np.array(actual_temps_12)
    actual_temps_24 = np.array(actual_temps_24)
    
    # 5. Compute Metrics on the shared 12-hour forecast window
    # Take first 12 hours of transformer predictions to compare directly with LSTM
    trans_preds_12 = trans_preds_24[:, :12]
    
    def calculate_metrics(pred, actual):
        mae = np.mean(np.abs(pred - actual))
        mse = np.mean((pred - actual) ** 2)
        
        # Huber Loss calculation (delta = 1.0)
        error = pred - actual
        abs_error = np.abs(error)
        huber = np.where(abs_error <= 1.0, 0.5 * (error ** 2), abs_error - 0.5)
        huber_loss = np.mean(huber)
        
        return huber_loss, mae, mse
        
    huber_lstm, mae_lstm, mse_lstm = calculate_metrics(lstm_preds_12, actual_temps_12)
    huber_trans, mae_trans, mse_trans = calculate_metrics(trans_preds_12, actual_temps_12)
    
    # Also calculate 24h metrics for Transformer
    huber_trans_24, mae_trans_24, mse_trans_24 = calculate_metrics(trans_preds_24, actual_temps_24)
    
    # Write metrics to file
    metrics_str = f"""=====================================================
WEATHER FORECASTING COMPARISON STUDY (TEST SPLIT)
=====================================================
Evaluation on same test window of size {len(indices)} samples.
All metric values are computed using unnormalized values (Celsius degrees).

1. SHARED 12-HOUR FORECAST HORIZON:
-----------------------------------------------------
LSTM Model:
  - Huber Loss (delta=1.0): {huber_lstm:.6f}
  - Mean Absolute Error (MAE): {mae_lstm:.6f} °C
  - Mean Squared Error (MSE):  {mse_lstm:.6f} (°C)²

Transformer Model:
  - Huber Loss (delta=1.0): {huber_trans:.6f}
  - Mean Absolute Error (MAE): {mae_trans:.6f} °C
  - Mean Squared Error (MSE):  {mse_trans:.6f} (°C)²

2. TRANSFORMER 24-HOUR FORECAST HORIZON:
-----------------------------------------------------
Transformer Model (Full 24h):
  - Huber Loss (delta=1.0): {huber_trans_24:.6f}
  - Mean Absolute Error (MAE): {mae_trans_24:.6f} °C
  - Mean Squared Error (MSE):  {mse_trans_24:.6f} (°C)²
=====================================================
"""
    
    metrics_path = os.path.join(script_dir, "comparison_metrics.txt")
    with open(metrics_path, "w") as f:
        f.write(metrics_str)
    print(metrics_str)
    print(f"Metrics saved to: {metrics_path}")
    
    # 6. Generate Plot on a selected test window
    # Pick a random sample or a specific sample in the test set to plot
    # Let's pick a middle window from the evaluation indices for stable display
    plot_idx = len(indices) // 2
    
    actual_plot_24 = actual_temps_24[plot_idx]
    lstm_plot_12 = lstm_preds_12[plot_idx]
    trans_plot_24 = trans_preds_24[plot_idx]
    
    # Create the comparison plot
    plt.figure(figsize=(10, 6))
    
    # X-axis time marks
    time_steps_24 = np.arange(1, 25)
    time_steps_12 = np.arange(1, 13)
    
    plt.plot(time_steps_24, actual_plot_24, label="Actual Temperature", color="black", linewidth=2.5, marker='o')
    plt.plot(time_steps_12, lstm_plot_12, label="LSTM 12h Forecast", color="crimson", linestyle="--", linewidth=2, marker='s')
    plt.plot(time_steps_24, trans_plot_24, label="Transformer 24h Forecast", color="dodgerblue", linestyle="--", linewidth=2, marker='^')
    
    plt.xlabel("Forecast Hour Ahead")
    plt.ylabel("Temperature (°C)")
    plt.title(f"Comparison of Temperature Forecasts (Test Sample #{plot_idx})")
    plt.xticks(time_steps_24)
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend()
    
    # Add metrics summary box on the plot
    textstr = '\n'.join((
        r'$\bf{LSTM\ (12h):}$',
        f'MAE: {mae_lstm:.2f}°C',
        f'MSE: {mse_lstm:.2f}',
        r'$\bf{Transformer\ (12h):}$',
        f'MAE: {mae_trans:.2f}°C',
        f'MSE: {mse_trans:.2f}'
    ))
    props = dict(boxstyle='round', facecolor='wheat', alpha=0.5)
    plt.gca().text(0.05, 0.05, textstr, transform=plt.gca().transAxes, fontsize=10,
            verticalalignment='bottom', bbox=props)
            
    plt.tight_layout()
    plot_path = os.path.join(script_dir, "comparison_plot.png")
    plt.savefig(plot_path, dpi=150)
    plt.close()
    print(f"Comparison plot saved to: {plot_path}")

if __name__ == "__main__":
    main()
