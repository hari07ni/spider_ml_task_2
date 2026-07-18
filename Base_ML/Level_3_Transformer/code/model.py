import torch
import torch.nn as nn
import math

class SinusoidalPositionalEncoding(nn.Module):
    """
    A manually implemented Sinusoidal Positional Encoding layer for time-series.
    Formula:
    PE(pos, 2i) = sin(pos / 10000^(2i/d_model))
    PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
    """
    def __init__(self, d_model, max_len=1000):
        super(SinusoidalPositionalEncoding, self).__init__()
        self.d_model = d_model
        
        # Compute the positional encodings once in log space.
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        pe = pe.unsqueeze(0) # Shape: (1, max_len, d_model)
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x shape: (batch_size, seq_len, d_model)
        seq_len = x.size(1)
        # Add the positional encoding up to seq_len
        x = x + self.pe[:, :seq_len, :]
        return x

class TransformerForecaster(nn.Module):
    """
    An encoder-only Transformer for weather forecasting.
    Constraints satisfied:
    - Encoder-only architecture (using nn.TransformerEncoder)
    - Hidden dimension d_model between 64 and 128 (default: 64)
    - 2 or 4 attention heads (default: 4)
    - Maximum 3 encoder layers (default: 3)
    """
    def __init__(self, input_size, d_model=64, nhead=4, num_layers=3, output_size=24, dim_feedforward=128, dropout=0.1):
        super(TransformerForecaster, self).__init__()
        self.d_model = d_model
        
        # Projection layer: maps raw weather features to the transformer's hidden dimension
        self.input_projection = nn.Linear(input_size, d_model)
        
        # Manually implemented positional encoding
        self.pos_encoder = SinusoidalPositionalEncoding(d_model)
        
        # Built-in Transformer components
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Output fully connected projection head (maps mean representation to forecast window size)
        self.fc = nn.Linear(d_model, output_size)

    def forward(self, x):
        # x shape: (batch_size, seq_len, input_size)
        
        # 1. Project input features to d_model channels
        x = self.input_projection(x) # (batch_size, seq_len, d_model)
        
        # 2. Add custom sinusoidal positional encoding
        x = self.pos_encoder(x) # (batch_size, seq_len, d_model)
        
        # 3. Pass through the Transformer encoder layers
        out = self.transformer_encoder(x) # (batch_size, seq_len, d_model)
        
        # 4. Global pooling: average representations across time steps
        out_pooled = out.mean(dim=1) # (batch_size, d_model)
        
        # 5. Final linear regression mapping to the output forecast size
        out_forecast = self.fc(out_pooled) # (batch_size, output_size)
        
        return out_forecast
