import torch
import torch.nn as nn
import math

class CustomLSTMCell(nn.Module):
    """
    A custom LSTM Cell implemented from scratch.
    Implements:
    - Input gate: i_t
    - Forget gate: f_t
    - Output gate: o_t
    - Candidate cell state: g_t
    - Cell state update: c_t
    - Hidden state update: h_t
    """
    def __init__(self, input_size, hidden_size):
        super(CustomLSTMCell, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        
        # Gates: input (i), forget (f), candidate cell (g), output (o)
        # Combine weights for efficiency: input-to-hidden and hidden-to-hidden
        self.x2h = nn.Linear(input_size, 4 * hidden_size, bias=True)
        self.h2h = nn.Linear(hidden_size, 4 * hidden_size, bias=True)
        
        self.reset_parameters()

    def reset_parameters(self):
        stdv = 1.0 / math.sqrt(self.hidden_size)
        for weight in self.parameters():
            nn.init.uniform_(weight, -stdv, stdv)

    def forward(self, x, h_prev, c_prev):
        # x: (batch_size, input_size)
        # h_prev: (batch_size, hidden_size)
        # c_prev: (batch_size, hidden_size)
        
        # Linear projections
        gates = self.x2h(x) + self.h2h(h_prev) # (batch_size, 4 * hidden_size)
        
        # Split into individual gate inputs
        i_gate, f_gate, g_gate, o_gate = gates.chunk(4, dim=1)
        
        # Apply activation functions
        i = torch.sigmoid(i_gate)
        f = torch.sigmoid(f_gate)
        g = torch.tanh(g_gate)
        o = torch.sigmoid(o_gate)
        
        # Cell state update
        c_next = f * c_prev + i * g
        
        # Hidden state update
        h_next = o * torch.tanh(c_next)
        
        return h_next, c_next

class CustomLSTM(nn.Module):
    """
    Custom LSTM Network containing up to 2 stacked layers of CustomLSTMCell.
    """
    def __init__(self, input_size, hidden_size, num_layers=1):
        super(CustomLSTM, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        assert num_layers <= 2, "Architecture constraints: Maximum 2 stacked LSTM layers!"
        
        self.cells = nn.ModuleList()
        # First LSTM layer
        self.cells.append(CustomLSTMCell(input_size, hidden_size))
        # Optional second LSTM layer
        if num_layers == 2:
            self.cells.append(CustomLSTMCell(hidden_size, hidden_size))

    def forward(self, x, states=None):
        # x shape: (batch_size, seq_len, input_size)
        batch_size, seq_len, _ = x.size()
        device = x.device
        
        # Initialize hidden and cell states for all layers if not provided
        if states is None:
            h = [torch.zeros(batch_size, self.hidden_size, device=device) for _ in range(self.num_layers)]
            c = [torch.zeros(batch_size, self.hidden_size, device=device) for _ in range(self.num_layers)]
        else:
            h, c = states
            
        # Process the sequence step-by-step
        for t in range(seq_len):
            x_t = x[:, t, :] # (batch_size, input_size)
            
            # Layer 1
            h[0], c[0] = self.cells[0](x_t, h[0], c[0])
            
            # Layer 2 (if present)
            if self.num_layers == 2:
                h[1], c[1] = self.cells[1](h[0], h[1], c[1])
                
        # Return the final hidden state of the top layer
        return h[-1] # (batch_size, hidden_size)

class LSTMForecaster(nn.Module):
    """
    Forecasting model combining Custom LSTM and a fully-connected projection head.
    Predicts the next N_out hours of temperature values.
    """
    def __init__(self, input_size, hidden_size, num_layers=1, output_size=12):
        super(LSTMForecaster, self).__init__()
        self.lstm = CustomLSTM(input_size, hidden_size, num_layers)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        # x shape: (batch_size, seq_len, input_size)
        h_final = self.lstm(x) # (batch_size, hidden_size)
        out = self.fc(h_final) # (batch_size, output_size)
        return out
