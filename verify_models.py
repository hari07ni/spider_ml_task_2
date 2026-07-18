import torch
import sys
import os

def test_resnet():
    print("--------------------------------------------------")
    print("Testing Level 1: Custom ResNet...")
    sys.path.append(os.path.join("Base_ML", "Level_1_ResNet", "code"))
    try:
        from model import CustomResNet, ResidualBlock
        
        # Test residual block
        block = ResidualBlock(in_channels=64, out_channels=128, stride=2)
        x_block = torch.randn(2, 64, 32, 32)
        out_block = block(x_block)
        print(f"  ResidualBlock(64 -> 128, stride=2) forward output: {out_block.shape} (Expected: [2, 128, 16, 16])")
        assert out_block.shape == (2, 128, 16, 16), "ResidualBlock output shape mismatch!"
        
        # Test full ResNet
        model = CustomResNet(num_classes=10)
        x = torch.randn(2, 3, 32, 32)
        out = model(x)
        print(f"  CustomResNet forward output: {out.shape} (Expected: [2, 10])")
        assert out.shape == (2, 10), "CustomResNet output shape mismatch!"
        print("  Level 1 ResNet test PASSED.")
    except Exception as e:
        print(f"  Level 1 ResNet test FAILED with error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        if os.path.join("Base_ML", "Level_1_ResNet", "code") in sys.path:
            sys.path.remove(os.path.join("Base_ML", "Level_1_ResNet", "code"))

def test_lstm():
    print("--------------------------------------------------")
    print("Testing Level 2: Custom LSTM Weather Forecaster...")
    sys.path.append(os.path.join("Base_ML", "Level_2_LSTM", "code"))
    try:
        from model import CustomLSTMCell, LSTMForecaster
        
        # Test Custom LSTM cell
        cell = CustomLSTMCell(input_size=14, hidden_size=64)
        x_cell = torch.randn(2, 14)
        h_prev = torch.zeros(2, 64)
        c_prev = torch.zeros(2, 64)
        h_next, c_next = cell(x_cell, h_prev, c_prev)
        print(f"  CustomLSTMCell forward output: h_next={h_next.shape}, c_next={c_next.shape} (Expected: both [2, 64])")
        assert h_next.shape == (2, 64) and c_next.shape == (2, 64), "LSTM cell output shape mismatch!"
        
        # Test full LSTM forecaster (seq_len=72, output=12)
        model = LSTMForecaster(input_size=14, hidden_size=64, num_layers=2, output_size=12)
        x = torch.randn(2, 72, 14)
        out = model(x)
        print(f"  LSTMForecaster forward output: {out.shape} (Expected: [2, 12])")
        assert out.shape == (2, 12), "LSTMForecaster output shape mismatch!"
        print("  Level 2 LSTM test PASSED.")
    except Exception as e:
        print(f"  Level 2 LSTM test FAILED with error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        if os.path.join("Base_ML", "Level_2_LSTM", "code") in sys.path:
            sys.path.remove(os.path.join("Base_ML", "Level_2_LSTM", "code"))

def test_transformer():
    print("--------------------------------------------------")
    print("Testing Level 3: Transformer Weather Forecaster...")
    sys.path.append(os.path.join("Base_ML", "Level_3_Transformer", "code"))
    try:
        from model import TransformerForecaster, SinusoidalPositionalEncoding
        
        # Test positional encoding
        pe = SinusoidalPositionalEncoding(d_model=64, max_len=100)
        x_pe = torch.randn(2, 50, 64)
        out_pe = pe(x_pe)
        print(f"  SinusoidalPositionalEncoding output: {out_pe.shape} (Expected: [2, 50, 64])")
        assert out_pe.shape == (2, 50, 64), "PositionalEncoding output shape mismatch!"
        
        # Test full Transformer forecaster (seq_len=720, output=24)
        model = TransformerForecaster(input_size=14, d_model=64, nhead=4, num_layers=3, output_size=24)
        x = torch.randn(2, 720, 14)
        out = model(x)
        print(f"  TransformerForecaster forward output: {out.shape} (Expected: [2, 24])")
        assert out.shape == (2, 24), "TransformerForecaster output shape mismatch!"
        print("  Level 3 Transformer test PASSED.")
    except Exception as e:
        print(f"  Level 3 Transformer test FAILED with error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        if os.path.join("Base_ML", "Level_3_Transformer", "code") in sys.path:
            sys.path.remove(os.path.join("Base_ML", "Level_3_Transformer", "code"))

if __name__ == "__main__":
    print("Running Model Verification Tests...")
    test_resnet()
    test_lstm()
    test_transformer()
    print("--------------------------------------------------")
    print("All checks completed.")
