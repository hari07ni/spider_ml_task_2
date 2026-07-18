# SPML Induction - Task 2: Base ML Task

This repository contains the complete implementation for the **Base ML Task** of the SPML Induction (Task 2). It satisfies all requirements across Levels 1, 2, and 3, focusing on implementing fundamental deep learning architectures from scratch.

---

## 📂 Repository Structure

The submission is organized in accordance with the requested structure:

```
Task2_Submission/
├── README.md                  # Comprehensive project documentation
├── verify_models.py           # Verification script for local model forward passes
└── Base_ML/
    ├── Level_1_ResNet/
    │   ├── code/
    │   │   ├── model.py       # Custom ResNet model & ResidualBlock
    │   │   ├── train.py       # CIFAR-10 training & evaluation script
    │   │   └── level1_resnet.ipynb # Step-by-step Jupyter Notebook
    │   ├── model_weights/     # Directory for trained ResNet weights (.pth)
    │   └── outputs/           # Training curves, confusion matrix, and reports
    │
    ├── Level_2_LSTM/
    │   ├── code/
    │   │   ├── model.py       # Custom LSTM cell and stacked model from scratch
    │   │   ├── train.py       # Jena Climate downsampling & LSTM training loop
    │   │   └── level2_lstm.ipynb # Step-by-step Jupyter Notebook
    │   ├── model_weights/     # Directory for trained LSTM weights (.pth)
    │   └── outputs/           # Training curves and regression visualizations
    │
    ├── Level_3_Transformer/
    │   ├── code/
    │   │   ├── model.py       # Sinusoidal positional encoding & Transformer model
    │   │   ├── train.py       # Transformer time-series training loop
    │   │   └── level3_transformer.ipynb # Step-by-step Jupyter Notebook
    │   ├── model_weights/     # Directory for trained Transformer weights (.pth)
    │   └── outputs/           # Training curves and regression visualizations
    │
    ├── compare.py             # Evaluation & comparison plot script
    ├── comparison_plot.png    # Unified visual forecast comparison
    └── comparison_metrics.txt # Comparative Huber Loss, MAE, MSE on test window
```

---

## 🧠 Architectural Implementation Details

### Level 1: Custom ResNet (CIFAR-10 Image Classification)
* **Custom Residual Block:** Developed manually inside `Base_ML/Level_1_ResNet/code/model.py`. It uses a residual skip connection: `out = out + shortcut(x)`. If there is a channel depth or spatial size mismatch, the shortcut is projected via a $1\times 1$ Conv2d layer combined with Batch Normalization.
* **Architecture Constraints Met:**
  * Uses exactly **3 residual stages** (conforming to the 2 to 4 range).
  * Contains **2 residual blocks per stage** (conforming to the 1 to 3 range).
  * Employs **increasing channel depths** across stages ($64 \rightarrow 128 \rightarrow 256$).
  * Employs **Global Average Pooling** (`nn.AdaptiveAvgPool2d((1, 1))`) right before the final linear classifier to be spatial-dimension agnostic.

### Level 2: Custom LSTM (Weather Forecasting)
* **LSTM Cell from Scratch:** Developed in `Base_ML/Level_2_LSTM/code/model.py` without using `nn.LSTM` or `nn.RNN`. The gates are implemented manually:
  * **Input Gate:** $i_t = \sigma(W_{ii} x_t + b_{ii} + W_{hi} h_{t-1} + b_{hi})$
  * **Forget Gate:** $f_t = \sigma(W_{if} x_t + b_{if} + W_{hf} h_{t-1} + b_{hf})$
  * **Candidate Cell State:** $g_t = \tanh(W_{ig} x_t + b_{ig} + W_{hg} h_{t-1} + b_{hg})$
  * **Output Gate:** $o_t = \sigma(W_{io} x_t + b_{io} + W_{ho} h_{t-1} + b_{ho})$
  * **Cell State Update:** $c_t = f_t \odot c_{t-1} + i_t \odot g_t$
  * **Hidden State Update:** $h_t = o_t \odot \tanh(c_t)$
* **Data Downsampling:** Preprocesses the original 10-minute Jena Climate Dataset to hourly readings by taking the mean of every 6 consecutive readings (`groupby(df.index // 6).mean()`), rather than simple index-skipping (`df.iloc[::6]`), ensuring signal preservation.
* **Horizon & Constraints Met:**
  * **Lookback:** Previous 72 hours (sequence length of 72).
  * **Forecast:** Next 12 hours (temperature forecasting vector of size 12).
  * **Hidden Dimension:** 64 channels (within the 32 to 256 range).
  * **Layers:** 2 stacked Custom LSTM layers (maximum constraint).

### Level 3: Transformer Time-Series (Weather Forecasting)
* **Sinusoidal Positional Encoding:** Implemented manually in `Base_ML/Level_3_Transformer/code/model.py` and added to input projections:
  * $PE_{(pos, 2i)} = \sin\left(\frac{pos}{10000^{2i/d_{model}}}\right)$
  * $PE_{(pos, 2i+1)} = \cos\left(\frac{pos}{10000^{2i/d_{model}}}\right)$
* **Transformer Core:** Employs standard built-in PyTorch modules (`nn.TransformerEncoder` and `nn.TransformerEncoderLayer`) for multi-head attention and normalization.
* **Horizon & Constraints Met:**
  * **Lookback:** Previous 720 hours (sequence length of 720).
  * **Forecast:** Next 24 hours (temperature forecasting vector of size 24).
  * **Architecture:** Encoder-only.
  * **Hidden Dimension ($d_{model}$):** 64 channels (within the 64 to 128 range).
  * **Attention Heads:** 4 heads (conforming to the 2 or 4 limit).
  * **Encoder Layers:** 3 stacked layers (maximum constraint).

---

## 🛠️ Step-by-Step Execution Guide

### Prerequisite Checklist
Make sure your environment has PyTorch, pandas, numpy, scikit-learn, matplotlib, and seaborn installed:
```bash
pip install torch torchvision pandas numpy scikit-learn matplotlib seaborn
```

### 1. Verify Model Structures (Forward Passes)
Run the root verification script to confirm that the custom ResNet, Custom LSTM, and Transformer model forward steps compute without errors:
```bash
python verify_models.py
```

### 2. Fast Verification Run (Low Computational Cost)
To verify the data loaders and training logic quickly without waiting hours for complete model training:
```bash
# Level 1: Custom ResNet
python Base_ML/Level_1_ResNet/code/train.py --fast

# Level 2: Custom LSTM
python Base_ML/Level_2_LSTM/code/train.py --fast

# Level 3: Transformer
python Base_ML/Level_3_Transformer/code/train.py --fast
```

### 3. Full Training Runs
To train models fully and output the final weights and plots:
```bash
# Train ResNet (CIFAR-10 classification)
python Base_ML/Level_1_ResNet/code/train.py --epochs 15 --batch_size 64

# Train LSTM (Jena Climate hourly forecasting)
python Base_ML/Level_2_LSTM/code/train.py --epochs 10 --batch_size 128

# Train Transformer (Jena Climate hourly forecasting)
python Base_ML/Level_3_Transformer/code/train.py --epochs 10 --batch_size 128
```

### 4. Run Comparison Study
Once both weather forecasting models (Level 2 & Level 3) have been trained and weights saved, execute the comparison pipeline to generate performance metrics and a forecast plot on the same test window:
```bash
python Base_ML/compare.py
```
This produces:
* **`Base_ML/comparison_plot.png`**: Plot overlays showing the actual temperature vs. predictions for both LSTM and Transformer models on a shared test split window.
* **`Base_ML/comparison_metrics.txt`**: Metrics evaluating both models on the first 12 hours of predictions using Huber Loss, MAE, and MSE in unnormalized Celsius degrees.
