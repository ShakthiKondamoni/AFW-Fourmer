# AFW-Fourmer

PyTorch implementation of the Fourier-based image restoration model used in the project.

## Main idea

The model combines:

- hierarchical encoder-decoder restoration
- MDTA attention
- Fourier Spatial Interaction
- Adaptive Frequency Weighting (AFW)
- Gated Feature Unit (GFU)
- Supervised Attention Blocks (SAB)
- Charbonnier reconstruction loss
- Fourier-domain consistency loss

The AFW module computes input-dependent channel weights and applies them
directly to the Fourier spectrum before inverse FFT reconstruction.

## Files

```text
afw-fourmer/
├── model.py
├── requirements.txt
├── data/
│   └── README.md
├── checkpoints/
│   └── .gitkeep
├── outputs/
│   └── .gitkeep
└── README.md
```

## Install

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

## Run

```bash
python model.py
```

The script contains the implemented model, loss functions, training loop,
evaluation utilities, and checkpoint helpers.

## Current reported experiment

Training after 100 epochs:

- Loss: 0.1904
- PSNR: 32.3101 dB

Test evaluation:

- Loss: 0.2221
- PSNR: 29.1034 dB

These values are the reported results from the original notebook and are
included for reproducibility/reference; they are not automatically
reproduced by running `model.py` without the dataset.

## Important

Do not upload proprietary, restricted, or very large datasets to GitHub.
Keep datasets outside the repository and document how to obtain them.

The original notebook used several Kaggle datasets. Dataset pairing,
splitting, preprocessing, and augmentation should be placed in a separate
`dataset.py` file before attempting a full clean-room reproduction.
