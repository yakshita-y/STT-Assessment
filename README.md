# Speech-to-Text Recognition Using PyTorch

A custom Speech-to-Text (STT) system built using PyTorch and the LibriSpeech dataset. The project implements audio preprocessing, character-level tokenization, a CNN-BiLSTM architecture, CTC loss, and a custom greedy decoder.

## Project Objective

The primary objective is to build a custom speech recognition model and demonstrate its ability to overfit a small set of training recordings, as required by the assessment.

## Dataset

- **Dataset:** LibriSpeech
- **Subset:** dev-clean
- **Total available recordings:** 2,703
- **Selected recordings:** 10
- **Distinct speakers:** 10

The model is trained and evaluated on the same 10 selected recordings for the overfitting experiment.

### Dataset Setup

The dataset is not included in this repository because of its size.

Download and extract the LibriSpeech `dev-clean` subset. Place the extracted `LibriSpeech` directory inside a `data/` directory at the project root.

Expected structure:

```text
project/
├── data/
│   └── LibriSpeech/
│       └── dev-clean/
│           ├── SPEAKER_ID/
│           └── ...
├── dataset.py
└── ...
```

The dataset loader uses `download=False`, so the dataset must already be downloaded and extracted before running the scripts.

## Audio Preprocessing

- Resampling to 16 kHz.
- Mel-spectrogram extraction.
- FFT size: 400.
- Window length: 400.
- Hop length: 160.
- Number of Mel frequency bins: 80.
- Power spectrogram converted to decibels.
- Mel features normalized.

## Character-Level Tokenization

The tokenizer converts transcripts into character IDs.

- Characters: A–Z
- Space character
- Apostrophe
- CTC blank token
- Total output classes: 29

Transcripts are normalized to uppercase before encoding.

## Model Architecture

The custom model consists of:

1. Two convolutional feature extraction layers.
2. Batch normalization and ReLU activation.
3. Temporal downsampling through convolutional strides.
4. A two-layer bidirectional LSTM.
5. A fully connected character classification layer.

The model predicts character probabilities at each output time step.

## Training Configuration

| Parameter | Value |
|---|---|
| Framework | PyTorch |
| Batch size | 2 |
| Epochs | 300 |
| Learning rate | 0.001 |
| Optimizer | Adam |
| Loss function | CTC Loss |
| LSTM hidden size | 128 |
| Device | CPU |

The best checkpoint was saved as `models/overfit_best.pth`.

## Decoding

A custom greedy decoder performs:

1. Argmax selection over character probabilities.
2. Collapse of consecutive repeated predictions.
3. Removal of CTC blank tokens.
4. Conversion of character IDs into text.

Valid output lengths are used to exclude padded time steps during evaluation.

## Results

The best checkpoint was obtained at epoch 153.

| Metric | Result |
|---|---:|
| Best checkpoint epoch | 153 |
| Final evaluation CER | 0.00% |
| Exact transcript matches | 10/10 |
| Evaluation recordings | 10 |

The corrected evaluation successfully reproduced all 10 selected training transcripts. Detailed comparisons are available in `outputs/predictions.txt`.

Training loss and historical training CER plots are available in the `outputs/` directory. The CER plot reflects the original training-time decoder calculations before the padded-output-length correction. The final 0.00% result comes from the corrected checkpoint evaluation.

## Important Limitation

The 0.00% CER is an intentional overfitting result on the same 10 recordings used for training. It does not demonstrate generalization to unseen recordings or represent production-level speech recognition performance.

## Installation

Create and activate a Python virtual environment, then install dependencies:

```bash
pip install -r requirements.txt
```

Ensure the LibriSpeech `dev-clean` dataset is placed in the expected `data/LibriSpeech/` directory.

## Running the Project

Train the model:

```bash
python train.py
```

Evaluate the saved checkpoint:

```bash
python evaluate_overfit.py
```

Regenerate training graphs:

```bash
python plot_training.py
```

## Repository Structure

```text
STT_Assessment_Submission/
├── README.md
├── requirements.txt
├── .gitignore
├── dataset.py
├── preprocess.py
├── tokenizer.py
├── model.py
├── decoder.py
├── train.py
├── evaluate_overfit.py
├── plot_training.py
├── models/
│   └── overfit_best.pth
└── outputs/
    ├── overfit_training_history.csv
    ├── predictions.txt
    ├── training_loss.png
    └── training_cer.png
```