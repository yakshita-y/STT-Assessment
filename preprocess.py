
import os
import torch
import torchaudio
import matplotlib.pyplot as plt


# -----------------------------------------
# Configuration
# -----------------------------------------

TARGET_SAMPLE_RATE = 16000

N_FFT = 400
WIN_LENGTH = 400
HOP_LENGTH = 160
N_MELS = 80


# -----------------------------------------
# Create Mel-spectrogram transforms
# -----------------------------------------

def create_mel_transforms():

    mel_transform = torchaudio.transforms.MelSpectrogram(
        sample_rate=TARGET_SAMPLE_RATE,
        n_fft=N_FFT,
        win_length=WIN_LENGTH,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS,
        power=2.0
    )

    amplitude_to_db = torchaudio.transforms.AmplitudeToDB(
        stype="power"
    )

    return mel_transform, amplitude_to_db


# -----------------------------------------
# Audio preprocessing
# -----------------------------------------

def preprocess_audio(
    waveform,
    sample_rate,
    mel_transform,
    amplitude_to_db
):

    # Convert audio to mono if necessary
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)

    # Resample audio to 16 kHz
    if sample_rate != TARGET_SAMPLE_RATE:

        resampler = torchaudio.transforms.Resample(
            orig_freq=sample_rate,
            new_freq=TARGET_SAMPLE_RATE
        )

        waveform = resampler(waveform)

    # Extract Mel-spectrogram
    mel = mel_transform(waveform)

    # Convert power values to decibels
    mel = amplitude_to_db(mel)

    # Normalize the Mel-spectrogram
    mel = (mel - mel.mean()) / (mel.std() + 1e-8)

    return mel


# -----------------------------------------
# Standalone preprocessing demonstration
# -----------------------------------------

def main():

    print("Loading LibriSpeech dataset...")

    dataset = torchaudio.datasets.LIBRISPEECH(
        root="data",
        url="dev-clean",
        download=False
    )

    waveform, sample_rate, transcript, *_ = dataset[0]

    mel_transform, amplitude_to_db = create_mel_transforms()

    mel = preprocess_audio(
        waveform,
        sample_rate,
        mel_transform,
        amplitude_to_db
    )

    print("\nPreprocessing Results")
    print("---------------------")
    print("Original sample rate:", sample_rate)
    print("Processed sample rate:", TARGET_SAMPLE_RATE)
    print("Transcript:", transcript)
    print("Waveform shape:", waveform.shape)
    print("Mel-spectrogram shape:", mel.shape)
    print("Mel mean:", mel.mean().item())
    print("Mel standard deviation:", mel.std().item())

    os.makedirs("outputs", exist_ok=True)

    mel_np = mel.squeeze().numpy()

    plt.figure(figsize=(12, 5))

    plt.imshow(
        mel_np,
        origin="lower",
        aspect="auto",
        cmap="magma"
    )

    plt.title("Normalized Mel-Spectrogram")
    plt.xlabel("Time Frames")
    plt.ylabel("Mel Frequency Bins")
    plt.colorbar()

    plt.tight_layout()

    plt.savefig(
        "outputs/sample_mel.png",
        dpi=150
    )

    plt.close()

    print("\nSaved visualization to outputs/sample_mel.png")
    print("Preprocessing completed successfully!")


if __name__ == "__main__":
    main()
