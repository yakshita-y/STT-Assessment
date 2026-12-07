
from operator import index
import os
from random import sample
import torch
import torch.nn.functional as F
import torchaudio
from torch.utils.data import Dataset

from tokenizer import CharacterTokenizer
from preprocess import (
    create_mel_transforms,
    preprocess_audio
)


class LibriSpeechDataset(Dataset):

    def __init__(
        self,
        root="data",
        max_samples=10
    ):

        # Load the already downloaded dataset
        self.dataset = torchaudio.datasets.LIBRISPEECH(
            root=root,
            url="dev-clean",
            download=False
        )

        self.tokenizer = CharacterTokenizer()

        self.mel_transform, self.amplitude_to_db = (
            create_mel_transforms()
        )

        # -----------------------------------------
        # Select recordings from different speakers
        # -----------------------------------------

        all_indices = list(range(len(self.dataset)))

        selected_indices = []
        selected_speakers = set()

        # LibriSpeech paths contain:
        # speaker_id / chapter_id / utterance_id.flac

        for index in range(len(self.dataset)):

    # LibriSpeech returns speaker_id as the fourth item
    # in each dataset sample.
            sample = self.dataset[index]

            speaker_id = str(sample[3])

            if speaker_id not in selected_speakers:

                selected_speakers.add(speaker_id)
                selected_indices.append(index)

            if len(selected_indices) >= max_samples:
                break

        # Fallback if the dataset has fewer unique speakers
        # than the requested number of samples.
        if len(selected_indices) < max_samples:

            for index in all_indices:

                if index not in selected_indices:
                    selected_indices.append(index)

                if len(selected_indices) >= max_samples:
                    break

        self.indices = selected_indices

        print("\nDataset initialized")
        print("-------------------")
        print("Total available recordings:", len(self.dataset))
        print("Selected recordings:", len(self.indices))
        print("Distinct speakers:", len(selected_speakers))

    def __len__(self):

        return len(self.indices)

    def __getitem__(self, index):

        actual_index = self.indices[index]

        waveform, sample_rate, transcript, *_ = (
            self.dataset[actual_index]
        )

        # Normalize transcript before encoding
        transcript = self.tokenizer.normalize(transcript)

        # Convert audio into normalized Mel features
        mel = preprocess_audio(
            waveform,
            sample_rate,
            self.mel_transform,
            self.amplitude_to_db
        )

        # Convert transcript into character IDs
        target = self.tokenizer.encode(transcript)

        return (
            mel,
            torch.tensor(target, dtype=torch.long),
            transcript
        )


# -----------------------------------------
# Batch collation
# -----------------------------------------

def collate_fn(batch):

    features = []
    targets = []
    transcripts = []

    input_lengths = []
    target_lengths = []

    for mel, target, transcript in batch:

        features.append(mel)
        targets.append(target)
        transcripts.append(transcript)

        input_lengths.append(mel.shape[-1])
        target_lengths.append(len(target))

    # Find longest audio sequence in the batch
    max_input_length = max(input_lengths)

    padded_features = []

    for mel in features:

        padding_length = max_input_length - mel.shape[-1]

        padded_mel = F.pad(
            mel,
            (0, padding_length)
        )

        padded_features.append(padded_mel)

    # Shape: [batch_size, 1, 80, max_time]
    padded_features = torch.stack(padded_features)

    # CTC expects concatenated targets
    concatenated_targets = torch.cat(targets)

    return (
        padded_features,
        concatenated_targets,
        torch.tensor(input_lengths, dtype=torch.long),
        torch.tensor(target_lengths, dtype=torch.long),
        transcripts
    )
