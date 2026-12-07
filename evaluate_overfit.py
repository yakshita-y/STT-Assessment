
import os
import torch
from torch.utils.data import DataLoader

from dataset import LibriSpeechDataset, collate_fn
from model import SpeechRecognitionModel
from decoder import greedy_decoder


# =====================================================
# 1. CONFIGURATION
# =====================================================

DEVICE = torch.device("cpu")

CHECKPOINT_PATH = "models/overfit_best.pth"
OUTPUT_DIR = "outputs"
PREDICTIONS_PATH = os.path.join(
    OUTPUT_DIR,
    "predictions.txt"
)

BATCH_SIZE = 2
NUM_CLASSES = 29
HIDDEN_SIZE = 128
BLANK_ID = 0

os.makedirs(OUTPUT_DIR, exist_ok=True)


# =====================================================
# 2. EDIT DISTANCE
# =====================================================

def edit_distance(reference, hypothesis):

    rows = len(reference) + 1
    cols = len(hypothesis) + 1

    dp = [
        [0] * cols
        for _ in range(rows)
    ]

    for i in range(rows):
        dp[i][0] = i

    for j in range(cols):
        dp[0][j] = j

    for i in range(1, rows):

        for j in range(1, cols):

            if reference[i - 1] == hypothesis[j - 1]:
                cost = 0
            else:
                cost = 1

            dp[i][j] = min(
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
                dp[i - 1][j - 1] + cost
            )

    return dp[-1][-1]


# =====================================================
# 3. CHARACTER ERROR RATE
# =====================================================

def calculate_cer(references, hypotheses):

    total_errors = 0
    total_characters = 0

    for reference, hypothesis in zip(
        references,
        hypotheses
    ):

        total_errors += edit_distance(
            reference,
            hypothesis
        )

        total_characters += len(reference)

    if total_characters == 0:
        return 0.0

    return 100.0 * total_errors / total_characters


# =====================================================
# 4. LOAD CHECKPOINT AND DATASET
# =====================================================

def main():

    print("=" * 65)
    print("SPEECH RECOGNITION - OVERFITTING EVALUATION")
    print("=" * 65)

    print("\nUsing device:", DEVICE)

    if not os.path.exists(CHECKPOINT_PATH):
        raise FileNotFoundError(
            f"Checkpoint not found: {CHECKPOINT_PATH}"
        )

    print("\nLoading best checkpoint...")

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=False
    )

    dataset = LibriSpeechDataset(
        root="data",
        max_samples=10
    )

    # Reuse the exact recordings used during training.
    if "selected_indices" in checkpoint:
        dataset.indices = checkpoint["selected_indices"]

    evaluation_loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=0
    )

    print("\nEvaluation recordings:", len(dataset))


    # =================================================
    # 5. INITIALIZE MODEL
    # =================================================

    model = SpeechRecognitionModel(
        num_classes=NUM_CLASSES,
        hidden_size=HIDDEN_SIZE
    ).to(DEVICE)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    print("Model checkpoint loaded successfully.")
    print("Checkpoint epoch:", checkpoint["epoch"])


    # =================================================
    # 6. RUN INFERENCE
    # =================================================

    references = []
    predictions = []

    print("\nRunning inference...")

    with torch.no_grad():

        for batch in evaluation_loader:

            features, targets, input_lengths, target_lengths, transcripts = batch

            features = features.to(DEVICE)

            logits, output_lengths = model(
                features,
                input_lengths
            )

            # Decode only valid output frames.
            decoded_texts = greedy_decoder(
                logits,
                blank_id=BLANK_ID,
                output_lengths=output_lengths
            )

            references.extend(transcripts)
            predictions.extend(decoded_texts)


    # =================================================
    # 7. CALCULATE FINAL METRICS
    # =================================================

    cer = calculate_cer(
        references,
        predictions
    )

    exact_matches = sum(
        reference == prediction
        for reference, prediction in zip(
            references,
            predictions
        )
    )


    # =================================================
    # 8. PRINT TRANSCRIPT COMPARISON
    # =================================================

    print("\n" + "=" * 65)
    print("TRANSCRIPT COMPARISON")
    print("=" * 65)

    for index, (reference, prediction) in enumerate(
        zip(references, predictions),
        start=1
    ):

        errors = edit_distance(
            reference,
            prediction
        )

        print(f"\nRecording {index}")
        print("Actual:   ", reference)
        print("Predicted:", prediction)
        print("Errors:", errors)
        print("Exact match:", reference == prediction)


    # =================================================
    # 9. FINAL RESULTS
    # =================================================

    print("\n" + "=" * 65)
    print("FINAL OVERFITTING EVALUATION")
    print("=" * 65)

    print("Checkpoint epoch:", checkpoint["epoch"])
    print(f"Character Error Rate: {cer:.2f}%")

    print(
        "Exact transcript matches:",
        f"{exact_matches}/{len(references)}"
    )


    # =================================================
    # 10. SAVE RESULTS TO TEXT FILE
    # =================================================

    with open(
        PREDICTIONS_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(
            "SPEECH RECOGNITION - OVERFITTING EVALUATION\n"
        )

        file.write("=" * 65 + "\n\n")

        file.write(
            f"Checkpoint epoch: {checkpoint['epoch']}\n"
        )

        file.write(
            f"Character Error Rate: {cer:.2f}%\n"
        )

        file.write(
            f"Exact transcript matches: "
            f"{exact_matches}/{len(references)}\n"
        )

        file.write(
            f"Number of recordings: {len(references)}\n\n"
        )

        file.write("TRANSCRIPT COMPARISON\n")
        file.write("=" * 65 + "\n")

        for index, (reference, prediction) in enumerate(
            zip(references, predictions),
            start=1
        ):

            file.write(f"\nRecording {index}\n")
            file.write(f"Actual:    {reference}\n")
            file.write(f"Predicted: {prediction}\n")
            file.write(
                f"Exact match: {reference == prediction}\n"
            )

            file.write(
                f"Edit distance: "
                f"{edit_distance(reference, prediction)}\n"
            )

    print("\nPredictions saved to:", PREDICTIONS_PATH)

    print("\nEvaluation completed successfully.")


# =====================================================
# 11. EXECUTION
# =====================================================

if __name__ == "__main__":
    main()
