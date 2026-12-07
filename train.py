
import os
import csv
import torch
import torch.nn as nn

from torch.utils.data import DataLoader

from dataset import LibriSpeechDataset, collate_fn
from model import SpeechRecognitionModel
from decoder import greedy_decoder
from tokenizer import CharacterTokenizer


# =====================================================
# 1. CONFIGURATION
# =====================================================

BATCH_SIZE = 2
EPOCHS = 300
LEARNING_RATE = 0.001

NUM_CLASSES = 29
BLANK_ID = 0
HIDDEN_SIZE = 128

DEVICE = torch.device("cpu")

MODEL_DIR = "models"
OUTPUT_DIR = "outputs"

CHECKPOINT_PATH = os.path.join(
    MODEL_DIR,
    "overfit_best.pth"
)

HISTORY_PATH = os.path.join(
    OUTPUT_DIR,
    "overfit_training_history.csv"
)

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

torch.manual_seed(42)
torch.set_num_threads(2)


# =====================================================
# 2. CHARACTER ERROR RATE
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
# 3. EVALUATE TRAINING DATA
# =====================================================

def evaluate_training_data(model, loader):

    model.eval()

    references = []
    hypotheses = []

    with torch.no_grad():

        for features, targets, input_lengths, target_lengths, transcripts in loader:

            features = features.to(DEVICE)

            logits, output_lengths = model(
                features,
                input_lengths
            )

            predictions = greedy_decoder(
                logits,
                blank_id=BLANK_ID,
                output_lengths=output_lengths
            )

            references.extend(transcripts)
            hypotheses.extend(predictions)

    cer = calculate_cer(
        references,
        hypotheses
    )

    exact_matches = sum(
        ref == hyp
        for ref, hyp in zip(references, hypotheses)
    )

    return cer, exact_matches, references, hypotheses


# =====================================================
# 4. LOAD DATASET
# =====================================================

print("=" * 60)
print("SPEECH RECOGNITION - OVERFITTING EXPERIMENT")
print("=" * 60)

print("\nUsing device:", DEVICE)

dataset = LibriSpeechDataset(
    root="data",
    max_samples=10
)

train_loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    collate_fn=collate_fn,
    num_workers=0
)

evaluation_loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    collate_fn=collate_fn,
    num_workers=0
)

print("\nTraining recordings:", len(dataset))
print("Training batches:", len(train_loader))


# =====================================================
# 5. CHECK CTC ALIGNMENT FEASIBILITY
# =====================================================

print("\nChecking CTC alignment feasibility...")

tokenizer = CharacterTokenizer()

for index in range(len(dataset)):

    mel, target, transcript = dataset[index]

    input_length = mel.shape[-1]

    output_length = (input_length + 3) // 4

    # CTC requires extra time steps when adjacent
    # target characters are identical.
    repeated_characters = sum(
        target[i].item() == target[i - 1].item()
        for i in range(1, len(target))
    )

    minimum_required = len(target) + repeated_characters

    if output_length < minimum_required:

        raise ValueError(
            f"Recording {index} cannot be aligned by CTC. "
            f"Available frames: {output_length}, "
            f"required frames: {minimum_required}"
        )

print("All recordings satisfy the CTC alignment requirement.")


# =====================================================
# 6. INITIALIZE MODEL AND LOSS
# =====================================================

model = SpeechRecognitionModel(
    num_classes=NUM_CLASSES,
    hidden_size=HIDDEN_SIZE
).to(DEVICE)

criterion = nn.CTCLoss(
    blank=BLANK_ID,
    zero_infinity=False
)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

print("\nModel parameters:",
      sum(p.numel() for p in model.parameters()))

print("Optimizer: Adam")
print("Learning rate:", LEARNING_RATE)
print("Loss function: CTC")


# =====================================================
# 7. TRAINING HISTORY
# =====================================================

history = []

best_cer = float("inf")
best_loss = float("inf")

best_epoch = 0


# =====================================================
# 8. TRAINING LOOP
# =====================================================

print("\nStarting training...")
print("=" * 60)

for epoch in range(1, EPOCHS + 1):

    model.train()

    running_loss = 0.0
    batch_count = 0

    for batch in train_loader:

        features, targets, input_lengths, target_lengths, transcripts = batch

        features = features.to(DEVICE)
        targets = targets.to(DEVICE)

        optimizer.zero_grad()

        # Forward pass
        logits, output_lengths = model(
            features,
            input_lengths
        )

        # CTC expects [time, batch, classes]
        log_probs = torch.nn.functional.log_softmax(
            logits,
            dim=2
        ).transpose(0, 1)

        # CTC loss
        loss = criterion(
            log_probs,
            targets,
            output_lengths,
            target_lengths
        )

        if not torch.isfinite(loss):
            raise RuntimeError(
                f"Non-finite CTC loss at epoch {epoch}. "
                "Check the audio lengths and targets."
            )

        # Backpropagation
        loss.backward()

        # Prevent excessively large gradients
        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=5.0
        )

        optimizer.step()

        running_loss += loss.item()
        batch_count += 1

    epoch_loss = running_loss / batch_count

    # Evaluate on the same 10 training recordings
    cer, exact_matches, references, hypotheses = (
        evaluate_training_data(
            model,
            evaluation_loader
        )
    )

    history.append({
        "epoch": epoch,
        "training_loss": epoch_loss,
        "training_cer": cer,
        "exact_matches": exact_matches
    })

    # Save the best checkpoint using CER first,
    # then training loss as the tie-breaker.
    improved = (
        cer < best_cer
        or (
            cer == best_cer
            and epoch_loss < best_loss
        )
    )

    if improved:

        best_cer = cer
        best_loss = epoch_loss
        best_epoch = epoch

        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "training_loss": epoch_loss,
                "training_cer": cer,
                "exact_matches": exact_matches,
                "num_samples": len(dataset),
                "selected_indices": dataset.indices
            },
            CHECKPOINT_PATH
        )

    # Print progress every five epochs
    if epoch == 1 or epoch % 5 == 0 or exact_matches == len(dataset):

        print(
            f"Epoch [{epoch:03d}/{EPOCHS}] "
            f"Loss: {epoch_loss:.4f} "
            f"CER: {cer:.2f}% "
            f"Exact: {exact_matches}/{len(dataset)}"
        )

    # Save training history periodically
    if epoch % 5 == 0 or exact_matches == len(dataset):

        with open(
            HISTORY_PATH,
            "w",
            newline=""
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=[
                    "epoch",
                    "training_loss",
                    "training_cer",
                    "exact_matches"
                ]
            )

            writer.writeheader()
            writer.writerows(history)

    # Stop only after all selected recordings
    # are transcribed exactly.
    if exact_matches == len(dataset):

        print("\nAll training transcripts matched exactly!")

        break


# =====================================================
# 9. RESTORE BEST CHECKPOINT
# =====================================================

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=DEVICE
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

cer, exact_matches, references, hypotheses = (
    evaluate_training_data(
        model,
        evaluation_loader
    )
)


# =====================================================
# 10. FINAL RESULTS
# =====================================================

print("\n" + "=" * 60)
print("FINAL OVERFITTING RESULTS")
print("=" * 60)

print("Best epoch:", checkpoint["epoch"])
print("Best training loss:", checkpoint["training_loss"])
print("Training CER:", f"{cer:.2f}%")
print(
    "Exact transcript matches:",
    f"{exact_matches}/{len(dataset)}"
)

print("\nTRANSCRIPT COMPARISON")
print("-" * 60)

for index, (reference, prediction) in enumerate(
    zip(references, hypotheses),
    start=1
):

    print(f"\nRecording {index}")
    print("Actual:   ", reference)
    print("Predicted:", prediction)
    print("Correct:  ", reference == prediction)


print("\nCheckpoint saved to:", CHECKPOINT_PATH)
print("Training history saved to:", HISTORY_PATH)

print("\nTraining experiment completed.")