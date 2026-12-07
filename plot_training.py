
import os
import csv
import matplotlib.pyplot as plt

# Read training history without pandas
epochs = []
training_losses = []
training_cers = []

with open("outputs/overfit_training_history.csv", "r") as file:
    reader = csv.DictReader(file)

    for row in reader:
        epochs.append(int(row["epoch"]))
        training_losses.append(float(row["training_loss"]))
        training_cers.append(float(row["training_cer"]))

os.makedirs("outputs", exist_ok=True)

# Graph 1: Training Loss
plt.figure(figsize=(9, 5))
plt.plot(epochs, training_losses)
plt.xlabel("Epoch")
plt.ylabel("CTC Training Loss")
plt.title("Training Loss vs Epochs")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("outputs/training_loss.png", dpi=300)
plt.close()

# Graph 2: Character Error Rate
plt.figure(figsize=(9, 5))
plt.plot(epochs, training_cers)
plt.xlabel("Epoch")
plt.ylabel("Character Error Rate (%)")
plt.title("Training CER vs Epochs")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("outputs/training_cer.png", dpi=300)
plt.close()

print("Training graphs generated successfully.")
print("Saved: outputs/training_loss.png")
print("Saved: outputs/training_cer.png")
