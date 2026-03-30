import json
import matplotlib.pyplot as plt

with open("models/_training_output/trainer_state.json") as f:
    data = json.load(f)

epochs = []
accuracy = []
loss = []

for entry in data["log_history"]:
    if "eval_accuracy" in entry:
        epochs.append(entry["epoch"])
        accuracy.append(entry["eval_accuracy"])
        loss.append(entry["eval_loss"])

plt.figure()
plt.plot(epochs, accuracy, marker="o")
plt.title("Validation Accuracy vs Epochs")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.grid()
plt.savefig("results/accuracy_plot.png")
plt.show()

plt.figure()
plt.plot(epochs, loss, marker="o")
plt.title("Validation Loss vs Epochs")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.grid()
plt.savefig("results/loss_plot.png")
plt.show()