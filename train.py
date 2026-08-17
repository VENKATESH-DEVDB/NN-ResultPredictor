import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from source.neural_network import NeuralNetwork


data = pd.read_csv("data/students.csv")
print("\nDataset:")
print(data)

X = data[["study_hours", "attendance", "previous_marks", "assignment_score"]].values.astype(float)
y = data[["result"]].values.astype(float)

# normalize features to roughly 0-1 range
X[:, 0] = X[:, 0] / 10.0
X[:, 1] = X[:, 1] / 100.0
X[:, 2] = X[:, 2] / 100.0
X[:, 3] = X[:, 3] / 100.0

print("\nNormalized X:")
print(X)
print("\nTarget y:")
print(y)

model = NeuralNetwork(input_size=4, hidden_size=8, output_size=1, learning_rate=0.1)

print("\nTraining started...\n")
losses = model.train(X, y, epochs=10000, print_every=1000)

accuracy = model.accuracy(X, y)
print(f"\nTraining Accuracy: {accuracy * 100:.2f}%")

predictions = model.predict(X)
probabilities = model.predict_probability(X)

print("\nPredictions:")
print("-----------------------------")
for i in range(len(X)):
    actual = int(y[i][0])
    predicted = int(predictions[i][0])
    probability = probabilities[i][0]

    actual_text = "PASS" if actual == 1 else "FAIL"
    predicted_text = "PASS" if predicted == 1 else "FAIL"

    print(f"Student {i + 1}: Actual = {actual_text}, Predicted = {predicted_text}, Probability = {probability:.4f}")

plt.figure(figsize=(8, 5))
plt.plot(losses)
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Neural Network Training Loss")
plt.grid(True)
plt.savefig("outputs/training_loss.png")
plt.show()

model.save_model("outputs/student_model.npz")

print("\nModel saved successfully!")
print(f"\nTraining Accuracy: {accuracy * 100:.2f}%")
