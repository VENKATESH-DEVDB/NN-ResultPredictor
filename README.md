# Student Pass/Fail Predictor

A simple neural network built from scratch with NumPy (no ML frameworks) to predict
whether a student will pass or fail based on study hours, attendance, previous marks,
and assignment score.

## Architecture

- Input layer: 4 features
- Hidden layer: 8 neurons, ReLU activation
- Output layer: 1 neuron, Sigmoid activation
- Loss: Binary Cross-Entropy
- Optimizer: full-batch gradient descent

## Project structure

```
project/
├── source/
│   ├── activations.py     # relu, relu_derivative, sigmoid
│   └── neural_network.py  # NeuralNetwork class (forward, backward, train, predict)
├── data/
│   └── students.csv       # training data (you provide this)
├── outputs/
│   ├── training_loss.png  # generated after training
│   └── student_model.npz  # saved model weights
├── train.py
└── predict.py
```

## Setup

1. Install dependencies:
   ```
   pip install numpy pandas matplotlib
   ```

## Usage

Train the model:
```
python train.py
```
This trains for 10,000 epochs, prints loss progress, saves a loss curve to
`outputs/training_loss.png`, and saves the trained weights to `outputs/student_model.npz`.

Run predictions on new data:
```
python predict.py
```
This loads the saved model and prompts for the four input values, then prints the
pass probability and prediction.

## Notes

- Run both scripts from the `project/` root folder (not from inside `source/`),
  since they import via `from source.neural_network import NeuralNetwork`.
- `train.py` currently reports accuracy on the same data it trained on — there's no
  train/test split, so treat the accuracy number as a training-fit metric, not a
  generalization metric.
