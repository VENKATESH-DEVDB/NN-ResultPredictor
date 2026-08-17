import numpy as np

from source.neural_network import NeuralNetwork


model = NeuralNetwork(input_size=4, hidden_size=8, output_size=1)
model.load_model("outputs/student_model.npz")

print("\n========================================")
print("     STUDENT PASS/FAIL PREDICTION")
print("========================================")

study_hours = float(input("Enter study hours: "))
attendance = float(input("Enter attendance percentage: "))
previous_marks = float(input("Enter previous marks: "))
assignment_score = float(input("Enter assignment score: "))

new_student = np.array([[
    study_hours / 10,
    attendance / 100,
    previous_marks / 100,
    assignment_score / 100
]])

probability = model.predict_probability(new_student)[0][0]
prediction = model.predict(new_student)[0][0]

print("\n========================================")
print("             RESULT")
print("========================================")
print(f"Study Hours      : {study_hours}")
print(f"Attendance       : {attendance}%")
print(f"Previous Marks   : {previous_marks}")
print(f"Assignment Score : {assignment_score}")
print(f"Pass Probability : {probability * 100:.2f}%")

if prediction == 1:
    print("Prediction       : PASS")
else:
    print("Prediction       : FAIL")

print("========================================")
