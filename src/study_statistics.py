import numpy as np
import matplotlib.pyplot as plt
import csv
import os

# Create output directory
os.makedirs("outputs", exist_ok=True)

# --------------------------------
# 1. Input Data
# --------------------------------

study_hours = [0.5, 1.0, 1.5, 2.0,
               2.5, 3.0, 4.0, 5.0]

quiz_marks = [38, 45, 51, 58,
              64, 70, 82, 90]

# --------------------------------
# 2. Mean and Median
# --------------------------------

mean = np.mean(study_hours)
median = np.median(study_hours)

print("Mean:", mean)
print("Median:", median)

# --------------------------------
# 3. Variance
# --------------------------------

population_variance = np.var(study_hours)
sample_variance = np.var(study_hours, ddof=1)

print("Population Variance:", population_variance)
print("Sample Variance:", sample_variance)

# --------------------------------
# 4. Standard Deviation
# --------------------------------

population_std = np.std(study_hours)
sample_std = np.std(study_hours, ddof=1)

print("Population Standard Deviation:", population_std)
print("Sample Standard Deviation:", sample_std)

# --------------------------------
# 5. Dot Product
# --------------------------------

dot_product = np.dot(study_hours, quiz_marks)

print("Dot Product:", dot_product)

# Small vector example
a = [1, 2, 3]
b = [4, 5, 6]

print("Small Vector Dot Product:", np.dot(a, b))

# --------------------------------
# 6. Covariance and Correlation
# --------------------------------

covariance = np.cov(
    study_hours,
    quiz_marks,
    ddof=1
)[0, 1]

correlation = np.corrcoef(
    study_hours,
    quiz_marks
)[0, 1]

print("Covariance:", covariance)
print("Correlation:", correlation)

# --------------------------------
# 7. Gradient Descent
# --------------------------------

X = np.array(study_hours)
Y = np.array(quiz_marks)

# Standardization
X = (X - np.mean(X)) / np.std(X)
Y = (Y - np.mean(Y)) / np.std(Y)


def gradient_descent(X, Y, learning_rate, iterations=300):

    w = 0
    b = 0

    losses = []

    n = len(X)

    for i in range(iterations):

        predictions = w * X + b

        error = predictions - Y

        loss = np.mean(error ** 2)

        losses.append(loss)

        dw = (2/n) * np.sum(error * X)

        db = (2/n) * np.sum(error)

        w = w - learning_rate * dw

        b = b - learning_rate * db

    return w, b, losses


# Learning rate 0.01
w1, b1, loss1 = gradient_descent(
    X, Y, 0.01
)

# Learning rate 0.1
w2, b2, loss2 = gradient_descent(
    X, Y, 0.1
)

print("\nGradient Descent Results")

print("Learning Rate 0.01")
print("Final Loss:", loss1[-1])

print("\nLearning Rate 0.1")
print("Final Loss:", loss2[-1])

# --------------------------------
# 8. Plot Loss vs Iteration
# --------------------------------

plt.figure(figsize=(8, 5))

plt.plot(loss1, label="Learning Rate 0.01")

plt.plot(loss2, label="Learning Rate 0.1")

plt.xlabel("Iterations")

plt.ylabel("Mean Squared Error")

plt.title("Gradient Descent Loss Comparison")

plt.legend()

plt.grid()

plt.savefig("outputs/loss_vs_iteration.png")

plt.show()

# --------------------------------
# 9. Outlier Analysis
# --------------------------------

original_data = study_hours.copy()

outlier_data = study_hours.copy()

outlier_data[-1] = 25

print("\nOutlier Analysis")

print("Original Mean:", np.mean(original_data))

print("Outlier Mean:", np.mean(outlier_data))

print("Original Median:", np.median(original_data))

print("Outlier Median:", np.median(outlier_data))

print("Original Variance:", np.var(original_data))

print("Outlier Variance:", np.var(outlier_data))

# --------------------------------
# 10. Constant Vector Test
# --------------------------------

constant_vector = [5, 5, 5, 5, 5, 5, 5, 5]

print("\nConstant Vector Test")

print("Mean:", np.mean(constant_vector))

print("Variance:", np.var(constant_vector))

print("Standard Deviation:", np.std(constant_vector))

if np.std(constant_vector) == 0:

    print("Correlation is undefined because standard deviation is zero.")

# --------------------------------
# 11. Save Results to CSV
# --------------------------------

results = [
    ["Mean", mean],
    ["Median", median],
    ["Population Variance", population_variance],
    ["Sample Variance", sample_variance],
    ["Population Standard Deviation", population_std],
    ["Sample Standard Deviation", sample_std],
    ["Dot Product", dot_product],
    ["Covariance", covariance],
    ["Correlation", correlation],
    ["Gradient Descent Loss 0.01", loss1[-1]],
    ["Gradient Descent Loss 0.1", loss2[-1]]
]

with open(
    "outputs/key_results.csv",
    "w",
    newline=""
) as file:

    writer = csv.writer(file)

    writer.writerow(["Metric", "Value"])

    writer.writerows(results)

print("\nResults saved successfully!")
