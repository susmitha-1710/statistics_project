import numpy as np

# Sample input data from assignment

study_hours = [
    1.0, 1.5, 2.0, 2.5,
    3.0, 3.5, 4.0, 5.0
]

quiz_marks = [
    42, 48, 55, 62,
    68, 74, 81, 88
]

# Mean
print("Mean:", np.mean(study_hours))

# Median
print("Median:", np.median(study_hours))

# Population Variance
print("Population Variance:", np.var(study_hours))

# Sample Variance
print("Sample Variance:", np.var(study_hours, ddof=1))

# Standard Deviation
print("Standard Deviation:", np.std(study_hours))

# Dot Product
print("Dot Product:", np.dot(study_hours, quiz_marks))

# Covariance
print(
    "Covariance:",
    np.cov(study_hours, quiz_marks, ddof=1)[0, 1]
)

# Correlation
print(
    "Correlation:",
    np.corrcoef(study_hours, quiz_marks)[0, 1]
)
