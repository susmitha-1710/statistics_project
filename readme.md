# Mathematics & Statistics for Machine Learning

## Project: Study-time Statistics

### Objective
To implement fundamental mathematical and statistical concepts used in Machine Learning.

### Concepts Implemented
1. Mean and Median
2. Population and Sample Variance
3. Standard Deviation
4. Dot Product
5. Covariance
6. Pearson Correlation
7. Gradient Descent
8. Outlier Analysis
9. Constant Vector Test

### Technologies Used
- Python
- NumPy
- Matplotlib

### Installation

Install the required dependencies:

```bash
pip install -r requirements.txt
```

### Execution

Run the walkthrough:

```bash
python walkthrough/reproduce_walkthrough.py
```

Run the independent practical task:

```bash
python src/study_statistics.py
```

### Data Provenance

The project uses self-created synthetic study-hour and quiz-mark datasets. No external dataset is required.

### Key Observations

- The mean and variance are sensitive to outliers.
- The median is less affected by extreme values.
- A higher learning rate converged faster in this experiment.
- Constant vectors have zero standard deviation.
- Correlation measures association, not causation.

### Output Files

All generated results are stored in the outputs folder.

### Conclusion

This practical demonstrates how mathematical and statistical concepts are applied in Machine Learning, particularly in understanding datasets, measuring relationships, and optimizing models using gradient descent.