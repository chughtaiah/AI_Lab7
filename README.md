# AI Lab 7 — Logistic Regression and K-Nearest Neighbors

**Course:** Artificial Intelligence (CSC202)

**CLO2:** Implement classical artificial intelligence techniques by coding algorithms from scratch and also apply relevant AI libraries to solve problems.

## Q1 — Logistic Regression from Scratch

Implement a binary classifier using Logistic Regression on the Wisconsin Breast Cancer dataset.

Use `load_breast_cancer(return_X_y=True)` from Scikit-learn. The dataset contains 569 samples, 30 features, and two classes:

- Class 0: Malignant
- Class 1: Benign

Implement the following tasks in `AI_stats_lab.py` without changing the existing function signatures.

### Task 1: Dataset Preparation

- Load the Breast Cancer dataset.
- Split the dataset into training and testing sets using `train_test_split`.
- Use the supplied `test_size` and `seed` parameters.
- Use `stratify=y` to preserve the class distribution.
- Standardize the features using the training-set mean and standard deviation.

The standardization equation is:

$$
x_{\text{standardized}}=\frac{x-\mu}{\sigma}
$$

Use the same training-set statistics to standardize the test data. Use population standard deviation (`ddof=0`). Replace any zero standard deviation with 1.

### Task 2: Sigmoid Function

Implement `sigmoid(z)` using NumPy:

$$
\sigma(z)=\frac{1}{1+e^{-z}}
$$

The function must support both scalar and array inputs. Use clipping or an equivalent numerically stable implementation to avoid overflow.

### Task 3: Binary Cross-Entropy Loss

Implement `binary_cross_entropy(y, p)` using:

$$
J=-\frac{1}{n}\sum_{i=1}^{n}
\left[y_i\log(p_i)+(1-y_i)\log(1-p_i)\right]
$$

Clip predicted probabilities to the interval `[1e-12, 1-1e-12]` before computing logarithms.

### Task 4: Gradient Computation

Implement `logistic_gradient(X, y, w, b)`.

Compute the predicted probabilities:

$$
p=\sigma(Xw+b)
$$

Calculate the gradients with respect to the weights and bias:

$$
\frac{\partial J}{\partial w}
=\frac{1}{n}X^T(p-y)
$$

$$
\frac{\partial J}{\partial b}
=\frac{1}{n}\sum_{i=1}^{n}(p_i-y_i)
$$

Return the weight gradient and bias gradient.

### Task 5: Gradient Descent

Implement `fit_logistic(X, y, learning_rate, iterations)`.

- Initialize all weights and the bias to zero.
- Compute predicted probabilities.
- Calculate the gradients.
- Update the model parameters using gradient descent.

$$
w\leftarrow w-\alpha\frac{\partial J}{\partial w}
$$

$$
b\leftarrow b-\alpha\frac{\partial J}{\partial b}
$$

Here, $\alpha$ represents the learning rate.

Record the initial loss and the loss after every parameter update.

Return the final weights, bias, and loss history.

### Task 6: Classification and Evaluation

Complete the function `logistic_regression_breast_cancer(...)` using the functions implemented in the preceding tasks.

Convert predicted probabilities into class labels using a classification threshold of 0.5:

$$
\hat{y}_i=
\begin{cases}
1, & p_i\geq 0.5\\
0, & p_i<0.5
\end{cases}
$$

Calculate the training and testing accuracy:

$$
\text{Accuracy}
=\frac{\text{Number of correct predictions}}
{\text{Total number of predictions}}
$$

### Task 7: Comparison with Scikit-learn

Train the Scikit-learn Logistic Regression model:

```python
from sklearn.linear_model import LogisticRegression

model = LogisticRegression(max_iter=1000)
```

Use the same standardized training and testing datasets.

Compare the testing accuracy of your implementation with the Scikit-learn implementation.

Note that Scikit-learn uses regularization by default. Therefore, the two implementations are not required to produce identical results.

### Expected Return Format

The function `logistic_regression_breast_cancer(...)` must return:

```python
return (
    train_accuracy,
    test_accuracy,
    predictions,
    losses,
    sklearn_accuracy
)
```

Requirements:

- All accuracy values must be Python floats between 0 and 1.
- `predictions` must be a one-dimensional NumPy array.
- `losses` must be a list or NumPy array.
- The length of `losses` must be `iterations + 1`.

---

## Q2 — K-Nearest Neighbors on the Iris Dataset

Implement the K-Nearest Neighbors (KNN) classification algorithm from scratch using NumPy.

Complete the following function:

```python
knn_iris(k=3, test_size=0.2, seed=0)
```

### Task 1: Dataset Preparation

- Load the Iris dataset using Scikit-learn.
- Separate the features and target labels.
- Split the dataset into training and testing sets using the supplied parameters.

### Task 2: Euclidean Distance

Calculate the Euclidean distance between a query point and each training example.

$$
d(x,z)=\sqrt{\sum_{j=1}^{m}(x_j-z_j)^2}
$$

Here, $m$ represents the number of features.

### Task 3: Nearest Neighbor Selection

- Calculate the distance between the query point and all training examples.
- Sort the distances in ascending order.
- Select the $k$ nearest training examples.
- Obtain the corresponding class labels.

### Task 4: Majority Voting

Predict the class of the query point using majority voting among the selected nearest neighbors.

### Task 5: Model Evaluation

- Predict the labels of the training examples.
- Predict the labels of the testing examples.
- Calculate training accuracy.
- Calculate testing accuracy.

For training predictions, the query point itself may be included as a neighbor.

### Expected Return Format

The function must return:

```python
return train_accuracy, test_accuracy, predictions
```

Requirements:

- `train_accuracy` must be a Python float.
- `test_accuracy` must be a Python float.
- Both accuracy values must be between 0 and 1.
- `predictions` must be a one-dimensional NumPy array containing the predicted testing labels.

---

## General Instructions

- Complete all required functions in `AI_stats_lab.py`.
- Do not rename the existing functions.
- Do not modify function signatures or expected return formats.
- Do not modify `test_AIstats_lab.py`.
- Implement Logistic Regression and KNN from scratch using NumPy.
- Scikit-learn Logistic Regression may only be used for benchmarking.
- Do not use `KNeighborsClassifier` for Q2.
- Do not use testing data to calculate preprocessing statistics or tune model parameters.
- Ensure that all automated tests pass before submitting your assignment.

## Installation

Install the required Python libraries:

```bash
pip install numpy scikit-learn pytest
```

## Testing

Run the automated grading tests:

```bash
pytest test_AIstats_lab.py -q
```

## Submission

Commit and push your completed implementation to your assigned GitHub Classroom repository.

Ensure that all automated tests pass before the submission deadline.
