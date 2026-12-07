"""Student starter: Logistic Regression and KNN."""
import numpy as np
from sklearn.datasets import load_iris, load_breast_cancer
from sklearn.model_selection import train_test_split


def accuracy_score(y_true, y_pred):
    return float(np.mean(y_true == y_pred))


# Q1 Logistic Regression

def sigmoid(z):
    """Return elementwise sigmoid, avoiding numerical overflow."""
    raise NotImplementedError


def binary_cross_entropy(y, p):
    """Return mean binary cross-entropy; clip probabilities for log safety."""
    raise NotImplementedError


def logistic_gradient(X, y, w, b):
    """Return (dw, db), gradients of mean binary cross-entropy."""
    raise NotImplementedError


def fit_logistic(X, y, learning_rate=0.1, iterations=1000):
    """Initialize w and b to zero. Return (w, b, losses).

    Record initial loss and loss after every full-batch gradient update.
    """
    raise NotImplementedError


def logistic_regression_breast_cancer(test_size=0.2, seed=0,
                                      learning_rate=0.1, iterations=1000):
    """Return (train_accuracy, test_accuracy, predictions, losses, sklearn_accuracy)."""
    # TODO: load dataset; stratified train/test split
    # TODO: standardize using training mean and standard deviation only
    # TODO: fit your model and classify at threshold 0.5
    # TODO: fit sklearn LogisticRegression on the same standardized training data
    # TODO: return both accuracies, predictions, losses and benchmark test accuracy
    raise NotImplementedError


# Q2 KNN

def knn_iris(k=3, test_size=0.2, seed=0):
    """Implement KNN from scratch on the Iris dataset.

    Return train accuracy, test accuracy and test predictions.
    """
    # TODO: load iris dataset
    # TODO: split into train and test
    # TODO: implement Euclidean distance
    # TODO: implement prediction using k nearest neighbors
    # TODO: compute train predictions and test predictions
    # TODO: compute accuracies
    raise NotImplementedError
