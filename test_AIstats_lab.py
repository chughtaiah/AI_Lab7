import numpy as np
import AI_stats_lab as A
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split


def test_sigmoid():
    np.testing.assert_allclose(A.sigmoid(np.array([-2., 0., 2.])),
                               [0.11920292, 0.5, 0.88079708])
    assert np.all(np.isfinite(A.sigmoid(np.array([-1000., 1000.]))))


def test_binary_cross_entropy():
    assert np.isclose(A.binary_cross_entropy(np.array([0, 1]), np.array([.2, .8])), -np.log(.8))
    assert np.isfinite(A.binary_cross_entropy(np.array([1, 0]), np.array([0., 1.])))


def test_logistic_gradient():
    X = np.array([[1., 2.], [3., 4.], [2., -1.]])
    y = np.array([0., 1., 1.])
    w = np.array([.2, -.3]); b = .1
    dw, db = A.logistic_gradient(X, y, w, b)
    residual = 1/(1+np.exp(-(X @ w+b))) - y
    np.testing.assert_allclose(dw, X.T @ residual / len(y))
    assert np.isclose(db, residual.mean())


def test_fit_logistic():
    X = np.array([[-2.], [-1.], [1.], [2.]])
    y = np.array([0, 0, 1, 1])
    w, b, losses = A.fit_logistic(X, y, learning_rate=.1, iterations=100)
    assert np.shape(w) == (1,)
    assert np.shape(losses) == (101,)
    assert np.isclose(losses[0], np.log(2))
    assert np.all(np.isfinite(losses))
    assert losses[-1] < losses[0]
    np.testing.assert_array_equal((A.sigmoid(X @ w+b) >= .5).astype(int), y)


def test_logistic_regression_breast_cancer():
    train_acc, test_acc, predictions, losses, benchmark = A.logistic_regression_breast_cancer()
    assert isinstance(train_acc, float) and isinstance(test_acc, float)
    assert isinstance(predictions, np.ndarray)
    assert predictions.shape == (114,)
    assert set(predictions).issubset({0, 1})
    X, y = load_breast_cancer(return_X_y=True)
    _, _, _, y_test = train_test_split(X, y, test_size=.2, random_state=0, stratify=y)
    assert np.isclose(test_acc, np.mean(predictions == y_test))
    assert .90 < train_acc <= 1 and .90 < test_acc <= 1
    assert .90 < benchmark <= 1
    assert abs(test_acc - benchmark) <= .08
    assert np.shape(losses) == (1001,)
    assert np.all(np.isfinite(losses)) and losses[-1] < losses[0]


def test_knn_iris():
    train_acc, test_acc, predictions = A.knn_iris(k=3, test_size=0.2, seed=0)
    assert isinstance(train_acc, float)
    assert isinstance(test_acc, float)
    assert isinstance(predictions, np.ndarray)
    assert 0.0 <= train_acc <= 1.0
    assert 0.0 <= test_acc <= 1.0
    assert predictions.ndim == 1
    assert len(predictions) == 30
    assert train_acc > 0.90
    assert test_acc > 0.85
