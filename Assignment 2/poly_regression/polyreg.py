"""
    Template for polynomial regression
    AUTHOR Eric Eaton, Xiaoxiang Hu
"""

from typing import Tuple

import numpy as np

from utils import problem

class PolynomialRegression:
    @problem.tag("hw1-A", start_line=5)
    def __init__(self, degree: int = 1, reg_lambda: float = 1e-8):
        """Constructor
        """
        self.degree: int = degree # polynomial degree
        self.reg_lambda: float = reg_lambda if reg_lambda > 0 else 1e-8 # avoids dividing by 0

        self.weight: np.ndarray = None  # initailize weights array
        self.mean: np.ndarray = None # initialize mean and std for standardization
        self.std: np.ndarray = None


    @staticmethod
    @problem.tag("hw1-A")
    def polyfeatures(X: np.ndarray, degree: int) -> np.ndarray:
        """
        Expands the given X into an (n, degree) array of polynomial features of degree degree.

        Args:
            X (np.ndarray): Array of shape (n, 1).
            degree (int): Positive integer defining maximum power to include.

        Returns:
            np.ndarray: A (n, degree) numpy array, with each row comprising of
                X, X * X, X ** 3, ... up to the degree^th power of X.
                Note that the returned matrix will not include the zero-th power.

        """

        rows = X.shape[0] 
        X_poly = np.zeros((rows, degree)) # generate dummy polynomial matrix
        for deg in range(1, degree + 1):  
            X_poly[:, deg - 1] = X[:, 0] ** deg # set poly matrix with increasing powers each col

        return X_poly

    @problem.tag("hw1-A")
    def fit(self, X: np.ndarray, y: np.ndarray):
        """
        Trains the model, and saves learned weight in self.weight

        Args:
            X (np.ndarray): Array of shape (n, 1) with observations.
            y (np.ndarray): Array of shape (n, 1) with targets.

        Note:
            You will need to apply polynomial expansion and data standardization first.
        """

        # expand polynomial
        X_poly = self.polyfeatures(X, self.degree)

        # standardize
        self.mean = np.mean(X_poly, axis=0)
        self.std = np.std(X_poly, axis=0)

        self.std[self.std == 0] = 1  # no dividing by 0

        X_poly = (X_poly - self.mean) / self.std  # normalize

        X_poly = np.hstack([np.ones((X_poly.shape[0], 1)), X_poly]) # add column of ones (bias)

        # regularization matrix
        reg_matrix = self.reg_lambda * np.eye(X_poly.shape[1]) # create eigenvalue identity matrix
        reg_matrix[0, 0] = 0  # don't regularize bias terms, only weights of polynomial terms

        # closed-form ridge regression solution - introduces lambda for regularization
        self.weight = np.linalg.solve(X_poly.T @ X_poly + reg_matrix, X_poly.T @ y)
        
    @problem.tag("hw1-A")
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Use the trained model to predict values for each instance in X.

        Args:
            X (np.ndarray): Array of shape (n, 1) with observations.

        Returns:
            np.ndarray: Array of shape (n, 1) with predictions.
        """

        # expand polynomial
        X_poly = self.polyfeatures(X, self.degree)

        # standardize (using same mean and std from fitting)
        X_poly = (X_poly - self.mean) / self.std

        self.std[self.std == 0] = 1  # no dividing by 0

        X_poly = np.hstack([np.ones((X_poly.shape[0], 1)), X_poly])  # add column of ones (bias)

        return X_poly @ self.weight  # y = WX + b

@problem.tag("hw1-A")
def mean_squared_error(a: np.ndarray, b: np.ndarray) -> float:
    """Given two arrays: a and b, both of shape (n, 1) calculate a mean squared error.

    Args:
        a (np.ndarray): Array of shape (n, 1)
        b (np.ndarray): Array of shape (n, 1)

    Returns:
        float: mean squared error between a and b.
    """
    return np.mean((a - b) ** 2)


@problem.tag("hw1-A", start_line=5)
def learningCurve(
    Xtrain: np.ndarray,
    Ytrain: np.ndarray,
    Xtest: np.ndarray,
    Ytest: np.ndarray,
    reg_lambda: float,
    degree: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute learning curves.

    Args:
        Xtrain (np.ndarray): Training observations, shape: (n, 1)
        Ytrain (np.ndarray): Training targets, shape: (n, 1)
        Xtest (np.ndarray): Testing observations, shape: (n, 1)
        Ytest (np.ndarray): Testing targets, shape: (n, 1)
        reg_lambda (float): Regularization factor
        degree (int): Polynomial degree

    Returns:
        Tuple[np.ndarray, np.ndarray]: Tuple containing:
            1. errorTrain -- errorTrain[i] is the training mean squared error using model trained by Xtrain[0:(i+1)]
            2. errorTest -- errorTest[i] is the testing mean squared error using model trained by Xtrain[0:(i+1)]

    Note:
        - For errorTrain[i] only calculate error on Xtrain[0:(i+1)], since this is the data used for training.
            THIS DOES NOT APPLY TO errorTest.
        - errorTrain[0:1] and errorTest[0:1] won't actually matter, since we start displaying the learning curve at n = 2 (or higher)
    """
    n = len(Xtrain)

    # initialize error arrays
    errorTrain = np.zeros(n)
    errorTest = np.zeros(n)

    for i in range(1, n + 1):
        # instantiate model
        model = PolynomialRegression(degree=degree, reg_lambda=reg_lambda)
        
        # fit model with training data up to i
        model.fit(Xtrain[:i], Ytrain[:i])

        # compute training and testing errors startinf from 0
        errorTrain[i - 1] = mean_squared_error(model.predict(Xtrain[:i]), Ytrain[:i])
        errorTest[i - 1] = mean_squared_error(model.predict(Xtest), Ytest)

    return errorTrain, errorTest
