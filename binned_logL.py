import numpy as np
from scipy.integrate import quad
from scipy.special import gammaln

from B_splines_functions import *


def bin_events(events, B=100):
    """
    Divide [0,T] into B bins and count arrivals.
    """

    events = np.asarray(events)
    T = events[-1]

    edges = np.linspace(0, T, B + 1)
    Y, _ = np.histogram(events, bins=edges)
    delta = edges[1] - edges[0]

    return Y, edges, delta


def compute_A_matrix(events, kernel, B=100):

    events = np.asarray(events)
    Y, edges, delta = bin_events(events, B=B)
    K = len(kernel.coeffs)
    A = np.zeros((B, K))

    for i in range(B):
        T_minus = edges[i]
        T_plus = edges[i + 1]

        # only events that can contribute
        past_events = events[(events < T_minus)]

        for tj in past_events:
            for k, s in enumerate(kernel.shifts):
                contrib = kernel.integrated_basis1(T_minus - tj - s, T_plus - tj - s)
                A[i, k] += contrib

    return A, Y, delta


def compute_Lambda_binned(lambda0, coeffs, A, delta):
    return lambda0 * delta + A @ coeffs


def binned_negative_log_likelihood(theta, A, Y, delta):

    lambda0 = theta[0]
    coeffs = theta[1:]

    Lambda = compute_Lambda_binned(lambda0, coeffs, A, delta)

    nlogL = np.sum(Lambda - Y * np.log(Lambda) + gammaln(Y + 1))

    return nlogL


def gradient_binned(theta, A, Y, delta):

    lambda0 = theta[0]
    coeffs = theta[1:]

    Lambda = compute_Lambda_binned(lambda0, coeffs, A, delta)
    ratio = 1.0 - Y / (Lambda)

    # gradient lambda0
    grad_lambda0 = delta * np.sum(ratio)

    # gradient coeffs
    grad_coeffs = A.T @ ratio

    return np.concatenate([[grad_lambda0], grad_coeffs])


def acc_gradient_descent_binned(theta0, A, Y, delta, gamma,
                                step=1e-3,
                                tol=1e-5, 
                                max_iter=1000):

    theta = theta0.copy()

    # initialize velocity
    v = np.zeros_like(theta)

    for k in range(max_iter):
        grad = gradient_binned(theta, A, Y, delta)

        v = gamma * v + step * grad

        theta_new = theta - v

        diff = np.linalg.norm(theta_new - theta) / np.linalg.norm(theta)

        if diff <= tol:
            print("Converged in", k, "iterations")
            return theta_new

        theta = theta_new

    print("Max iterations reached")
    return theta
