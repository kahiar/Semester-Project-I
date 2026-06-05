import numpy as np
from simu_functions import *

class BSplineOrder1:
    
    def __init__(self, beta, shifts, coeffs):
        self.beta = beta
        self.shifts = np.array(shifts)
        self.coeffs = np.array(coeffs)
        self.L = self.shifts.max() + 1
        
    def basis1(self, t):
        """Beta_1(t)"""
        return np.exp(-self.beta * t)*(0<=t)*(t<=1)
        
    def kernel1(self, t):
        """h(t) = sum c_i * beta(t - shift_i)"""
        val = 0.0
        if type(t) == float or type(t) == int:
            return self.coeffs.dot(self.basis1(t-self.shifts))
        else:
            if t.ndim == 2:
                return np.tensordot(self.coeffs, self.basis1(t[None,...]-self.shifts[..., None, None]), axes=(0,0))
            if t.ndim == 1:
                return self.coeffs.dot(self.basis1(t[None,...]-self.shifts[..., None]))

    def integrated_basis1(self, a, b):
        """
        Integral of beta_1(t) on [a,b].
        """
        # intersection with support [0,1]
        left = max(a, 0)
        right = min(b, 1)

        if left >= right:
            return 0.0

        beta = self.beta
        integral_beta = (np.exp(-beta * left) - np.exp(-beta * right)) / beta

        return integral_beta

    def integrated_kernel(self, a, b):
        """
        Integral of h(t) on [a,b].
        """
        total = 0.0

        for c, s in zip(self.coeffs, self.shifts):
            total += c * self.integrated_basis1(a - s, b - s)

        return total
     



def compute_Aks(times, shifts, beta):
    n = len(times)
    K = len(shifts)

    Aks = np.zeros((n, K))

    for i in range(n):
        ti = times[i]
        for j in range(i):  # t_j < t_i
            dt = ti - times[j]
            for k in range(K):
                u = dt - shifts[k]
                if 0 <= u <= 1:
                    Aks[i, k] += np.exp(-beta * u)

    return Aks


def compute_Aks_opt(times, shifts, beta):
    n = len(times)
    K = len(shifts)

    Aks = np.zeros((n, K))

    for k, sk in enumerate(shifts):

        left_ptr = 0
        right_ptr = 0

        S = 0.0

        for i in range(n):
            ti = times[i]

            if i > 0:
                dt = ti - times[i-1]
                S *= np.exp(-beta * dt)

            left = ti - sk - 1
            right = ti - sk

            while right_ptr < i and times[right_ptr] <= right:
                tj = times[right_ptr]
                S += np.exp(-beta * (ti - tj))
                right_ptr += 1

            while left_ptr < i and times[left_ptr] < left:
                tj = times[left_ptr]
                S -= np.exp(-beta * (ti - tj))
                left_ptr += 1

            Aks[i, k] = np.exp(beta * sk) * S

    return Aks


def compute_Bks_opt(times, T, shifts, beta):
    times = np.array(times)
    K = len(shifts)

    Bks = np.zeros(K)

    for k, sk in enumerate(shifts):
        u = T - times - sk
        mask = u > 0
        u = np.minimum(u[mask], 1)

        Bks[k] = np.sum((1 - np.exp(-beta * u)) / beta)

    return Bks



def gradient_b1(theta, T, Aks, Bks):
    lambda0 = theta[0]
    coeffs = theta[1:]

    lambda_t = lambda0 + Aks @ coeffs

    # gradient lambda0
    grad_lambda0 = -np.sum(1 / lambda_t) + T

    # gradient coeffs
    grad_coeffs = -np.sum(Aks / lambda_t[:, None], axis=0) + Bks

    return np.concatenate([[grad_lambda0], grad_coeffs])


def gradient_descent_b1(times, T, shifts, beta,
                             step=1e-4,
                             tol=1e-5,
                             max_iter=10000):

    n = len(times)
    K = len(shifts)

    # init
    lambda0 = n / T
    coeffs = np.ones(K) * 0.1
    theta = np.concatenate([[lambda0], coeffs])

    # precompute
    Aks = compute_Aks_opt(times, shifts, beta)
    Bks = compute_Bks_opt(times, T, shifts, beta)

    for k in range(max_iter):

        grad = gradient_b1(theta, T, Aks, Bks)

        theta_new = theta - step * grad

        diff = np.linalg.norm(theta_new - theta) / np.linalg.norm(theta)

        if diff <= tol:
            print("Converged in", k, "iterations")
            return theta_new

        theta = theta_new

    print("Max iterations reached")
    return theta


def acc_gradient_descent_b1(times, T, shifts, beta,
                             step=1e-4,
                             gamma=0.9,
                             tol=1e-5,
                             max_iter=10000):

    n = len(times)
    K = len(shifts)

    # init
    lambda0 = n / T
    coeffs = np.ones(K) * 0.1

    theta = np.concatenate([[lambda0], coeffs])

    # initialize velocity
    v = np.zeros_like(theta)

    # precompute
    Aks = compute_Aks_opt(times, shifts, beta)
    Bks = compute_Bks_opt(times, T, shifts, beta)
    eps = 1e-8

    for k in range(max_iter):

        grad = gradient_b1(theta, T, Aks, Bks)

        v = gamma * v + step * grad

        theta_new = theta - v

        theta_new[0] = max(theta_new[0], eps)
        theta_new[1:] = np.maximum(theta_new[1:], 0)

        diff = np.linalg.norm(theta_new - theta) / np.linalg.norm(theta)

        if diff <= tol:
            print("Converged in", k, "iterations")
            return theta_new

        theta = theta_new

    print("Max iterations reached")
    return theta



def norm_h_b1(coeffs, beta):

    coeffs = np.asarray(coeffs)
    factor = (1 - np.exp(-beta)) / beta
    
    return np.sum(coeffs) * factor


def hawkes_log_likelihood_B1(lambda0, coeffs, T, Aks, Bks):

    # Intensité aux temps d'événements
    lambda_t = lambda0 + Aks @ coeffs

    if np.any(lambda_t <= 0):
        raise ValueError("lambda(t_i) must be > 0 for all event times")

    # terme somme des logs
    log_sum = np.sum(np.log(lambda_t))

    # terme intégral
    integral_term = lambda0 * T + np.dot(coeffs, Bks)

    logL = log_sum - integral_term

    return logL


def simulate_hawkes_thinning_dicho_B(lambda0, kernel, L, N_max=10000, seed=None):
    
    if seed is not None:
        np.random.seed(seed)

    t = 0.0
    events = []
    lambda_star = lambda0

    while len(events) < N_max:

        # temps candidat
        w = np.random.exponential(1.0 / lambda_star)
        t_candidate = t + w

        # Dichotomie
        idx = find_start_index_B(events, t_candidate, L)
        relevant_events = events[idx:]

        # intensité au candidat
        lambda_candidate = lambda0 + sum(kernel(t_candidate - ti) for ti in relevant_events)

        # accept/reject
        if np.random.uniform() <= lambda_candidate / lambda_star:
            events.append(t_candidate)
            relevant_events.append(t_candidate)
            lambda_star = lambda0 + float(find_kernel_max(kernel, t_candidate, L, np.array(relevant_events)))

        t = t_candidate

    return np.array(events)


def find_kernel_max(kernel, t, L, arrivals):
    """
    Trouve le maximum de kernel(u)
    """
    grid = np.linspace(t, t+L, 1000)
    out = kernel(grid[..., None]-arrivals[None, ...]).sum(axis=1)
    return np.max(out)


def find_start_index_B(events, t, L):
    """
    Premier indice i tel que events[i] >= t - L.
    Le noyau ayant un support fini [0, L], les événements antérieurs à t - L
    ne contribuent plus.
    """
    return int(np.searchsorted(events, t - L, side='left'))



# Functions for unstable cases


def hessian_diag_b1(theta, Aks):

    lambda0 = theta[0]
    coeffs = theta[1:]

    lambda_t = lambda0 + Aks @ coeffs

    # Hessian diagonal for lambda0
    hess_lambda0 = np.sum(1.0 / lambda_t**2) 

    # Hessian diagonal for coeffs
    hess_coeffs = np.sum((Aks**2) / lambda_t[:, None]**2, axis=0)

    return np.concatenate([[hess_lambda0], hess_coeffs])


def hessian_b1(theta, Aks):

    lambda0 = theta[0]
    coeffs = theta[1:]

    # intensities
    lambda_t = lambda0 + Aks @ coeffs

    if np.any(lambda_t <= 0):
        raise ValueError("lambda(t_i) must stay positive")

    n, K = Aks.shape

    # design matrix X = [1, Aks]
    X = np.hstack([
        np.ones((n, 1)),
        Aks
    ])

    # weights = 1 / lambda_i^2
    w = 1.0 / (lambda_t ** 2)

    # Hessian
    H = X.T @ (X * w[:, None])

    return H


def preconditioned_gradient_descent_b1(times, T, shifts, beta,
                                        step=1e-1,
                                        tol=1e-5,
                                        max_iter=10000,
                                        eps=1e-6):

    n = len(times)
    K = len(shifts)

    # init
    lambda0 = n / T
    coeffs = np.ones(K) * 0.1
    theta = np.concatenate([[lambda0], coeffs])

    # precompute
    Aks = compute_Aks_opt(times, shifts, beta)
    Bks = compute_Bks_opt(times, T, shifts, beta)

    for k in range(max_iter):

        grad = gradient_b1(theta, T, Aks, Bks)
        H = hessian_b1(theta, Aks)
        H += eps * np.eye(H.shape[0])
        
        # preconditioned gradient
        direction = np.linalg.solve(H, grad)
        theta_new = theta - step * direction

        # positivity projection
        theta_new[0] = max(theta_new[0], eps)
        theta_new[1:] = np.maximum(theta_new[1:], 0)

        diff = (np.linalg.norm(theta_new - theta) / np.linalg.norm(theta))

        if diff <= tol:
            print("Converged in", k, "iterations")
            return theta_new

        theta = theta_new

    print("Max iterations reached")
    return theta
