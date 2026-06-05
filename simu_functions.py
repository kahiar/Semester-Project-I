import numpy as np
from scipy.optimize import minimize_scalar


def hawkes_intensity(t, past_arrivals, lambda0, kernel):
    """
    Calcule l'intensité conditionnelle :
        lambda(t) = lambda0 + sum kernel(t - ti) pour ti < t
    """
    return lambda0 + sum(kernel(t - ti) for ti in past_arrivals if ti < t)


def simulate_hawkes_thinning_L(lambda0, kernel, L, N_max=10000, seed=None):
    """
    Simulation Hawkes par thinning avec kernel général
    et support fini [t-L, t]

    L = fenêtre mémoire (ex: 5/beta pour kernel exponentiel)
    """

    if seed is not None:
        np.random.seed(seed)

    t = 0.0
    events = []
    active_events = []

    lambda_star = lambda0

    while len(events) < N_max:

        # temps candidat
        w = np.random.exponential(1.0 / lambda_star)
        t_candidate = t + w

        # garder événements récents
        active_events = [ti for ti in active_events if ti > t_candidate - L]

        # intensité au candidat
        lambda_candidate = lambda0 + sum(kernel(t_candidate - ti) for ti in active_events)

        # accept reject
        if np.random.uniform() <= lambda_candidate / lambda_star:
            events.append(t_candidate)
            active_events.append(t_candidate)
            lambda_star = lambda_candidate + kernel(0)
        else:
            lambda_star = lambda_candidate
        t = t_candidate

    return np.array(events)


def simulate_hawkes_thinning_dicho(lambda0, kernel, N_max=10000, seed=None):
    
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
        idx = find_start_index(events, t_candidate, kernel)
        relevant_events = events[idx:]

        # intensité au candidat
        lambda_candidate = lambda0 + sum(kernel(t_candidate - ti) for ti in relevant_events)

        # accept/reject
        if np.random.uniform() <= lambda_candidate / lambda_star:
            events.append(t_candidate)
            lambda_star = lambda_candidate + kernel(0)  # version avec kernel(0) : max en 0
        else:
            lambda_star = lambda_candidate

        t = t_candidate

    return np.array(events)


# Pour la dichotomie (Optimisation)
def find_start_index(events, t, kernel, epsilon=1e-6):
    """
    Trouve par dichotomie le premier événement
    dont la contribution kernel est non négligeable
    """
    left = 0
    right = len(events)

    while left < right:
        mid = (left + right) // 2
        if kernel(t - events[mid]) > epsilon:
            right = mid
        else:
            left = mid + 1

    return left
    

def make_exponential_kernel(alpha, beta):
    """
    Retourne un kernel exponentiel causal :
        h(t) = alpha * exp(-beta t) si t >= 0
             = 0 sinon
    """
    def kernel(t):
        if t < 0:
            return 0.0
        return alpha * np.exp(-beta * t)

    return kernel


def simulate_hawkes_thinning_exp(lambda0, alpha, beta, N_max=10000, seed=10):
    """
    Simule un processus de Hawkes univarié avec noyau exponentiel
        h(t) = alpha * exp(-beta * t)
    par thinning, en complexité O(N_max).
    """

    np.random.seed(seed)
    t = 0.0
    events = []
    excitation = 0.0
    lambda_star = lambda0

    while len(events) < N_max:

        # Temps candidat
        w = np.random.exponential(scale=1.0 / lambda_star)
        t_candidate = t + w

        # Décroissance de l'excitation jusqu'au candidat
        excitation_candidate = excitation * np.exp(-beta * w)

        # Intensité juste avant t_candidate
        lambda_candidate = lambda0 + excitation_candidate

        # Accept-reject
        v = np.random.uniform()
        if v <= lambda_candidate / lambda_star:
            events.append(t_candidate)
            excitation = excitation_candidate + alpha
            lambda_star = lambda0 + excitation
        else:
            excitation = excitation_candidate

        t = t_candidate

    return np.array(events)



def hawkes_log_likelihood(events, lambda0, alpha, beta):

    events = np.asarray(events)
    T = events[-1]

    # Calcul O(N) des A_i
    A = compute_A_optimized(events, beta)

    lambda_t = lambda0 + alpha * A

    if np.any(lambda_t <= 0):
        raise ValueError("lambda(t_i) must be > 0 for all event times")

    log_sum = np.sum(np.log(lambda_t))
    integral_term = lambda0 * T + (alpha / beta) * np.sum(1.0 - np.exp(-beta * (T - events)))

    logL = log_sum - integral_term

    return logL


def compute_A_optimized(times, beta):
 
    times = np.asarray(times)
    n = len(times)
    A = np.zeros(n)

    for i in range(1, n):
        dt = times[i] - times[i - 1]
        A[i] = np.exp(-beta * dt) * (A[i - 1] + 1.0)

    return A


def gradient(theta, times, T, beta, A):

    alpha, lambda0 = theta

    lambda_t = lambda0 + alpha * A

    B = np.sum(1 - np.exp(-beta * (T - times)))

    grad_alpha = -np.sum(A / lambda_t) + B / beta
    grad_lambda0 = -np.sum(1 / lambda_t) + T

    return np.array([grad_alpha, grad_lambda0])


def gradient_descent(times, T, beta,
                     alpha0=0.1,
                     lambda0_0=None,
                     step=1e-4,
                     tol=1e-5,
                     max_iter=10000):

    n = len(times)

    if lambda0_0 is None:
        lambda0_0 = n / T

    theta = np.array([alpha0, lambda0_0])

    A = compute_A_optimized(times, beta)

    for k in range(max_iter):

        grad = gradient(theta, times, T, beta, A)
        theta_new = theta - step * grad

        diff = np.linalg.norm(theta_new - theta) / np.linalg.norm(theta)

        if diff <= tol:
            print("Converged in", k, "iterations")
            return theta_new

        theta = theta_new

    print("Max iterations reached")
    return theta


def acc_gradient_descent(times, T, beta,
                     alpha0=0.1,
                     lambda0_0=None,
                     step=1e-4,
                     gamma=0.9,
                     tol=1e-5,
                     max_iter=10000):

    n = len(times)

    if lambda0_0 is None:
        lambda0_0 = n / T

    theta = np.array([alpha0, lambda0_0])
    v = np.zeros_like(theta)

    A = compute_A_optimized(times, beta)

    for k in range(max_iter):

        grad = gradient(theta, times, T, beta, A)
        v = gamma * v + step * grad
        theta_new = theta - v

        diff = np.linalg.norm(theta_new - theta) / np.linalg.norm(theta)

        if diff <= tol:
            print("Converged in", k, "iterations")
            return theta_new

        theta = theta_new

    print("Max iterations reached")
    return theta
