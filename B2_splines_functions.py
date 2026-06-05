import numpy as np
from simu_functions import *


class BSplineOrder2:
    
    def __init__(self, beta, shifts, coeffs):
        self.beta = beta
        self.shifts = np.array(shifts)
        self.coeffs = np.array(coeffs)
        self.L = self.shifts.max() + 2
        
    def basis2(self, t):
        """Beta_2(t)"""
        return (
            (t * np.exp(-self.beta * t)) * (0 <= t) * (t <= 1)
            + ((2 - t) * np.exp(-self.beta * t)) * (1 <= t) * (t <= 2)
        )
        
    def kernel2(self, t):
        """h(t) = sum c_i * beta(t - shift_i)"""
        if type(t) == float or type(t) == int:
            return self.coeffs.dot(self.basis2(t - self.shifts))
        else:
            if t.ndim == 2:
                return np.tensordot(self.coeffs, self.basis2(t[None, ...] - self.shifts[..., None, None]), axes=(0,0))
            if t.ndim == 1:
                return self.coeffs.dot(self.basis2(t[None, ...] - self.shifts[..., None]))



def compute_Aks_B2(times, shifts, beta):
    n = len(times)
    K = len(shifts)

    Aks = np.zeros((n, K))

    for i in range(n):
        ti = times[i]
        for k, sk in enumerate(shifts):
            val = 0.0
            for j in range(i):
                u = ti - times[j] - sk
                if 0 <= u <= 1:
                    val += u * np.exp(-beta * u)
                elif 1 < u <= 2:
                    val += (2 - u) * np.exp(-beta * u)

            Aks[i, k] = val

    return Aks


def compute_Aks_opt_B2(times, shifts, beta):
    n = len(times)
    K = len(shifts)

    Aks = np.zeros((n, K))

    for k, sk in enumerate(shifts):

        # pointeurs pour les 2 fenêtres
        ptr0_left = 0   # u > 0
        ptr0_right = 0  # u <= 1

        ptr1_left = 0   # u > 1
        ptr1_right = 0  # u <= 2

        # sommes récursives
        S1_0 = 0.0  # pour [0,1]
        S2_0 = 0.0

        S1_1 = 0.0  # pour [1,2]
        S2_1 = 0.0

        for i in range(n):
            ti = times[i]

            # décroissance exponentielle
            if i > 0:
                dt = ti - times[i-1]
                decay = np.exp(-beta * dt)

                # sauvegarder anciennes valeurs
                S1_0_old = S1_0
                S1_1_old = S1_1

                # update S1
                S1_0 *= decay
                S1_1 *= decay

                # update S2 (CORRECT)
                S2_0 = decay * (S2_0 + dt * S1_0_old)
                S2_1 = decay * (S2_1 + dt * S1_1_old)

            # bornes
            left0 = ti - sk - 1
            right0 = ti - sk

            left1 = ti - sk - 2
            right1 = ti - sk - 1

            # fenêtre [0,1]
            while ptr0_right < i and times[ptr0_right] <= right0:
                tj = times[ptr0_right]
                u = ti - tj - sk

                val = np.exp(-beta * u)

                S1_0 += val
                S2_0 += u * val

                ptr0_right += 1

            while ptr0_left < i and times[ptr0_left] < left0:
                tj = times[ptr0_left]
                u = ti - tj - sk

                val = np.exp(-beta * u)

                S1_0 -= val
                S2_0 -= u * val

                ptr0_left += 1

            # fenêtre [1,2]
            while ptr1_right < i and times[ptr1_right] <= right1:
                tj = times[ptr1_right]
                u = ti - tj - sk

                val = np.exp(-beta * u)

                S1_1 += val
                S2_1 += u * val

                ptr1_right += 1

            while ptr1_left < i and times[ptr1_left] < left1:
                tj = times[ptr1_left]
                u = ti - tj - sk

                val = np.exp(-beta * u)

                S1_1 -= val
                S2_1 -= u * val

                ptr1_left += 1

            # combinaison finale
            Aks[i, k] = S2_0 + (2 * S1_1 - S2_1)

    return Aks


def compute_Bks_B2(times, T, shifts, beta):
    times = np.array(times)
    K = len(shifts)

    Bks = np.zeros(K)

    for k, sk in enumerate(shifts):
        total = 0.0
        for tj in times:
            u_max = T - tj - sk
            if u_max <= 0:
                continue

            # partie [0,1]
            if u_max <= 1:
                total += (1 - (1 + beta*u_max)*np.exp(-beta*u_max)) / beta**2
            else:
                total += (1 - (1 + beta)*np.exp(-beta)) / beta**2
                # partie [1,2]
                if u_max <= 2:
                    a = 1
                    b = u_max
                else:
                    a = 1
                    b = 2
                # primitive de (2-u)e^{-βu}
                def F(u):
                    return (- (2-u)*np.exp(-beta*u)/beta
                            + np.exp(-beta*u)/beta**2)

                total += F(b) - F(a) # pour éviter de faire deux fois le meme calcul

        Bks[k] = total

    return Bks


def norm_h_b2(coeffs, beta):

    coeffs = np.asarray(coeffs)
    factor = ((1 - np.exp(-beta))/beta)**2
    
    return np.sum(coeffs) * factor


def gradient_b2(theta, T, Aks, Bks):

    lambda0 = theta[0]
    coeffs = theta[1:]

    lambda_t = lambda0 + Aks @ coeffs

    # gradient lambda0
    grad_lambda0 = -np.sum(1 / lambda_t) + T

    # gradient coeffs
    grad_coeffs = -np.sum(Aks / lambda_t[:, None], axis=0) + Bks

    return np.concatenate([[grad_lambda0], grad_coeffs])


def gradient_descent_b2(times, T, shifts, beta,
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
    Aks = compute_Aks_opt_B2(times, shifts, beta)
    Bks = compute_Bks_B2(times, T, shifts, beta)

    for k in range(max_iter):

        grad = gradient_b2(theta, T, Aks, Bks)

        theta_new = theta - step * grad

        diff = np.linalg.norm(theta_new - theta) / np.linalg.norm(theta)

        if diff <= tol:
            print("Converged in", k, "iterations")
            return theta_new

        theta = theta_new

    print("Max iterations reached")
    return theta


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
        #print(relevant_events)

        # intensité au candidat
        lambda_candidate = lambda0 + sum(kernel(t_candidate - ti) for ti in relevant_events)

        # accept/reject
        if np.random.uniform() <= lambda_candidate / lambda_star:
            events.append(t_candidate)
            # recalcul AVEC le nouvel event
            #idx = find_start_index(events, t_candidate, kernel)
            #relevant_events = events[idx:]
            relevant_events.append(t_candidate)
            lambda_star = lambda0 + float(find_kernel_max(kernel, t_candidate, L, np.array(relevant_events)))

        t = t_candidate

    return np.array(events)


# Fonction que j'ai rajouté pour rendre l'algo de thinning indépendant du kernel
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