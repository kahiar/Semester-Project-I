import numpy as np
import matplotlib.pyplot as plt

# Fonction générale pour tracer le processus de comptage N(t) à partir des événements simulés

def plot_counting_process(events):

    # Ajouter 0 au début pour démarrer à N(0)=0
    times = np.concatenate(([0], events))
    counts = np.arange(len(times))

    plt.figure()
    plt.step(times, counts, where='post')
    plt.xlabel("Time")
    plt.ylabel("N(t)")
    plt.title("Hawkes Counting Process")
    plt.grid(True)
    plt.show()

# Fonction spécifique pour tracer N(t) avec la ligne théorique pour le kernel exponentiel (CAS STABLE !)

def plot_counting_process_exp(events, lambda0, alpha, beta):

    # Ajouter 0 au début pour démarrer à N(0)=0
    times = np.concatenate(([0], events))
    counts = np.arange(len(times))

    plt.figure()
    plt.step(times, counts, where='post', label="Counting process")

    if alpha / beta < 1:
        #raise ValueError("The theoretical asymptotic slope only makes sense in the stable case alpha/beta < 1")
        slope = lambda0 / (1 - alpha / beta)
        t_line = np.array([0, times[-1]])
        y_line = slope * t_line

        plt.plot(t_line, y_line, 'r--', linewidth=2, label=fr"Theoretical line: slope = {slope:.3f}")



    plt.xlabel("Time")
    plt.ylabel("N(t)")
    plt.title("Hawkes Counting Process")
    plt.grid(True)
    plt.legend()
    plt.show()


def plot_counting_process_B1(events, lambda0, coeffs, beta):

    # Ajouter 0 au début pour démarrer à N(0)=0
    times = np.concatenate(([0], events))
    counts = np.arange(len(times))

    plt.figure()
    plt.step(times, counts, where='post', label="Counting process")
    h_norm1 = np.sum(coeffs)*(1-np.exp(-beta))/beta
    print(h_norm1)

    if h_norm1 < 1:
        slope = lambda0 / (1 - h_norm1)
        t_line = np.array([0, times[-1]])
        y_line = slope * t_line

        plt.plot(t_line, y_line, 'r--', linewidth=2, label=fr"Theoretical line: slope = {slope:.3f}")

        plt.xlabel("Time")
        plt.ylabel("N(t)")
        plt.title("Hawkes Counting Process")
        plt.grid(True)
        plt.legend()
        plt.show()
    else:
        plt.xlabel("Time")
        plt.ylabel("N(t)")
        plt.title("Hawkes Counting Process")
        plt.grid(True)
        plt.legend()
        plt.show()


def plot_counting_process_B2(events, lambda0, coeffs, beta):

    # Ajouter 0 au début pour démarrer à N(0)=0
    times = np.concatenate(([0], events))
    counts = np.arange(len(times))

    plt.figure()
    plt.step(times, counts, where='post', label="Counting process")
    h_norm1 = np.sum(coeffs)*((1-np.exp(-beta))/beta)**2
    print(h_norm1)
    slope = lambda0 / (1 - h_norm1)
    t_line = np.array([0, times[-1]])
    y_line = slope * t_line

    plt.plot(t_line, y_line, 'r--', linewidth=2, label=fr"Theoretical line: slope = {slope:.3f}")

    plt.xlabel("Time")
    plt.ylabel("N(t)")
    plt.title("Hawkes Counting Process")
    plt.grid(True)
    plt.legend()
    plt.show()


# Fonction pour tracer l'intensité λ(t) à partir des événements simulés et des paramètres du kernel exponentiel

def plot_intensity(events, lambda0, alpha, beta, T_max, n_points=2000):
 
    if len(events) == 0:
        print("No events to plot.")
        return

    #T_max = events[-1] * 1.05  # petite marge visuelle
    t_grid = np.linspace(0, T_max, n_points)

    lambda_values = np.zeros_like(t_grid)

    for i, t in enumerate(t_grid):
        lambda_t = lambda0
        for ti in events:
            if ti < t:
                lambda_t += alpha * np.exp(-beta * (t - ti))
        lambda_values[i] = lambda_t

    plt.figure(figsize=(10, 5))
    plt.plot(t_grid, lambda_values, label=r'$\lambda(t)$')

    # Lignes verticales aux événements
    for ti in events:
        plt.axvline(ti, linestyle='--', alpha=0.3)
        if ti < T_max:
            break

    plt.xlabel("Time")
    plt.ylabel("Intensity")
    plt.title("Hawkes Process Intensity λ(t)")
    plt.legend()
    plt.grid(True)
    plt.show()


# Fonction pour tracer le nombre d'arrivées entre 0 et / t -> doit converger vers la pente

def plot_arrival_rate_ratio_events(events, lambda0, alpha, beta):
    """
    Trace f(t_i) = i / t_i aux temps d'événements t_i.
    """

    events = np.asarray(events)
    counts = np.arange(1, len(events) + 1)
    f_t = counts / events

    plt.figure()
    plt.plot(events, f_t, label=r"$N(t_i)/t_i$")

    theoretical_limit = lambda0 / (1 - alpha / beta)
    plt.axhline(
        y=theoretical_limit,
        color='red',
        linestyle='--',
        linewidth=2,
        label=fr"Theoretical limit = {theoretical_limit:.3f}"
    )

    plt.xlabel("t")
    plt.ylabel(r"$N(t)/t$")
    plt.title(r"Plot of $N(t_i)/t_i$ at event times")
    plt.grid(True)
    plt.legend()
    plt.show()
    