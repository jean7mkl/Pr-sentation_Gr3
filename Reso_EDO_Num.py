import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import quad, solve_ivp
from scipy.optimize import root_scalar

class EDOSolver:
    def __init__(self, g_func):
        """
        Initialise le solveur avec la fonction non-linéaire g(Q).
        """
        self.g = g_func

    def G(self, Q):
        """Calcule l'intégrale de g de 0 à Q."""
        result, _ = quad(self.g, 0, Q)
        return result

    def P(self, x):
        """Calcule la fonction P(x) = -2/x^2 * G(x)."""
        if x == 0:
            return 0  # Limite pour éviter la division par zéro
        return -2.0 / (x**2) * self.G(x)

    def P_prime(self, x):
        """Calcule la dérivée analytique P'(x)."""
        return -(2.0 / x) * self.P(x) - (2.0 / x**2) * self.g(x)

    def find_critical_c(self, bracket):
        """
        Trouve la valeur c > 0 telle que P'(c) = 0 sur l'intervalle donné.
        Utilise la méthode de Brent.
        """
        sol = root_scalar(self.P_prime, bracket=bracket, method='brentq')
        if sol.converged:
            c = sol.root
            mu = self.P(c)
            return c, mu
        else:
            raise ValueError("Impossible de trouver c dans l'intervalle donné.")

    def solve_trajectory(self, c, mu, x_span, num_points=1000):
        """
        Résout l'EDO Q' = -sqrt(mu * Q^2 + 2 * G(Q)).
        On commence légèrement en dessous de c pour sortir de l'équilibre instable.
        """
        # Définition de l'équation du premier ordre
        def dQ_dx(x, Q):
            # Q[0] est la valeur scalaire de Q
            val = mu * Q[0]**2 + 2 * self.G(Q[0])
            # Protection contre les légères erreurs numériques rendant val < 0
            val = max(val, 0) 
            return [-np.sqrt(val)]

        # Condition initiale : on part très proche de c (c - epsilon)
        # pour forcer la dynamique à s'enclencher.
        epsilon = 1e-5
        Q0 = [c - epsilon]

        # Résolution via Runge-Kutta 45 (DOP853 est excellent pour une grande précision)
        sol = solve_ivp(dQ_dx, x_span, Q0, method='DOP853', dense_output=True, rtol=1e-8, atol=1e-8)
        
        x_eval = np.linspace(x_span[0], x_span[1], num_points)
        Q_eval = sol.sol(x_eval)[0]
        
        return x_eval, Q_eval

# ==========================================
# EXEMPLE D'UTILISATION (SCRIPT PRINCIPAL)
# ==========================================
if __name__ == "__main__":
    # Définition d'une fonction g(Q) arbitraire pour tester le modèle
    # Exemple physique (type Allen-Cahn) : g(Q) = Q^3 - 2*Q^2
    def my_g(Q):
        return Q**3 - 2 * Q**2

    # 1. Initialisation
    solver = EDOSolver(my_g)

    # 2. Recherche de c (On cherche entre 0.1 et 3.0 par exemple)
    try:
        c, mu = solver.find_critical_c(bracket=[0.1, 3.0])
        print(f"Convergence réussie : c = {c:.4f}, mu = {mu:.4f}")

        # 3. Vérification de la condition de stabilité P(x) < P(c)
        x_test = np.linspace(0.01, c - 0.01, 100)
        p_values = [solver.P(x) for x in x_test]
        if np.all(np.array(p_values) < mu):
            print("Condition de stabilité P(x) < P(c) validée.")
        else:
            print("Attention : La condition de stabilité n'est pas strictement respectée.")

        # 4. Résolution de l'EDO
        # On intègre sur un domaine x de 0 à 20
        x_span = (0, 20)
        x_vals, Q_vals = solver.solve_trajectory(c, mu, x_span)

        # 5. Visualisation (génération de la courbe)
        plt.figure(figsize=(10, 6))
        plt.plot(x_vals, Q_vals, label="Q(x)", color="#2c3e50", linewidth=2)
        plt.axhline(0, color="gray", linestyle="--", linewidth=1)
        plt.axhline(c, color="red", linestyle="--", alpha=0.5, label=f"Asymptote c={c:.2f}")
        plt.title("Profil de la solution Q(x)", fontsize=14)
        plt.xlabel("Espace x", fontsize=12)
        plt.ylabel("Q(x)", fontsize=12)
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.show()

    except Exception as e:
        print(f"Erreur lors de la résolution : {e}")