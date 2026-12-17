import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_bvp

# Параметры материала (пример из методички)
A = 2.0e-11          # Дж/м
K = 4.0e4            # Дж/м^3
Ms = 1.7e6           # А/м
mu0 = 4.0e-7 * np.pi # Гн/м

Delta0 = np.sqrt(A / K)
delta0 = np.pi * Delta0
Hk = 2.0 * K / (mu0 * Ms)
h_values = [0.0, 0.05, 0.10, 0.20]
L = 5.0 * np.pi       # x/Delta0 от -5*pi до +5*pi

def equations(u, y, h):
    """Безразмерное уравнение: theta'' = sin(theta)cos(theta)-h*cos(theta)."""
    theta, dtheta = y
    return np.vstack((dtheta,
                      np.sin(theta) * np.cos(theta) - h * np.cos(theta)))

def solve_wall(h, previous=None):
    u = np.linspace(-L, L, 1200)
    # В поперечном поле равновесные домены немного наклонены:
    # theta_L=asin(h), theta_R=pi-asin(h).
    theta_left = np.arcsin(h)
    theta_right = np.pi - np.arcsin(h)

    if previous is None:
        z = (1.0 + np.tanh(u / 2.0)) / 2.0
        theta_guess = theta_left + (theta_right-theta_left) * z
    else:
        theta_guess = np.interp(u, previous.x, previous.y[0])
    guess = np.vstack((theta_guess, np.gradient(theta_guess, u)))

    def boundary(ya, yb):
        return np.array([ya[0] - theta_left, yb[0] - theta_right])

    solution = solve_bvp(
        lambda x, y: equations(x, y, h),
        boundary, u, guess, tol=1e-6, max_nodes=50000
    )
    if not solution.success:
        raise RuntimeError(solution.message)
    return solution

def wall_width(solution):
    """Ширина по уровням theta=0.1*pi и theta=0.9*pi."""
    u = np.linspace(-L, L, 20000)
    theta = solution.sol(u)[0]
    x1 = np.interp(0.1*np.pi, theta, u)
    x2 = np.interp(0.9*np.pi, theta, u)
    return x2-x1, 0.5*(x1+x2)

def main():
    solutions = {}
    widths = {}
    centers = {}
    previous = None

    for h in h_values:
        sol = solve_wall(h, previous)
        solutions[h] = sol
        widths[h], centers[h] = wall_width(sol)
        previous = sol

    # Параметры и результаты
    print("Параметры материала:")
    print(f"Delta0 = {Delta0*1e9:.3f} нм")
    print(f"delta0 = pi*Delta0 = {delta0*1e9:.3f} нм")
    print(f"Hk = {Hk/1e3:.3f} кА/м")
    print("\\nРезультаты:")
    print("H_perp/Hk   delta(H)/delta(0)   центр/Delta0")
    for h in h_values:
        print(f"{h:8.2f}   {widths[h]/widths[0]:18.6f}   {centers[h]:12.6e}")

    # График угловых профилей
    u = np.linspace(-L, L, 1400)
    plt.figure(figsize=(8, 5))
    for h, sol in solutions.items():
        plt.plot(u, sol.sol(u)[0]/np.pi, label=f"Hperp/Hk={h:.2f}")
    plt.xlabel("x / Delta0")
    plt.ylabel("theta / pi")
    plt.title("Профиль угла намагниченности")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig("profile_theta.png", dpi=180)
    plt.show()

    # Компоненты намагниченности при H=0
    theta0 = solutions[0.0].sol(u)[0]
    plt.figure(figsize=(8, 5))
    plt.plot(u, np.cos(theta0), label="Mz / Ms")
    plt.plot(u, np.sin(theta0), label="Mx / Ms")
    plt.xlabel("x / Delta0")
    plt.ylabel("Нормированная намагниченность")
    plt.title("Компоненты намагниченности без поля")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig("magnetization_zero_field.png", dpi=180)
    plt.show()

    # Ширина границы в поперечном поле
    h_plot = np.array(h_values)
    ratio_plot = np.array([widths[h]/widths[0] for h in h_values])
    plt.figure(figsize=(7, 5))
    plt.plot(h_plot, ratio_plot, "o-", label="Численный расчёт")
    plt.xlabel("Hperp / Hk")
    plt.ylabel("delta(H) / delta(0)")
    plt.title("Зависимость ширины доменной границы от поля")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig("wall_width.png", dpi=180)
    plt.show()

if __name__ == "__main__":
    main()