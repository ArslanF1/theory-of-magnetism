import numpy as np
import matplotlib.pyplot as plt

# Исходные параметры (система СГС)
M0 = 20.0
A = 2.0e-7
K = 2.5e4
alpha = 0.05
gamma = 1.76e7

# Параметры численного интегрирования
T_END = 300e-9
DT = 0.05e-9
N_STEPS = int(round(T_END / DT))
TIME = np.linspace(0.0, T_END, N_STEPS + 1)

def material_parameters(K_value):
    delta0 = np.sqrt(A / K_value)
    Q = K_value / (2.0 * np.pi * M0**2)
    H_W = 2.0 * np.pi * alpha * M0
    omega_m = 4.0 * np.pi * gamma * M0
    mobility = gamma * delta0 / alpha
    V_W = 2.0 * np.pi * M0 * gamma * delta0 / np.sqrt(
        1.0 + 1.0 / (2.0 * Q)
    )
    return delta0, Q, H_W, omega_m, mobility, V_W

def rhs(phi, H, parameters):
    delta0, Q, H_W, omega_m, _, _ = parameters
    phi_dot = gamma * H_W / (1.0 + alpha**2) * (
        H / H_W - np.sin(2.0 * phi)
    )
    delta_phi = delta0 / np.sqrt(
        1.0 + np.sin(phi)**2 / Q
    )
    velocity = (
        omega_m * np.sin(phi) * np.cos(phi) + alpha * phi_dot
    ) * delta_phi
    return phi_dot, velocity

def integrate_wall(H, parameters):
    phi = np.zeros(N_STEPS + 1)
    q = np.zeros(N_STEPS + 1)
    velocity = np.zeros(N_STEPS + 1)

    for i in range(N_STEPS):
        p = phi[i]

        k1_phi, k1_q = rhs(p, H, parameters)
        k2_phi, k2_q = rhs(p + 0.5 * DT * k1_phi, H, parameters)
        k3_phi, k3_q = rhs(p + 0.5 * DT * k2_phi, H, parameters)
        k4_phi, k4_q = rhs(p + DT * k3_phi, H, parameters)

        phi[i + 1] = p + DT * (
            k1_phi + 2.0 * k2_phi + 2.0 * k3_phi + k4_phi
        ) / 6.0

        q[i + 1] = q[i] + DT * (
            k1_q + 2.0 * k2_q + 2.0 * k3_q + k4_q
        ) / 6.0

        velocity[i] = rhs(phi[i], H, parameters)[1]

    velocity[-1] = rhs(phi[-1], H, parameters)[1]
    return phi, q, velocity

def stationary_velocity(H, parameters):
    delta0, Q, H_W, omega_m, _, _ = parameters
    ratio = H / H_W
    if ratio < 0.0 or ratio > 1.0:
        return np.nan

    phi_stationary = 0.5 * np.arcsin(ratio)
    delta_phi = delta0 / np.sqrt(
        1.0 + np.sin(phi_stationary)**2 / Q
    )
    return omega_m * delta_phi * np.sin(phi_stationary) * np.cos(
        phi_stationary
    )

def cycle_average_velocity(H, parameters, points=20000):
    delta0, Q, H_W, omega_m, _, _ = parameters
    if H <= H_W:
        return stationary_velocity(H, parameters)

    phi_grid = np.linspace(0.0, np.pi, points, endpoint=False)
    phi_dot = gamma * H_W / (1.0 + alpha**2) * (
        H / H_W - np.sin(2.0 * phi_grid)
    )
    delta_phi = delta0 / np.sqrt(
        1.0 + np.sin(phi_grid)**2 / Q
    )
    velocity = (
        omega_m * np.sin(phi_grid) * np.cos(phi_grid)
        + alpha * phi_dot
    ) * delta_phi

    period_integrand = 1.0 / phi_dot
    displacement_integrand = velocity / phi_dot
    period = np.trapz(period_integrand, phi_grid)
    displacement = np.trapz(displacement_integrand, phi_grid)
    return displacement / period

def plot_stationary_regime(parameters):
    delta0, Q, H_W, omega_m, mobility, V_W = parameters
    field_ratios = [0.2, 0.6, 0.95]

    fig, axes = plt.subplots(2, 1, figsize=(9, 8))
    for ratio in field_ratios:
        H = ratio * H_W
        phi, q, velocity = integrate_wall(H, parameters)
        axes[0].plot(TIME * 1e9, velocity, label=f"H/HW = {ratio:.2f}")
        axes[1].plot(TIME * 1e9, phi, label=f"H/HW = {ratio:.2f}")

        theoretical_phi = 0.5 * np.arcsin(ratio)
        print(
            f"Стационарный режим H/HW={ratio:.2f}: "
            f"phi(300 нс)={phi[-1]:.6f} рад, "
            f"теория={theoretical_phi:.6f} рад, "
            f"V(300 нс)={velocity[-1]:.3f} см/с"
        )

    axes[0].set_xlabel("Время, нс")
    axes[0].set_ylabel("Мгновенная скорость V, см/с")
    axes[0].set_title("Выход доменной стенки на стационарную скорость")
    axes[0].grid(True)
    axes[0].legend()

    axes[1].set_xlabel("Время, нс")
    axes[1].set_ylabel("Азимутальный угол phi, рад")
    axes[1].set_title("Эволюция азимутального угла")
    axes[1].grid(True)
    axes[1].legend()

    fig.tight_layout()
    plt.savefig("lab5_stationary.png",


)

def plot_oscillatory_regime(parameters):
    delta0, Q, H_W, omega_m, mobility, V_W = parameters
    field_ratios = [1.5, 3.0]

    fig, axes = plt.subplots(3, 1, figsize=(9, 10))
    for ratio in field_ratios:
        H = ratio * H_W
        phi, q, velocity = integrate_wall(H, parameters)
        label = f"H/HW = {ratio:.1f}"
        axes[0].plot(TIME * 1e9, velocity, label=label)
        axes[1].plot(TIME * 1e9, q * 1e4, label=label)
        axes[2].plot(TIME * 1e9, phi, label=label)

        print(
            f"Осциллирующий режим H/HW={ratio:.1f}: "
            f"средняя скорость за последние 100 нс = "
            f"{np.mean(velocity[int(200e-9 / DT):]):.3f} см/с"
        )

    axes[0].set_ylabel("V, см/с")
    axes[0].set_title("Мгновенная скорость при H > HW")
    axes[1].set_ylabel("q, мкм")
    axes[1].set_title("Смещение доменной стенки")
    axes[2].set_ylabel("phi, рад")
    axes[2].set_xlabel("Время, нс")
    axes[2].set_title("Азимутальный угол")

    for ax in axes:
        ax.grid(True)
        ax.legend()

    fig.tight_layout()
    plt.savefig("lab5_oscillatory.png", dpi=180)

def plot_velocity_field(parameters, title, filename, max_ratio=5.0):
    delta0, Q, H_W, omega_m, mobility, V_W = parameters
    ratios = np.linspace(0.05, max_ratio, 30)
    mean_velocities = []

    for ratio in ratios:
        H = ratio * H_W
        phi, q, velocity = integrate_wall(H, parameters)
        start = int(200e-9 / DT)
        mean_velocity = (q[-1] - q[start]) / (TIME[-1] - TIME[start])
        mean_velocities.append(mean_velocity)

    mean_velocities = np.asarray(mean_velocities)
    analytic = np.array([
        cycle_average_velocity(ratio * H_W, parameters)
        for ratio in ratios
    ])

    plt.figure(figsize=(9, 6))
    plt.plot(ratios, mean_velocities / V_W, "o",
             label="Численное моделирование (RK4)")
    plt.plot(ratios, analytic / V_W, "-",
             label="Среднее по периоду из уравнений модели")
    plt.xlabel("Приведённое поле H/HW")
    plt.ylabel("Средняя скорость <V>/VW")
    plt.title(title)
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(filename, dpi=180)

    return ratios, mean_velocities

def print_initial_calculation(parameters):
    delta0, Q, H_W, omega_m, mobility, V_W = parameters
    print("\nПРЕДВАРИТЕЛЬНЫЙ АНАЛИТИЧЕСКИЙ РАСЧЁТ")
    print(f"delta0 = {delta0:.6e} см = {delta0 * 1e4:.6f} мкм")
    print(f"Q = {Q:.6f}")
    print(f"Поле Уокера HW = {H_W:.6f} Э")
    print(f"Подвижность muD = {mobility:.6e} см/(с*Э)")
    print(f"Характеристическая частота omega_m = {omega_m:.6e} 1/с")
    print(f"Скорость Уокера VW = {V_W:.3f} см/с")
    print(f"Скорость Уокера VW = {V_W / 100:.3f} м/с")

def main():
    base_parameters = material_parameters(K)
    print_initial_calculation(base_parameters)

    plot_stationary_regime(base_parameters)
    plot_oscillatory_regime(base_parameters)

    ratios, velocities = plot_velocity_field(
        base_parameters,
        "Зависимость средней скорости от поля (Q > 1)",
        "lab5_velocity_high_Q.png",
        max_ratio=5.0
    )

    # Исследовательская часть: уменьшаем константу анизотропии
    K_low = 2.0e3
    low_Q_parameters = material_parameters(K_low)
    print("\nИССЛЕДОВАТЕЛЬСКАЯ ЧАСТЬ: МАЛЫЙ ФАКТОР КАЧЕСТВА")
    print_initial_calculation(low_Q_parameters)

    low_ratios, low_velocities = plot_velocity_field(
        low_Q_parameters,
        "Стационарная скорость при малом факторе качества Q < 1",
        "lab5_velocity_low_Q.png",
        max_ratio=1.0
    )

    maximum_index = np.nanargmax(low_velocities)
    print(
        f"\nМаксимум скорости при Q < 1: "
        f"Hm/HW = {low_ratios[maximum_index]:.4f}, "
        f"Vm = {low_velocities[maximum_index]:.3f} см/с, "
        f"Vm/VW = {low_velocities[maximum_index] / low_Q_parameters[5]:.4f}"
    )

    plt.show()

if __name__ == "__main__":
    main() 