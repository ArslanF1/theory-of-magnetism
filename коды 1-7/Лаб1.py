import numpy as np
import matplotlib.pyplot as plt

# --- 1. Расчет астроиды Стонера-Вольфарта ---
phi_ast = np.linspace(0, 2 * np.pi, 1000)
hx_ast = -np.sin(phi_ast)**3
hz_ast = np.cos(phi_ast)**3

# --- 2. Метод Ньютона-Рафсона ---
def solve_newton(h, theta, phi_init, eps=1e-6, max_iter=100):
    phi = phi_init
    for _ in range(max_iter):
        f = 0.5 * np.sin(2 * phi) - h * np.sin(theta - phi)
        df = np.cos(2 * phi) + h * np.cos(theta - phi)
        if df <= 0:
            phi += 0.1
            continue
        dphi = f / df
        phi_new = phi - dphi
        if abs(dphi) < eps:
            return phi_new
        phi = phi_new
    return phi

def calculate_hysteresis(theta_deg, h_max=1.5, n_points=500):
    theta = np.radians(theta_deg)
    h_forward = np.linspace(h_max, -h_max, n_points)
    h_backward = np.linspace(-h_max, h_max, n_points)

    m_forward, m_backward = [], []

    phi_prev = theta
    for h in h_forward:
        phi_sol = solve_newton(h, theta, phi_prev)
        m_forward.append(np.cos(theta - phi_sol))
        phi_prev = phi_sol

    phi_prev = theta + np.pi
    for h in h_backward:
        phi_sol = solve_newton(h, theta, phi_prev)
        m_backward.append(np.cos(theta - phi_sol))
        phi_prev = phi_sol

    h_all = np.concatenate([h_forward, h_backward])
    m_all = np.concatenate([m_forward, m_backward])
    return h_all, m_all

# --- 3. Коэрцитивная сила ---
def coercivity(h, m):
    idx = np.where(np.diff(np.sign(m)))[0]
    if len(idx) == 0:
        return 0.0
    i = idx[0]
    hc = h[i] - m[i] * (h[i+1] - h[i]) / (m[i+1] - m[i])
    return abs(hc)

# --- 4. Петли гистерезиса ---
angles = [0, 30, 45, 60, 90]
plt.figure(figsize=(10, 6))

hc_values = {}
for ang in angles:
    h, m = calculate_hysteresis(ang)
    plt.plot(h, m, label=f"theta={ang} deg")
    hc_values[ang] = coercivity(h, m)

plt.xlabel("h")
plt.ylabel("m")
plt.title("Hysteresis loops")
plt.grid(True, alpha=0.3)
plt.legend()
plt.axhline(0, color="k", lw=0.5)
plt.axvline(0, color="k", lw=0.5)
plt.tight_layout()
plt.show()

# --- 5. Астроида ---
plt.figure(figsize=(7, 7))
plt.plot(hx_ast, hz_ast, "b-", lw=2, label="Astroid")
plt.fill(hx_ast, hz_ast, alpha=0.1, color="blue")

for ang in angles:
    t = np.radians(ang)
    hcr = 1.0 / (np.sin(t)**(2/3) + np.cos(t)**(2/3))**1.5
    plt.plot(hcr * np.sin(t), hcr * np.cos(t), "ro", ms=7, label=f"theta={ang}")

plt.xlabel("h_x")
plt.ylabel("h_z")
plt.title("Stoner-Wohlfarth astroid")
plt.grid(True, alpha=0.3)
plt.legend(loc="upper right", fontsize=8)
plt.axis("equal")
plt.axhline(0, color="k", lw=0.5)
plt.axvline(0, color="k", lw=0.5)
plt.tight_layout()
plt.show()

# --- 6. Вывод ---
print("Coercive field h_c:")
for ang in angles:
    print(f"theta = {ang:2d} deg : h_c = {hc_values[ang]:.4f}")
print("h_crit(45 deg) =", round(1.0 / (np.sin(np.pi/4)**(2/3) + np.cos(np.pi/4)**(2/3))**1.5, 4))