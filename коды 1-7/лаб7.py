import numpy as np
import matplotlib.pyplot as plt

# ЛР 7. Движение ядра ферромагнитного вихря.
# Численный пример в нормированных единицах:
# G и D - коэффициенты гироскопической и диссипативной сил,
# k - коэффициент восстанавливающей силы.
G = 6.0
D = 0.6
k = 1.0

# Начальное смещение ядра вихря (нм)
x0 = 10.0
y0 = 0.0

# Временная сетка (условные единицы времени)
t_start = 0.0
t_end = 160.0
dt = 0.01
time = np.arange(t_start, t_end + dt, dt)

def derivatives(state):
    """Правая часть уравнений движения (23)."""
    x, y = state
    denom = G**2 + D**2

    # Уравнения с возвращающей силой к равновесию:
    # D*x' - G*y' = -k*x
    # G*x' + D*y' = -k*y
    dx = -k * (D*x + G*y) / denom
    dy =  k * (G*x - D*y) / denom
    return np.array([dx, dy])

def rk4_step(state, step):
    k1 = derivatives(state)
    k2 = derivatives(state + 0.5 * step * k1)
    k3 = derivatives(state + 0.5 * step * k2)
    k4 = derivatives(state + step * k3)
    return state + step * (k1 + 2*k2 + 2*k3 + k4) / 6.0

trajectory = np.zeros((len(time), 2))
trajectory[0] = [x0, y0]

for i in range(len(time) - 1):
    trajectory[i + 1] = rk4_step(trajectory[i], dt)

x = trajectory[:, 0]
y = trajectory[:, 1]

# Параметры уравнения (24): q'' + 2*gamma*q' + omega0^2*q = 0
gamma = k * D / (G**2 + D**2)
omega0_sq = k**2 / (G**2 + D**2)
omega0 = np.sqrt(omega0_sq)

print("Параметры модели:")
print(f"gamma = {gamma:.6f}")
print(f"omega0 = {omega0:.6f}")
print(f"Начальное положение: x0={x0}, y0={y0}")
print(f"Конечное смещение: x={x[-1]:.6f}, y={y[-1]:.6f}")

plt.figure(figsize=(7, 6))
plt.plot(x, y, label="Траектория ядра")
plt.scatter([x0], [y0], marker="o", label="Начальное положение")
plt.scatter([x[-1]], [y[-1]], marker="x", label="Конечное положение")
plt.xlabel("x, нм")
plt.ylabel("y, нм")
plt.title("Траектория движения ядра вихря")
plt.axis("equal")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig("LR7_vortex_xy.png", dpi=200)
plt.show()

plt.figure(figsize=(8, 5))
plt.plot(time, x, label="x(t)")
plt.plot(time, y, label="y(t)")
plt.xlabel("Время, условные единицы")
plt.ylabel("Координата, нм")
plt.title("Зависимость координат ядра вихря от времени")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig("LR7_vortex_time.png", dpi=200)
plt.show()