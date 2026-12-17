import numpy as np
import matplotlib.pyplot as plt

# Параметры из методички (СГС)
TC = 300.0          # K
TN = 280.0          # K
aP = 5.0e-4         # K^-1
bP = 5.0e-8         # ед. СГСЭ^-2 * см^3
aM = 30.0           # K^-1
bM = 300.0          # Гс^-2
kappa = -1.0e-3     # ед. СГСЭ^-2 * Гс^-2 * эрг

D = bP*bM - kappa**2
if D <= 0:
    raise ValueError("Нарушено условие слабой связи: bP*bM-kappa^2 должно быть > 0")

def shifted_magnetic_temperature():
    """Переход FE -> MF: alphaM + kappa*P_FE^2 = 0."""
    return (aM*TN - kappa*aP*TC/bP) / (aM - kappa*aP/bP)

def calculate(T):
    """Возвращает P, M, фазу, chi_e и chi_m для заданной температуры."""
    alpha_p = aP*(T-TC)
    alpha_m = aM*(T-TN)
    t_shift = shifted_magnetic_temperature()

    if T > TC:
        # Парафаза
        P2, M2 = 0.0, 0.0
        phase = "Парафаза"
        chi_e = 1.0/alpha_p
        chi_m = 1.0/alpha_m

    elif T > t_shift:
        # Сегнетоэлектрическая фаза: P != 0, M = 0
        P2 = -alpha_p/bP
        M2 = 0.0
        phase = "Сегнетоэлектрическая"
        chi_e = 1.0/(-2.0*alpha_p)
        denom_m = alpha_m + kappa*P2
        chi_m = np.inf if abs(denom_m) < 1e-14 else 1.0/denom_m

    else:
        # Мультиферроидная фаза: P != 0, M != 0
        P2 = (-alpha_p*bM + kappa*alpha_m)/D
        M2 = (-alpha_m*bP + kappa*alpha_p)/D
        P2, M2 = max(P2, 0.0), max(M2, 0.0)
        phase = "Мультиферроидная"

        # Гессиан по P и M в равновесии
        h11 = 2.0*bP*P2
        h22 = 2.0*bM*M2
        h12 = 2.0*kappa*np.sqrt(P2*M2)
        det_h = h11*h22-h12*h12
        if det_h <= 1e-14:
            chi_e, chi_m = np.inf, np.inf
        else:
            # Диагональные элементы обратной матрицы Гессе
            chi_e = h22/det_h
            chi_m = h11/det_h

    return np.sqrt(P2), np.sqrt(M2), phase, chi_e, chi_m

def main():
    temperatures = np.arange(0.0, 350.0+0.1, 0.1)
    p_values, m_values, phases = [], [], []
    chi_e_values, chi_m_values = [], []

    for temp in temperatures:
        p, m, phase, ce, cm = calculate(temp)
        p_values.append(p)
        m_values.append(m)
        phases.append(phase)
        chi_e_values.append(ce)
        chi_m_values.append(cm)

    p_values = np.array(p_values)
    m_values = np.array(m_values)
    chi_e_values = np.array(chi_e_values)
    chi_m_values = np.array(chi_m_values)

    t_shift = shifted_magnetic_temperature()
    print("Условие слабой связи:")
    print(f"bP*bM-kappa^2 = {D:.6e} > 0")
    print(f"Сдвинутая температура магнитного перехода = {t_shift:.3f} K")
    print("\\nКонтрольные значения параметров порядка:")
    print("T (K)      Pz (microC/cm^2)      Mz (G)       Фаза")
    for temp in [0, 100, 200, 280, 284, 286, 290, 299, 301, 350]:
        p, m, phase, ce, cm = calculate(float(temp))
        print(f"{temp:5.1f}      {p/3000:12.6f}      {m:10.6f}   {phase}")

    # График Pz и Mz (разные масштабы по вертикальным осям)
    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax1.plot(temperatures, p_values/3000.0, label="Pz, мкКл/см?")
    ax1.set_xlabel("Температура T, K")
    ax1.set_ylabel("Pz, мкКл/см?")
    ax1.grid(True)
    ax2 = ax1.twinx()
    ax2.plot(temperatures, m_values, "--", label="Mz, Гс")
    ax2.set_ylabel("Mz, Гс")
    for x in [TN, t_shift, TC]:
        ax1.axvline(x, color="gray", linestyle=":")
    lines = ax1.get_lines()[:1] + ax2.get_lines()[:1]
    ax1.legend(lines, [line.get_label() for line in lines], loc="upper left")
    plt.title("Температурные зависимости параметров порядка")
    fig.tight_layout()
    plt.savefig("lab4_order_parameters.png", dpi=180)
    plt.show()

    # График восприимчивостей
    fig, ax1 = plt.subplots(figsize=(8, 5))
    mask_e = np.isfinite(chi_e_values) & (chi_e_values > 0)
    mask_m = np.isfinite(chi_m_values) & (chi_m_values > 0)
    ax1.plot(temperatures[mask_e], chi_e_values[mask_e], label="chi_e")
    ax1.set_yscale("log")
    ax1.set_xlabel("Температура T, K")
    ax1.set_ylabel("Диэлектрическая восприимчивость chi_e")
    ax1.grid(True, which="both")
    ax2 = ax1.twinx()
    ax2.plot(temperatures[mask_m], chi_m_values[mask_m], "--",
             color="tab:orange", label="chi_m")
    ax2.set_yscale("log")
    ax2.set_ylabel("Магнитная восприимчивость chi_m")
    for x in [t_shift, TC]:
        ax1.axvline(x, color="gray", linestyle=":")
    lines = ax1.get_lines() + ax2.get_lines()
    ax1.legend(lines, [line.get_label() for line in lines], loc="upper left")
    plt.title("Температурные зависимости восприимчивостей")
    fig.tight_layout()
    plt.savefig("lab4_susceptibilities.png", dpi=180)
    plt.show()

if __name__ == "__main__":
    main()