import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# GRID
# ============================================================
n_theta = 120
n_phi = 240

theta = np.linspace(0.0, np.pi, n_theta)
phi = np.linspace(0.0, 2.0 * np.pi, n_phi)
THETA, PHI = np.meshgrid(theta, phi, indexing="ij")

ax = np.sin(THETA) * np.cos(PHI)
ay = np.sin(THETA) * np.sin(PHI)
az = np.cos(THETA)

# ============================================================
# ENERGY FUNCTIONS (dimensionless)
# ============================================================

def w_uniaxial_pos():
    # K1 > 0, K2 = 0 : w = K1 * (ax^2 + ay^2)
    return ax**2 + ay**2

def w_uniaxial_neg():
    # K1 < 0, K2 = 0 : w = -(ax^2 + ay^2)  -> easy plane
    return -(ax**2 + ay**2)

def w_cubic_pos():
    # K1c > 0 : w = ax^2 ay^2 + ay^2 az^2 + ax^2 az^2
    return ax**2 * ay**2 + ay**2 * az**2 + ax**2 * az**2

def w_cubic_neg():
    # K1c < 0 : same form with minus sign
    return -(ax**2 * ay**2 + ay**2 * az**2 + ax**2 * az**2)

def w_combined(k_ratio, theta_n=np.pi/2.0, phi_n=0.0):
    # cubic K1c > 0 + shape anisotropy
    # shape term: k_ratio * (1 - (alpha . n)^2)
    nx = np.sin(theta_n) * np.cos(phi_n)
    ny = np.sin(theta_n) * np.sin(phi_n)
    nz = np.cos(theta_n)
    an = ax * nx + ay * ny + az * nz
    return w_cubic_pos() + k_ratio * (1.0 - an**2)

def w_field(w_base, h_mag, theta_h=0.0, phi_h=0.0):
    # w_i = w_ef - 2 * h . alpha
    hx = h_mag * np.sin(theta_h) * np.cos(phi_h)
    hy = h_mag * np.sin(theta_h) * np.sin(phi_h)
    hz = h_mag * np.cos(theta_h)
    return w_base - 2.0 * (hx * ax + hy * ay + hz * az)

# ============================================================
# SURFACE PLOT HELPER
# ============================================================

def plot_surface(w, title, shift=None):
    if shift is None:
        shift = -np.min(w) + 0.1
    r = w + shift

    X = r * np.sin(THETA) * np.cos(PHI)
    Y = r * np.sin(THETA) * np.sin(PHI)
    Z = r * np.cos(THETA)

    fig = plt.figure(figsize=(7, 6))
    ax3 = fig.add_subplot(111, projection="3d")
    surf = ax3.plot_surface(
        X, Y, Z,
        facecolors=plt.cm.jet((w - np.min(w)) / (np.max(w) - np.min(w) + 1e-12)),
        rstride=2, cstride=2,
        linewidth=0, antialiased=True
    )
    ax3.set_title(title)
    ax3.set_xlabel("X")
    ax3.set_ylabel("Y")
    ax3.set_zlabel("Z")
    plt.tight_layout()
    plt.show()

# ============================================================
# 1. FOUR BASIC ANISOTROPY TYPES
# ============================================================

plot_surface(w_uniaxial_pos(), "Uniaxial K1 > 0 (easy axis z)")
plot_surface(w_uniaxial_neg(), "Uniaxial K1 < 0 (easy plane xy)")
plot_surface(w_cubic_pos(), "Cubic K1c > 0 (easy axes x,y,z)")
plot_surface(w_cubic_neg(), "Cubic K1c < 0 (easy diagonals)")

# ============================================================
# 2. COMBINED ANISOTROPY: SHAPE AXIS ALONG z
# ============================================================

for k_ratio in [0.1, 0.5, 1.0, 2.0]:
    w = w_combined(k_ratio, theta_n=0.0, phi_n=0.0)
    plot_surface(w, "Combined, shape axis z, Kef/K1c = " + str(k_ratio))

# ============================================================
# 3. COMBINED ANISOTROPY: ARBITRARY SHAPE AXIS
# ============================================================

theta_n = np.pi / 4.0
phi_n = np.pi / 4.0

for k_ratio in [0.1, 0.5, 1.0, 2.0]:
    w = w_combined(k_ratio, theta_n=theta_n, phi_n=phi_n)
    plot_surface(w, "Combined, n=(pi/4,pi/4), Kef/K1c = " + str(k_ratio))

# ============================================================
# 4. EXTERNAL FIELD: UNIAXIAL K1 > 0
#    field perpendicular to easy axis
# ============================================================

theta_h = np.pi / 2.0
phi_h = 0.0

for h_mag in [0.0, 0.3, 0.7, 4.0]:
    w = w_field(w_uniaxial_pos(), h_mag, theta_h, phi_h)
    plot_surface(w, "Uniaxial K1>0, field perpendicular, h = " + str(h_mag))

# ============================================================
# 5. EXTERNAL FIELD: CUBIC AND OMBINED
# ============================================================

for h_mag in [0.0, 0.3, 0.7, 4.0]:
    w = w_field(w_cubic_pos(), h_mag, theta_h, phi_h)
    plot_surface(w, "Cubic K1c>0, h = " + str(h_mag))

for h_mag in [0.0, 0.3, 0.7, 4.0]:
    w = w_field(w_cubic_neg(), h_mag, theta_h, phi_h)
    plot_surface(w, "Cubic K1c<0, h = " + str(h_mag))

for h_mag in [0.0, 0.3, 0.7, 4.0]:
    w = w_field(w_combined(0.5, 0.0, 0.0), h_mag, theta_h, phi_h)
    plot_surface(w, "Combined Kef/K1c=0.5, h = " + str(h_mag))

# ============================================================
# 6. COUNT OF MINIMA VS FIELD
# ============================================================

def count_local_minima(w, tol_rel=1e-3):
    # simple grid-based local minima count
    wmin = np.min(w)
    wmax = np.max(w)
    tol = tol_rel * (wmax - wmin + 1e-12)
    mask = w <= wmin + tol
    return int(np.sum(mask))

h_vals = np.linspace(0.0, 4.0, 41)

counts_uni = []
counts_cub = []

for h_mag in h_vals:
    wu = w_field(w_uniaxial_pos(), h_mag, theta_h, phi_h)
    wc = w_field(w_cubic_pos(), h_mag, theta_h, phi_h)
    counts_uni.append(count_local_minima(wu))
    counts_cub.append(count_local_minima(wc))

plt.figure(figsize=(8, 5))
plt.plot(h_vals, counts_uni, "o-", label="Uniaxial K1>0")
plt.plot(h_vals, counts_cub, "s-", label="Cubic K1c>0")
plt.xlabel("h")
plt.ylabel("Number of minima (grid estimate)")
plt.title("Number of energy minima vs field")
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.show() 