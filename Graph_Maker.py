import numpy as np
import matplotlib.pyplot as plt
from scipy.special import erfi

# OU parameters
alpha = 1.0
theta = 0.0
eta = 0.5

# Trading thresholds
a = -0.4
m = 0.4

# Simulation settings
dt = 0.001
rng = np.random.default_rng(42)
max_steps = 1000000

# Exact discretization of the OU process
phi = np.exp(-alpha * dt)
sigma_dt = eta * np.sqrt(
    (1 - np.exp(-2 * alpha * dt)) / (2 * alpha)
)

# Start at the entry threshold
X = [a]
exit_idx = None
next_entry_idx = None

# Simulate one complete trading cycle
for i in range(1, max_steps + 1):

    x_new = (
        theta
        + phi * (X[-1] - theta)
        + sigma_dt * rng.normal()
    )

    X.append(x_new)

    # First passage from a to m
    if exit_idx is None and x_new >= m:
        exit_idx = i

    # First passage from m back to a
    elif exit_idx is not None and x_new <= a:
        next_entry_idx = i
        break

if next_entry_idx is None:
    raise RuntimeError("Trading cycle not completed.")

X = np.array(X)
t = np.arange(len(X)) * dt

# Holding time and waiting time
tau1 = exit_idx * dt
tau2 = (next_entry_idx - exit_idx) * dt
T = tau1 + tau2

# Theoretical expected cycle length
ET = (np.pi / alpha) * (
    erfi((m - theta) * np.sqrt(alpha) / eta)
    - erfi((a - theta) * np.sqrt(alpha) / eta)
)

# Plot
fig, ax = plt.subplots(figsize=(11, 5))

ax.plot(t, X, color="steelblue", linewidth=1.2,
        label=r"OU process $X_t$")

# Entry, exit, and long-run mean
ax.axhline(a, color="firebrick", linestyle="--",
           label=r"Entry level $a$")

ax.axhline(m, color="seagreen", linestyle="--",
           label=r"Exit level $m$")

ax.axhline(theta, color="gray", linestyle=":",
           label=r"Long-run mean $\theta$")

# Holding and waiting periods
ax.axvspan(0, tau1, color="steelblue", alpha=0.10)
ax.axvspan(tau1, T, color="orange", alpha=0.10)

# Vertical lines
ax.axvline(tau1, color="gray", linestyle=":")
ax.axvline(T, color="gray", linestyle=":")

# Entry and exit points
ax.scatter(
    [0, tau1, T],
    [X[0], X[exit_idx], X[next_entry_idx]],
    color=["firebrick", "seagreen", "firebrick"],
    s=60, zorder=5
)

# Period labels
ax.text(
    tau1 / 2, 0.95,
    r"Holding time $\tau_1$",
    transform=ax.get_xaxis_transform(),
    ha="center", va="top"
)

ax.text(
    tau1 + tau2 / 2, 0.95,
    r"Waiting time $\tau_2$",
    transform=ax.get_xaxis_transform(),
    ha="center", va="top"
)

ax.set_xlabel("Time")
ax.set_ylabel(r"Spread $X_t$")

ax.set_title(
    r"One Complete Trading Cycle: $T=\tau_1+\tau_2$"
)

ax.legend(loc="lower center", ncol=2)
ax.grid(alpha=0.2)

plt.tight_layout()
plt.savefig("trading_cycle.pdf", bbox_inches="tight")
plt.show()

# Numerical results
print(f"Holding time: {tau1:.4f}")
print(f"Waiting time: {tau2:.4f}")
print(f"Realized cycle length: {T:.4f}")
print(f"Expected cycle length: {ET:.4f}")