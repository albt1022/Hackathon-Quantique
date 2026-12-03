"""Figure: oracle calls and list size, 2-sieve vs 3-tuple sieve (from results/tuple3_vs_pair_runs.csv)."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
df = pd.read_csv(os.path.join(HERE, "results", "tuple3_vs_pair_runs.csv"))
g = df.groupby(["k", "d"]).median(numeric_only=True).reset_index()
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
for k, c in ((2, "#257de0"), (3, "#d9600a")):
    s = g[g.k == k]
    ax[0].semilogy(s.d, s.classical_calls, "-o", color=c, label=f"{k}-sieve, classical")
    ax[0].semilogy(s.d, s.quantum_calls, "--s", color=c, label=f"{k}-sieve, Grover")
    if k == 3:
        ax[0].semilogy(s.d, s.quantum_nested_calls, ":^", color=c, label="3-sieve, nested AA")
    ax[1].semilogy(s.d, s.N, "-o", color=c, label=f"{k}-sieve list size")
ax[0].set(xlabel="dimension d", ylabel="oracle calls per SVP solve (median of 3)", title="Calls: 2-sieve vs 3-tuple sieve")
ax[1].set(xlabel="dimension d", ylabel="vectors stored", title="Memory: list size")
for a in ax:
    a.grid(alpha=.3); a.legend(fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(HERE, "results", "tuple3_vs_pair.png"), dpi=130)
print("saved results/tuple3_vs_pair.png")
