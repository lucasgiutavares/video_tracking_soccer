import pickle, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
tr = pickle.load(open("saida/_tracking_cache.pkl", "rb"))
GT = [2,7,8,14,16,20,22,29,31,34,39,42]; K0 = 3.8
sp = tr.mean_speed.copy()
k = 30; s = np.convolve(np.nan_to_num(sp, nan=np.nanmean(sp)), np.ones(k)/k, mode="same")
t = tr.time(np.arange(tr.n))
fig, axes = plt.subplots(6, 1, figsize=(22, 20))
for ax, a in zip(axes, range(0, 2900, 490)):
    m = (t >= a) & (t < a + 490)
    ax.plot(t[m], s[m], lw=1)
    ax.plot(t[m], np.isfinite(tr.ball[m,0]) * 0.3, lw=0.5, color="gray")
    for g in GT:
        ax.axvspan(g*60+K0, (g+1)*60+K0, color="red", alpha=0.12)
    ax.set_xlim(a, a+490); ax.set_ylim(0, 4.5); ax.grid(alpha=.3)
    ax.set_xticks(np.arange(a, a+491, 10), minor=True); ax.grid(which="minor", alpha=.1)
plt.tight_layout(); plt.savefig("saida/_dev/speed.png", dpi=55)
