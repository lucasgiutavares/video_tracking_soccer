import pickle, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from eval_fouls import load_truth
tr = pickle.load(open("saida/_tracking_cache.pkl", "rb"))
K0 = 3.8
gt = load_truth(Path("original/psg_barca_tactical_fouls.txt"))
HZ = 10
sp = tr.mean_speed
cnt = np.diff(tr.start)
def smooth(x, k):
    ok = np.isfinite(x)
    num = np.convolve(np.where(ok, x, 0), np.ones(k), "same"); den = np.convolve(ok.astype(float), np.ones(k), "same")
    return np.where(den >= k * 0.4, num / np.maximum(den, 1), np.nan)
s = smooth(sp, 15)
THR, DMIN = float(sys.argv[1]), float(sys.argv[2])
low = s < THR
# segmentos: baixo, tolerando lacunas (nan) e picos de até 1 s
segs = []; i = 0; n = tr.n
while i < n:
    if not low[i]: i += 1; continue
    j = i; last = i
    while j + 1 < n and (low[j+1] or not np.isfinite(s[j+1]) or (j + 1 - last) <= 10):
        j += 1
        if low[j]: last = j
        if not np.isfinite(s[j]) and j - last > 100: break
    j = last
    if (j - i) / HZ >= DMIN: segs.append((i, j))
    i = j + 1
rows = []
for i, j in segs:
    t0, t1 = tr.time(i), tr.time(j)
    pre = np.nanmean(s[max(0, i-50):i-5]) if np.isfinite(s[max(0,i-50):i-5]).any() else np.nan
    lab = [g["minuto"] for g in gt if g["minuto"]*60+K0-10 <= t0 <= (g["minuto"]+1)*60+K0+10]
    rows.append(dict(t0=round(t0,1), t1=round(t1,1), dur=round(t1-t0,1), depth=round(np.nanmin(s[i:j+1]),2),
                     mean=round(np.nanmean(s[i:j+1]),2), pre=round(pre,2), gt=lab[0] if lab else ""))
d = pd.DataFrame(rows); pd.set_option("display.width", 200); pd.set_option("display.max_rows", 500)
print(d.to_string())
hit = sorted(set(d["gt"]) - {""}); print("GT cobertos:", hit, len(hit), "segmentos", len(d))
import foul_events as fe
stops = fe.find_stops(tr, 1.5, 1.0)
for st in stops: st.restart = fe.find_restart(tr, st)
print()
for _, r in d.iterrows():
    ss = [st for st in stops if r.t0 - 4 <= tr.time(st.i0) <= r.t1 + 2]
    # bola: mediana nos últimos 3 s do segmento
    i1 = tr.bin(r.t1); b = tr.ball[i1-30:i1+5]; b = b[np.isfinite(b[:,0])]
    bm = np.median(b, 0).round(1) if len(b) else None
    desc = "; ".join(f"{tr.time(st.i0):.0f}:{st.restart.kind[:6]}({st.pos[0]:.0f},{st.pos[1]:.0f}){st.restart.team}{'k' if st.restart.kicker>=0 else ''}" for st in ss)
    print(f"{r.t0:7.1f}-{r.t1:7.1f} gt={r['gt']!s:3} ballend={bm}  {desc}")
