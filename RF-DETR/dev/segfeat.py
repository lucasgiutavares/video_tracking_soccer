import pickle, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
import foul_events as fe
from eval_fouls import load_truth
tr = pickle.load(open("saida/_tracking_cache.pkl", "rb"))
K0, HZ = 3.8, 10
gt = load_truth(Path("original/psg_barca_tactical_fouls.txt"))
def smooth(x, k):
    ok = np.isfinite(x)
    num = np.convolve(np.where(ok, x, 0), np.ones(k), "same"); den = np.convolve(ok.astype(float), np.ones(k), "same")
    return np.where(den >= k * 0.4, num / np.maximum(den, 1), np.nan)
s = smooth(tr.mean_speed, 15)
THR, DMIN, GAP = 1.6, 3.0, 4.0
low = s < THR
segs = []; i = 0
while i < tr.n:
    if not low[i]: i += 1; continue
    j = last = i
    while j + 1 < tr.n and (low[j+1] or not np.isfinite(s[j+1]) or j + 1 - last <= GAP*HZ):
        j += 1
        if low[j]: last = j
        if not np.isfinite(s[j]) and j - last > 100: break
    if (last - i) / HZ >= DMIN: segs.append((i, last))
    i = last + 1
stops = fe.find_stops(tr, 1.5, 1.0)
for st in stops: st.restart = fe.find_restart(tr, st)
rows = []
for i, j in segs:
    t0, t1 = tr.time(i), tr.time(j)
    ss = [st for st in stops if t0 - 4 <= tr.time(st.i0) <= t1 + 1]
    best = max(ss, key=lambda st: (st.restart.kicker >= 0, st.i1 - st.i0), default=None)
    longest = max([(st.i1 - st.i0) / HZ for st in ss], default=0)
    pre = s[max(0, i-30):i]; post = s[i:i+30]
    decel = (np.nanmax(pre) - np.nanmin(post)) if np.isfinite(pre).any() and np.isfinite(post).any() else np.nan
    c = fe.find_contact(tr, t0 - 6, t0 + 1, None, 2.0, 5.0)
    lab = [g["minuto"] for g in gt if g["minuto"]*60+K0-10 <= t0 <= (g["minuto"]+1)*60+K0+10]
    rows.append(dict(t0=round(t0,1), dur=round(t1-t0,1), gt=lab[0] if lab else "", mean=round(np.nanmean(s[i:j+1]),2),
        decel=round(decel,2), nstop=len(ss), longest=longest,
        kind=best.restart.kind if best else "", kick=best.restart.kicker >= 0 if best else False,
        team=best.restart.team if best else "", opp=round(best.restart.opp_dist,1) if best else np.nan,
        x=round(best.pos[0]) if best else np.nan, y=round(best.pos[1]) if best else np.nan,
        c=round(c.score,2) if c else np.nan, fall=c.fall if c else "",
        out=fe.ball_left_pitch(tr, i) if True else ""))
d = pd.DataFrame(rows); pd.set_option("display.width", 220); pd.set_option("display.max_rows", 500)
print(d.to_string())
d.to_csv("saida/_dev/seg_features.csv", index=False)
