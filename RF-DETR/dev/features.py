import pickle, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
import foul_events as fe
from eval_fouls import load_truth
tr = pickle.load(open("saida/_tracking_cache.pkl", "rb"))
K0 = 3.8
gt = load_truth(Path("original/psg_barca_tactical_fouls.txt"))
stops = fe.find_stops(tr, 1.5, float(sys.argv[1]) if len(sys.argv) > 1 else 1.5)
rows = []
def ms(a, b):
    s = tr.mean_speed[max(0,a):max(0,b)]
    return float(np.nanmean(s)) if np.isfinite(s).any() else np.nan
for s in stops:
    r = fe.find_restart(tr, s)
    t = tr.time(s.i0)
    lab = [g["minuto"] for g in gt if g["minuto"]*60+K0-15 <= t <= (g["minuto"]+1)*60+K0+15]
    c = fe.find_contact(tr, t-6, t+0.5, s.pos, 2.0, 5.0)
    x, y = s.pos
    rows.append(dict(t=round(t,1), gt=lab[0] if lab else "", dur=(s.i1-s.i0)/10, seen=round(s.seen,2),
        sp_pre=round(ms(s.i0-40, s.i0-10),2), sp_in=round(ms(s.i0, s.i1),2), sp_post=round(ms(s.i1+5, s.i1+30),2),
        x=round(x,1), y=round(y,1), kind=r.kind, team=r.team, kick=r.kicker, opp=round(r.opp_dist,1),
        play=r.play, c=round(c.score,2) if c else np.nan, fall=c.fall if c else "", nobs=len(r.notes)))
d = pd.DataFrame(rows)
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
d.to_csv("saida/_dev/stop_features.csv", index=False)
print(d.groupby(d["gt"] != "")[["dur","sp_pre","sp_in","sp_post","opp","c"]].median())
print(d[d["gt"] != ""].to_string())
