import pickle, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import foul_events as fe
tr = pickle.load(open("saida/_tracking_cache.pkl", "rb"))
print("ball seen", np.isfinite(tr.ball[:,0]).mean())
for i in range(0, 300, 10):
    q = tr.at(i); pt = tr.p_team[q]; px = tr.p_xy[q][:,0]
    print(round(tr.time(i),1), tr.ball[i].round(1), (pt=="A").sum(), (pt=="B").sum(),
          round((px[pt=="A"]<52.5).mean(),2) if (pt=="A").any() else None, round((px[pt=="B"]<52.5).mean(),2) if (pt=="B").any() else None)
stops = fe.find_stops(tr, 1.5, 1.5)
for s in stops: s.restart = fe.find_restart(tr, s)
for s in stops:
    r = s.restart
    print(f"{tr.time(s.i0):7.1f} {(s.i1-s.i0)/10:5.1f} pos={s.pos.round(1)} seen={s.seen:.2f} sp={s.speed:.2f} {r.kind:15s} team={r.team} kick={r.kicker} opp={r.opp_dist:.1f}")
