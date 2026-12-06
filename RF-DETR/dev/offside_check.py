import pickle, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd, foul_events as fe
tr = pickle.load(open("saida/_tracking_cache.pkl", "rb"))
d = pd.read_csv("saida/_dev/run/psg_barca_tactical_pt_fouls.csv")
for _, f in d.iterrows():
    v = f.equipe_sofreu; ref = f.t_apito if np.isfinite(f.t_apito) else f.t_parada
    ar = tr.attacks_right(v)
    own = ar is not None and (f.x < 52.5) == ar
    i = tr.bin(ref)
    b = tr.ball[max(0, i - 40):i + 1, 0]; b = b[np.isfinite(b)]
    step = np.diff(b if not ar else -b)  # avanço do adversário (ataca no sentido oposto à vítima)
    adv = float(step[np.abs(step) < 4].sum()) if len(b) > 5 else np.nan
    print(f"{f.t_falta:7.1f} {int((f.t_falta-3.8)//60):2d}' vit={v} x={f.x:5.1f} own={own} deep={fe.deep_pass(tr, i, fe.other(v))} adv={adv:5.1f} c={f.contato_score} queda={f.queda}")
