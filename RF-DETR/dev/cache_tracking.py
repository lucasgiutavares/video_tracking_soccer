import pickle, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from foul_events import Tracking
t = time.time()
tr = Tracking(Path("saida/psg_barca_tactical_pt_detections.csv"))
print("load", time.time() - t, "n", tr.n, "left", tr.left)
pickle.dump(tr, open("saida/_tracking_cache.pkl", "wb"))
