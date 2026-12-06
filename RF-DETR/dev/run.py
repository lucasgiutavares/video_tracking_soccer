"""python dev/run.py [args do foul_events...] — usa o tracking em cache e avalia."""
import pickle, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import foul_events as fe, eval_fouls as ev
tr = pickle.load(open("saida/_tracking_cache.pkl", "rb"))
fe.Tracking = lambda *a, **k: tr
out = Path("saida/_dev/run"); out.mkdir(parents=True, exist_ok=True)
fe.main(["saida/psg_barca_tactical_pt_detections.csv", "--no-audio", "--no-clips", "-o", str(out)] + [a for a in sys.argv[1:] if a != "-q"])
ev.main([str(out / "psg_barca_tactical_pt_fouls.csv"), "original/psg_barca_tactical_fouls.txt", "--kickoff", "3.8",
         "--teams", "A=Barcelona,B=PSG"] + (["--quiet"] if "-q" in sys.argv else []))
