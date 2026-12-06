#!/usr/bin/env python3
"""
Compara o <nome>_fouls.csv do foul_events.py com um gabarito de faltas por minuto de jogo.

Gabarito (texto, uma falta por linha, cabeçalho opcional):

    Minute - Player - Team
    2 - João Cancelo - PSG
    7 - Marc Bernal - Barcelona

O minuto é o do relógio do jogo (12 = de 12:00 a 12:59). A equipe é a que cometeu a falta.
`--kickoff` é o instante do vídeo (s) em que a bola rola no pontapé inicial.

Uma detecção casa com uma falta do gabarito se o instante da falta, no relógio do jogo, cai no
minuto dela com folga de `--tol` s para cada lado; cada falta casa com no máximo uma detecção.

    python eval_fouls.py saida/jogo_fouls.csv original/jogo_fouls.txt --kickoff 3.8 --teams A=Barcelona,B=PSG
"""
from __future__ import annotations

import argparse
import re
import sys
import unicodedata
from pathlib import Path

import pandas as pd


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]", "", s.lower())


def load_truth(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = [p.strip() for p in line.split(" - ")]
        if not parts or not parts[0].isdigit():
            continue                                   # cabeçalho ou linha vazia
        rows.append({"minuto": int(parts[0]), "jogador": parts[1] if len(parts) > 1 else "",
                     "equipe": parts[-1] if len(parts) > 2 else ""})
    return rows


def match(truth: list[dict], det: pd.DataFrame, kickoff: float, tol: float, col: str) -> list[tuple[int, int, float]]:
    """Pares (índice no gabarito, índice na detecção, erro em s), do menor erro para o maior."""
    pairs = []
    for i, g in enumerate(truth):
        lo, hi = g["minuto"] * 60.0, (g["minuto"] + 1) * 60.0
        for j, t in enumerate(det[col].to_numpy(float) - kickoff):
            err = max(lo - t, t - hi, 0.0)
            if err <= tol:
                pairs.append((err, abs(t - (lo + hi) / 2), i, j))
    used_g, used_d, out = set(), set(), []
    for err, _, i, j in sorted(pairs):
        if i not in used_g and j not in used_d:
            used_g.add(i)
            used_d.add(j)
            out.append((i, j, err))
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Avalia o registro de faltas contra um gabarito por minuto.")
    p.add_argument("fouls", type=Path, help="<nome>_fouls.csv")
    p.add_argument("truth", type=Path, help="gabarito: minuto - jogador - equipe")
    p.add_argument("--kickoff", type=float, default=0.0, help="instante (s) do vídeo do pontapé inicial")
    p.add_argument("--tol", type=float, default=10.0, help="folga (s) em volta do minuto")
    p.add_argument("--teams", help="nome de cada equipe do tracking, ex.: A=Barcelona,B=PSG")
    p.add_argument("--status", choices=["todas", "confirmada"], default="todas")
    p.add_argument("--quiet", action="store_true", help="só a linha de resumo")
    a = p.parse_args(argv)

    truth = load_truth(a.truth)
    det = pd.read_csv(a.fouls)
    if a.status == "confirmada" and "status" in det:
        det = det[det.status == "confirmada"]
    det = det.reset_index(drop=True)
    if not truth:
        raise SystemExit(f"{a.truth} não tem faltas.")
    pairs = match(truth, det, a.kickoff, a.tol, "t_falta")
    names = dict(kv.split("=", 1) for kv in a.teams.split(",")) if a.teams else {}

    tp = len(pairs)
    prec = tp / len(det) if len(det) else 0.0
    rec = tp / len(truth)
    f1 = 2 * prec * rec / (prec + rec) if tp else 0.0
    team_ok = team_n = 0
    hit = {i: j for i, j, _ in pairs}
    if not a.quiet:
        print(f"{'min':>4} {'equipe (gabarito)':<20} {'detecção':>10} {'relógio':>8}  equipe detectada")
        for i, g in enumerate(truth):
            if i in hit:
                d = det.iloc[hit[i]]
                t = float(d.t_falta) - a.kickoff
                who = names.get(str(d.get("equipe_cometeu", "")), str(d.get("equipe_cometeu", "")))
                ok = ""
                if names and g["equipe"] and who not in ("", "nan"):
                    team_n += 1
                    team_ok += norm(who) == norm(g["equipe"])
                    ok = " ok" if norm(who) == norm(g["equipe"]) else " X"
                print(f"{g['minuto']:>4} {g['equipe']:<20} {float(d.t_falta):>10.1f} {int(t // 60):>5}:{int(t % 60):02d}  {who}{ok}")
            else:
                print(f"{g['minuto']:>4} {g['equipe']:<20} {'-':>10}")
        extra = sorted(set(range(len(det))) - {j for _, j, _ in pairs})
        if extra:
            print("\nDetecções sem par no gabarito:")
            for j in extra:
                d = det.iloc[j]
                t = float(d.t_falta) - a.kickoff
                print(f"  t={float(d.t_falta):7.1f}  relógio {int(t // 60):>2}:{int(t % 60):02d}  "
                      f"conf={d.get('confianca', '')}  {d.get('status', '')}  {d.get('observacoes', '')}")
    else:
        for i, j, _ in pairs:
            d, g = det.iloc[j], truth[i]
            who = names.get(str(d.get("equipe_cometeu", "")), "")
            if names and g["equipe"] and who:
                team_n += 1
                team_ok += norm(who) == norm(g["equipe"])
    team = f", equipe certa {team_ok}/{team_n}" if team_n else ""
    print(f"\nGabarito {len(truth)}, detectadas {len(det)}, acertos {tp}: "
          f"precisão {prec:.0%}, revocação {rec:.0%}, F1 {f1:.2f}{team}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
