#!/usr/bin/env python3
"""
Métricas de qualidade da homografia do campo, a partir das saídas do detect_soccer.py --pitch.

  * cobertura: % de quadros analisados com homografia
  * origem da homografia por quadro e motivos de rejeição da observação
  * instabilidade: quanto o ponto do campo sob um pixel "anda" entre quadros seguidos,
    já descontado o movimento real da câmera (fluxo óptico) — em uma homografia
    perfeita seria ~0 m. Sai separada pela origem da homografia do quadro: quadros
    "flow" são a homografia anterior propagada pelo próprio fluxo, então dão ~0 por
    construção e ficam fora do total.
  * posições de atletas removidas / interpoladas pelo filtro de velocidade

Exemplo:
  python avaliar_homografia.py ~/cbf/teste_corte23.mp4 saida/teste_corte23_pitch.csv \
      --detections saida/teste_corte23_detections.csv
"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter, defaultdict

import cv2
import numpy as np

from detect_soccer import PITCH_LENGTH, PITCH_WIDTH, CameraMotion, project_h

H_KEYS = [f"h{r}{c}" for r in (1, 2, 3) for c in (1, 2, 3)]
# origens cuja instabilidade é ~0 por construção (não entram no total)
TRIVIAL_SOURCES = {"flow"}
PROBE_MARGIN = 10.0  # m fora das linhas em que um ponto de prova ainda vale


def load_pitch(path: str) -> list[dict]:
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        r["frame"] = int(r["frame"])
        r["H"] = np.array([float(r[k]) for k in H_KEYS]).reshape(3, 3) if r["homography"] == "1" else None
    return rows


def probe_points(W: int, H: int) -> np.ndarray:
    """Grade de pixels de prova na metade de baixo da imagem (onde costuma estar o gramado)."""
    gx, gy = np.meshgrid(np.linspace(0.05, 0.95, 6) * W, np.linspace(0.5, 0.95, 4) * H)
    return np.stack([gx.ravel(), gy.ravel()], 1)


def on_pitch(p: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Pontos à frente da câmera (w > 0), finitos e dentro do campo com margem."""
    m = PROBE_MARGIN
    with np.errstate(invalid="ignore"):
        return (w > 0) & np.isfinite(p).all(1) & (p[:, 0] > -m) & (p[:, 0] < PITCH_LENGTH + m) \
            & (p[:, 1] > -m) & (p[:, 1] < PITCH_WIDTH + m)


def instability(video: str, rows: list[dict], boxes: dict[int, np.ndarray]) -> list[tuple[str, float]]:
    """(origem, distância média em m) por par de quadros analisados seguidos, compensando a câmera."""
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        sys.exit(f"Não consegui abrir o vídeo: {video}")
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    probes = probe_points(W, H)
    motion = CameraMotion()
    by_frame = {r["frame"]: r for r in rows}
    first, last = rows[0]["frame"], rows[-1]["frame"]
    # cap.set(CAP_PROP_POS_FRAMES) pode parar alguns quadros fora em H.264, o que desalinharia
    # o fluxo e as homografias; avança quadro a quadro até o primeiro analisado
    for _ in range(first):
        if not cap.grab():
            break
    out: list[tuple[str, float]] = []
    prev_H = None
    for idx in range(first, last + 1):
        ok, frame = cap.read()
        if not ok:
            break
        if idx not in by_frame:
            continue
        M = motion(frame, boxes.get(idx, np.zeros((0, 4))))
        cur = by_frame[idx]["H"]
        if cur is not None and prev_H is not None and M is not None:
            moved, wm = project_h(M, probes)
            a, wa = project_h(prev_H, probes)
            b, wb = project_h(cur, moved)
            # o pixel de prova precisa continuar no quadro e cair no gramado nas duas homografias
            ok_px = (wm > 0) & np.isfinite(moved).all(1) & (moved[:, 0] >= 0) & (moved[:, 0] < W) \
                & (moved[:, 1] >= 0) & (moved[:, 1] < H)
            ok = ok_px & on_pitch(a, wa) & on_pitch(b, wb)
            if ok.sum() >= 2:
                out.append((by_frame[idx].get("source") or "?",
                            float(np.linalg.norm(a[ok] - b[ok], axis=1).mean())))
        prev_H = cur
    cap.release()
    return out


def describe(v: np.ndarray) -> str:
    return (f"p50 {np.median(v):.2f}  p95 {np.percentile(v, 95):.2f}  máx {v.max():.2f}  "
            f"(> 2 m em {np.mean(v > 2):.1%} dos pares, n={len(v)})")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    p.add_argument("video", help="vídeo original analisado")
    p.add_argument("pitch_csv", help="CSV *_pitch.csv")
    p.add_argument("--detections", help="CSV *_detections.csv (filtro de velocidade e máscara dos atletas)")
    a = p.parse_args()

    rows = load_pitch(a.pitch_csv)
    n = len(rows)
    if n == 0:
        sys.exit(f"{a.pitch_csv} não tem quadros analisados")
    print(f"Quadros analisados: {n}")
    print(f"Com homografia:     {sum(r['H'] is not None for r in rows) / n:6.1%}")
    if "source" in rows[0]:
        print("Origem:             " + ", ".join(f"{k}={v}" for k, v in Counter(r["source"] for r in rows).most_common()))
        rej = Counter(r["rejected"] for r in rows if r["rejected"])
        print("Rejeições:          " + (", ".join(f"{k}={v}" for k, v in rej.most_common()) or "nenhuma"))

    boxes: dict[int, list] = {}
    flags = Counter()
    if a.detections:
        with open(a.detections, newline="") as fh:
            for r in csv.DictReader(fh):
                if r["class_name"] != "ball":
                    boxes.setdefault(int(r["frame"]), []).append([float(r[k]) for k in ("x1", "y1", "x2", "y2")])
                    if r.get("pitch_x") or r.get("pitch_flag"):
                        flags[r.get("pitch_flag") or "ok"] += 1
    inst = instability(a.video, rows, {k: np.array(v) for k, v in boxes.items()})
    if inst:
        by_src: dict[str, list[float]] = defaultdict(list)
        for src, v in inst:
            by_src[src].append(v)
        real = np.array([v for src, v in inst if src not in TRIVIAL_SOURCES])
        if len(real):
            print(f"Instabilidade (m):  {describe(real)}")
            print(f"  (sem os quadros {', '.join(sorted(TRIVIAL_SOURCES))}, que dão ~0 por construção)")
        else:
            print("Instabilidade (m):  só há quadros propagados pelo fluxo; nada a medir")
        for src, vals in sorted(by_src.items(), key=lambda kv: -len(kv[1])):
            print(f"  {src:8s} {describe(np.array(vals))}")
    else:
        print("Instabilidade (m):  nenhum par de quadros com homografia, fluxo e pontos de prova no gramado")
    if flags:
        tot = sum(flags.values())
        print("Posições de atletas: " + ", ".join(f"{k} {v} ({v / tot:.0%})" for k, v in flags.most_common()))


if __name__ == "__main__":
    main()
