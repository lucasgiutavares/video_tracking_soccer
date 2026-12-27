#!/usr/bin/env python3
"""
Relatório de desempenho físico do árbitro a partir do vídeo.

    python referee_report.py jogo.mp4 --pitch-weights best.pt \
        --half 0-2880 --half 3780-6720 --clock-start 21:30:00 \
        --referee "Wilton Sampaio" --match "Corinthians x Botafogo" --date 14/11/2026

Etapas:
  1. Detecções com posição no campo: reaproveita `<saida>/<nome>_detections.csv` se já existir
     (gerado com --pitch); senão roda o detect_soccer.py com --pitch --no-video.
  2. Quem é o árbitro: o rótulo `referee` do modelo é pouco confiável (o árbitro aparece como
     jogador e jogadores aparecem como árbitro), então cada track recebe a cor mediana do tronco
     (a mesma `jersey_feature` da separação de equipes). O árbitro é o track com a cor do
     uniforme da arbitragem (`--referee-color`, ou o uniforme fora das cores das duas equipes),
     dentro do campo (assistentes ficam na linha lateral). Entre candidatos no mesmo quadro,
     vence a continuidade com a posição anterior.
  3. Trajetória em grade de 10 Hz, lacunas curtas interpoladas, posição suavizada; velocidade,
     faixas, corridas, sprints, acelerações, mapa de calor, minuto a minuto e pior janela.
  4. Grava `<nome>_referee.json`, `<nome>_referee_track.csv` e `<nome>_referee_report.html`
     (modelo `referee_report_template.html` com os dados embutidos).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import shlex
import subprocess
import sys
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from detect_soccer import LAB_WEIGHTS, PITCH_LENGTH, PITCH_WIDTH, grass_hue_range, jersey_feature  # noqa: E402

TEMPLATE = HERE / "referee_report_template.html"
DATA_MARK = "/*__REPORT_DATA__*/null"
BANDS = [(0, 7), (7, 15), (15, 20), (20, 25), (25, 40)]  # km/h
HALF_NAMES = ["1º tempo", "2º tempo"]


# ----------------------------------------------------------------------------- entrada

def parse_time(s: str) -> float:
    """'95.5', '1:35' ou '1:01:35' → segundos."""
    parts = [float(p) for p in s.strip().split(":")]
    v = 0.0
    for p in parts:
        v = v * 60 + p
    return v


def parse_half(s: str) -> tuple[float, float]:
    m = re.fullmatch(r"\s*([\d:.]+)\s*-\s*([\d:.]+)\s*", s)
    if not m:
        raise argparse.ArgumentTypeError(f"tempo inválido: {s!r} (use INÍCIO-FIM, ex.: 0-47:30)")
    a, b = parse_time(m.group(1)), parse_time(m.group(2))
    if b <= a:
        raise argparse.ArgumentTypeError(f"tempo inválido: {s!r} (fim antes do início)")
    return a, b


def parse_color(s: str) -> np.ndarray:
    """'#1a1a1a' (ou nome simples) → Lab do OpenCV (0–255)."""
    names = {"black": "#202020", "preto": "#202020", "yellow": "#e8d000", "amarelo": "#e8d000",
             "red": "#c01818", "vermelho": "#c01818", "blue": "#1840c0", "azul": "#1840c0",
             "green": "#18a040", "verde": "#18a040", "pink": "#e0509a", "rosa": "#e0509a",
             "orange": "#f07818", "laranja": "#f07818", "gray": "#808080", "cinza": "#808080"}
    h = names.get(s.lower(), s).lstrip("#")
    if not re.fullmatch(r"[0-9a-fA-F]{6}", h):
        raise argparse.ArgumentTypeError(f"cor inválida: {s!r} (use #rrggbb ou um nome)")
    rgb = np.array([[[int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16)]]], np.uint8)  # BGR
    return cv2.cvtColor(rgb, cv2.COLOR_BGR2LAB)[0, 0].astype(np.float32)


def ensure_detections(args) -> Path:
    if args.detections:
        return Path(args.detections)
    out = Path(args.output_dir)
    path = out / f"{Path(args.video).stem}_detections.csv"
    if path.exists() and not args.redetect:
        cols = pd.read_csv(path, nrows=0).columns
        if {"pitch_x", "pitch_y", "track_id"} <= set(cols):
            print(f"[1/3] detecção: reaproveitando {path} (--redetect para refazer)")
            return path
        print(f"[i] {path.name} não tem posição no campo: rodando a detecção de novo")
    cmd = [sys.executable, "-u", str(HERE / "detect_soccer.py"), args.video, "--pitch", "--no-video",
           "--no-team-metrics", "--frame-skip", str(args.frame_skip), "-o", str(out)]
    if args.pitch_weights:
        cmd += ["--pitch-weights", args.pitch_weights]
    if args.device:
        cmd += ["--device", args.device]
    cmd += args.detect_args or []
    run_detector(cmd, args.verbose)
    return path


def hms(sec: float) -> str:
    sec = max(0, int(round(sec)))
    return f"{sec // 3600}h{sec % 3600 // 60:02d}" if sec >= 3600 else f"{sec // 60}min{sec % 60:02d}s"


def video_info(video: str) -> dict:
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise SystemExit(f"não consegui abrir o vídeo {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    info = {"fps": fps, "frames": n, "duration": n / fps if fps else 0,
            "w": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), "h": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}
    cap.release()
    return info


PROGRESS = re.compile(r"quadro (\d+)/(\d+) \| ([\d.]+) q/s \| restam ~(\d+)s")


def run_detector(cmd: list[str], verbose: bool) -> None:
    """Roda o detect_soccer.py resumindo o progresso numa linha (tempo restante incluso)."""
    print("[1/3] detecção (RF-DETR + campo) — a etapa demorada; o tempo restante aparece "
          "depois dos primeiros quadros")
    print("      " + " ".join(cmd))
    tail: deque[str] = deque(maxlen=40)
    t0 = time.time()
    first = last_draw = 0.0
    tty = sys.stdout.isatty()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    assert proc.stdout is not None
    for line in proc.stdout:
        line = line.rstrip()
        m = PROGRESS.search(line)
        if not m:
            tail.append(line)
            if verbose or line.startswith(("[video]", "[ok]", "[erro]", "Traceback")):
                print(("\n" if first and tty else "") + "      " + line, flush=True)
            continue
        idx, end, qps, left = int(m[1]), int(m[2]), float(m[3]), int(m[4])
        now = time.time()
        first = first or now
        if verbose:
            print("      " + line)
            continue
        # no terminal: uma linha que se atualiza; em log: uma linha por minuto
        if tty or now - last_draw >= 60:
            last_draw = now
            msg = (f"      detecção {100 * (idx + 1) / max(end + 1, 1):5.1f}% · quadro {idx}/{end} · "
                   f"{qps:.1f} q/s · decorrido {hms(now - t0)} · restam ~{hms(left)}")
            print(("\r" + msg + " " * 4) if tty else msg, end="" if tty else "\n", flush=True)
    code = proc.wait()
    if tty and first:
        print()
    if code:
        print("\n".join("      " + t for t in tail))
        raise SystemExit(f"detect_soccer.py terminou com erro ({code}); últimas linhas acima.")
    print(f"      detecção concluída em {hms(time.time() - t0)}")


def load_detections(path: Path) -> pd.DataFrame:
    cols = ["frame", "timestamp", "class_name", "confidence", "x1", "y1", "x2", "y2", "team",
            "pitch_x", "pitch_y", "track_id", "jersey_L", "jersey_a", "jersey_b"]
    head = list(pd.read_csv(path, nrows=0).columns)
    miss = {"pitch_x", "pitch_y", "track_id"} - set(head)
    if miss:
        raise SystemExit(f"{path.name} não tem {', '.join(sorted(miss))}: gere as detecções com --pitch.")
    d = pd.read_csv(path, usecols=[c for c in cols if c in head], low_memory=False)
    d = d[(d.class_name != "ball") & d.track_id.notna()].copy()
    d["track_id"] = d.track_id.astype(int)
    return d


# ----------------------------------------------------------------------------- cores por track

def track_colors(video: str, d: pd.DataFrame, every: float, cache: Path, det_path: Path) -> pd.DataFrame:
    """Cor mediana (Lab) do tronco de cada track.

    Vem das colunas jersey_L/a/b do CSV (gravadas pelo detect_soccer.py durante a detecção); em CSVs
    antigos, sem elas, o vídeo é lido de novo, um quadro a cada `every` s (resultado em cache).
    """
    if {"jersey_L", "jersey_a", "jersey_b"} <= set(d.columns) and d.jersey_L.notna().any():
        F = d[d.jersey_L.notna()].rename(columns={"track_id": "tid", "jersey_L": "L",
                                                  "jersey_a": "a", "jersey_b": "b"})
        c = F.groupby("tid")[["L", "a", "b"]].median()
        c["n"] = F.groupby("tid").size()
        print("[2/3] cores dos uniformes: do CSV de detecções")
        return c
    if cache.exists() and cache.stat().st_mtime >= det_path.stat().st_mtime:
        c = pd.read_csv(cache)
        if {"tid", "L", "a", "b", "n"} <= set(c.columns):
            print(f"[2/3] cores dos uniformes: {cache}")
            return c.set_index("tid")
    print("[2/3] cores dos uniformes: o CSV não as tem (detecção antiga), lendo o vídeo de novo")
    t0 = time.time()
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise SystemExit(f"não consegui abrir o vídeo {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, int(round(fps * every)))
    by = {f: g for f, g in d.groupby("frame") if f % step == 0}
    last = max(by) if by else -1
    rows, f = [], 0
    while f <= last:
        if not cap.grab():
            break
        if f in by:
            ok, img = cap.retrieve()
            if ok:
                g = by[f]
                gr = grass_hue_range(img)
                for tid, box in zip(g.track_id.to_numpy(), g[["x1", "y1", "x2", "y2"]].to_numpy()):
                    v = jersey_feature(img, box, gr)
                    if v is not None:
                        rows.append((int(tid), *map(float, v)))
            if f and f % (step * 120) == 0:
                el = time.time() - t0
                print(f"\r      cores {100 * f / max(last, 1):5.1f}% · decorrido {hms(el)} · "
                      f"restam ~{hms(el * (last - f) / f)}    ", end="", flush=True)
        f += 1
    cap.release()
    print()
    F = pd.DataFrame(rows, columns=["tid", "L", "a", "b"])
    c = F.groupby("tid")[["L", "a", "b"]].median()
    c["n"] = F.groupby("tid").size()
    c.reset_index().to_csv(cache, index=False)
    return c


def identify_referee(d: pd.DataFrame, col: pd.DataFrame, ref_color: np.ndarray | None,
                     margin: float, label_ratio: float, label_min: int,
                     min_team_sep: float) -> tuple[set[int], dict]:
    """Tracks do árbitro e informações para o relatório.

    Dois sinais, unidos:
      * cor do uniforme: só quando as duas equipes se separam pela cor (`min_team_sep`), porque em
        imagens com atletas pequenos o recorte do tronco é quase só grama;
      * rótulo do modelo: tracks com `referee` em ≥ `label_ratio` de ≥ `label_min` detecções.
    Assistentes (mesma cor e mesmo rótulo) saem depois, pela linha lateral.
    """
    size = d.groupby("track_id").size()
    nref = d.assign(r=d.class_name.eq("referee")).groupby("track_id").r.mean()
    by_label = set(nref.index[(nref >= label_ratio) & (size >= label_min)].tolist())
    # goleiro com uniforme da mesma cor do árbitro (comum): o modelo o reconhece como goleiro
    ngk = d.assign(g=d.class_name.eq("goalkeeper")).groupby("track_id").g.mean()
    goalkeepers = set(ngk.index[ngk >= 0.3].tolist())

    team = d.groupby("track_id").team.agg(lambda s: s.mode().iat[0] if s.notna().any() else None)
    pos = d.groupby("track_id")[["pitch_x", "pitch_y"]].median()
    t = col.join(team.rename("team")).join(pos)
    t = t[t.n >= 2]
    feat = t[["L", "a", "b"]].to_numpy(np.float32) * LAB_WEIGHTS
    w = t.n.to_numpy(float)
    centers = []
    for k in ("A", "B"):
        m = (t.team == k).to_numpy()
        if m.sum() == 0:
            centers = []
            break
        # média dos tracks mais típicos da equipe (robusta a goleiros/árbitro mal classificados)
        f, ww = feat[m], w[m]
        dist = np.linalg.norm(f - np.median(f, axis=0), axis=1)
        keep = dist <= np.percentile(dist, 70)
        centers.append(np.average(f[keep], axis=0, weights=ww[keep]))
    team_sep = float(np.linalg.norm(centers[0] - centers[1])) if centers else 0.0
    by_color: set[int] = set()
    kit = None
    source = "—"
    if centers and (team_sep >= min_team_sep or ref_color is not None):
        centers = np.stack(centers)
        d_team = np.linalg.norm(feat[:, None] - centers[None], axis=2).min(1)
        spread = np.median(d_team[t.team.isin(["A", "B"]).to_numpy()])
        goal_zone = ((t.pitch_x < 16.5) | (t.pitch_x > PITCH_LENGTH - 16.5)).to_numpy()
        if ref_color is not None:
            kit, source = ref_color * LAB_WEIGHTS, "informada"
        else:
            # uniforme da arbitragem = grupo de cores longe das duas equipes, fora das áreas (goleiros)
            out = (d_team > max(3 * spread, 25)) & ~goal_zone
            if not out.any():
                out = d_team > max(3 * spread, 25)
            if out.any():
                fo, wo = feat[out], w[out]
                best = -1.0
                for i in range(len(fo)):
                    near = np.linalg.norm(fo - fo[i], axis=1) < 20
                    if wo[near].sum() > best:
                        best, kit = wo[near].sum(), np.average(fo[near], axis=0, weights=wo[near])
                source = "automática"
        if kit is not None:
            d_kit = np.linalg.norm(feat - kit, axis=1)
            is_ref = (d_kit + margin < d_team) & (d_kit < max(3 * spread, 30))
            by_color = set(t.index[is_ref].tolist()) - goalkeepers
    if kit is None:
        # cor só para exibir: a dos tracks achados pelo rótulo
        lab_tracks = t[t.index.isin(by_label)]
        if len(lab_tracks):
            kit = np.average(lab_tracks[["L", "a", "b"]].to_numpy(np.float32), axis=0,
                             weights=lab_tracks.n) * LAB_WEIGHTS
    tids = by_color | by_label
    color = None
    if kit is not None:
        lab = (kit / LAB_WEIGHTS).clip(0, 255).astype(np.uint8).reshape(1, 1, 3)
        bgr = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)[0, 0]
        color = "#%02x%02x%02x" % (bgr[2], bgr[1], bgr[0])
    method = " + ".join(m for m, s_ in (("cor", by_color), ("rótulo do modelo", by_label)) if s_) or "—"
    info = {"kit_color": color, "kit_source": source, "tracks": len(tids), "method": method,
            "tracks_color": len(by_color), "tracks_label": len(by_label),
            "team_separation": round(team_sep, 1)}
    # para o filtro por detecção na trajetória (não vão para o JSON)
    info["_kit"] = kit if len(centers) == 2 and kit is not None else None
    info["_centers"] = np.asarray(centers) if len(centers) == 2 else None
    info["_margin"] = margin
    return tids, info


def color_mismatch(c: pd.DataFrame, kit: np.ndarray | None, centers: np.ndarray | None,
                   margin: float, tol: float = 0.6) -> np.ndarray:
    """Detecções cuja amostra de cor mais próxima do mesmo track (até `tol` s) é a de uma equipe.

    Um track pode começar num jogador e passar para o árbitro quando os dois se cruzam: o track
    entra pelo rótulo ou pela cor, mas o trecho do jogador não é o árbitro.
    """
    bad = np.zeros(len(c), bool)
    if kit is None or centers is None or "jersey_L" not in c:
        return bad
    ts, tid = c.timestamp.to_numpy(float), c.track_id.to_numpy()
    lab = c[["jersey_L", "jersey_a", "jersey_b"]].to_numpy(float)
    has = np.isfinite(lab).all(1)
    f = lab * LAB_WEIGHTS
    d_kit = np.linalg.norm(f - kit, axis=1)
    d_team = np.linalg.norm(f[:, None] - centers[None], axis=2).min(1)
    # a cor de uma amostra sozinha é ruidosa: só conta como "equipe" se o modelo também não a viu
    # como árbitro, e uma detecção rotulada árbitro nunca sai
    is_ref = c.class_name.eq("referee").to_numpy()
    team_like = has & (d_team + margin < d_kit) & ~is_ref
    order = np.lexsort((ts, tid))
    for k in np.unique(tid):
        idx = order[tid[order] == k]
        si = idx[has[idx]]
        if not len(si) or not team_like[si].any():
            continue
        st = ts[si]
        j = np.clip(np.searchsorted(st, ts[idx]), 1, max(1, len(st) - 1)) if len(st) > 1 else np.zeros(len(idx), int)
        if len(st) > 1:
            j = np.where(np.abs(st[j - 1] - ts[idx]) < np.abs(st[j] - ts[idx]), j - 1, j)
        # antes da 1ª amostra e depois da última vale a amostra da ponta (o track começou ou
        # terminou naquele atleta)
        near = (np.abs(st[j] - ts[idx]) <= tol) | (ts[idx] < st[0]) | (ts[idx] > st[-1])
        bad[idx] = near & team_like[si[j]] & ~is_ref[idx]
    return bad


# ----------------------------------------------------------------------------- trajetória

def referee_path(d: pd.DataFrame, tids: set[int], max_speed: float, sideline: float,
                 reacquire: float, frame_h: int = 0, info: dict | None = None) -> pd.DataFrame:
    """Uma posição por quadro: candidato do árbitro mais coerente com a posição anterior."""
    c = d[d.track_id.isin(tids) & d.pitch_x.notna() & d.pitch_y.notna()]
    if info is not None:
        bad = color_mismatch(c, info.get("_kit"), info.get("_centers"), info.get("_margin", 0.0))
        info["dropped_color"] = int(bad.sum())
        c = c[~bad]
    if frame_h:
        # caixa cortada pela borda de baixo: a base não são os pés e a posição no campo sai errada
        c = c[c.y2 < frame_h - 3]
    # goleiro com uniforme parecido: o track inteiro fica dentro da área, junto ao gol
    med = c.groupby("track_id")[["pitch_x", "pitch_y"]].median()
    gk = set(med.index[((med.pitch_x < 11) | (med.pitch_x > PITCH_LENGTH - 11))
                       & ((med.pitch_y - PITCH_WIDTH / 2).abs() < 15)].tolist())
    c = c[~c.track_id.isin(gk)]
    # assistente: o track inteiro fica junto à lateral (a homografia às vezes o põe dentro do campo)
    my = c.groupby("track_id").pitch_y.median()
    ar = set(my.index[(my < 2 * sideline) | (my > PITCH_WIDTH - 2 * sideline)].tolist())
    c = c[~c.track_id.isin(ar)]
    c = c[(c.pitch_y > sideline) & (c.pitch_y < PITCH_WIDTH - sideline)
          & (c.pitch_x > -2) & (c.pitch_x < PITCH_LENGTH + 2)]
    length = c.groupby("track_id").size()
    out, last, last_t, last_tid = [], None, -1e9, None
    for f, g in c.groupby("frame", sort=True):
        tt = float(g.timestamp.iat[0])
        P = g[["pitch_x", "pitch_y"]].to_numpy(float)
        tid = g.track_id.to_numpy()
        if last is not None and tt - last_t <= reacquire:
            same = np.flatnonzero(tid == last_tid)
            dist = np.linalg.norm(P - last, axis=1)
            gate = 1.5 + max_speed * (tt - last_t)
            if len(same) and dist[same[0]] <= gate:
                k = int(same[0])
            else:
                k = int(np.argmin(dist))
                if dist[k] > gate:
                    continue
        else:
            k = int(np.argmax(length.reindex(tid).to_numpy()))  # track mais longo
        last, last_t, last_tid = P[k], tt, tid[k]
        out.append((int(f), tt, P[k, 0], P[k, 1], int(tid[k])))
    return pd.DataFrame(out, columns=["frame", "t", "x", "y", "track_id"])


def segments(valid: np.ndarray) -> list[tuple[int, int]]:
    """Trechos contínuos [i0, i1) de True."""
    v = np.concatenate([[False], valid, [False]]).astype(int)
    e = np.flatnonzero(np.diff(v))
    return list(zip(e[::2], e[1::2]))


def smooth(x: np.ndarray, valid: np.ndarray, win: int) -> np.ndarray:
    """Média móvel centrada dentro de cada trecho válido (janela encolhe nas bordas)."""
    y = np.full_like(x, np.nan, dtype=float)
    if win <= 1:
        y[valid] = x[valid]
        return y
    for a, b in segments(valid):
        s = x[a:b]
        k = np.ones(min(win, (b - a) | 1 if (b - a) % 2 else b - a - 1) or 1)
        num = np.convolve(s, k, "same")
        den = np.convolve(np.ones_like(s), k, "same")
        y[a:b] = num / den
    return y


EST_SOURCES = ("partial", "flow", "hold")  # homografia estimada (sem os pontos do campo completos)


def parse_source_scale(s: str | None) -> dict[str, float]:
    """'partial=0.7,flow=0.8' -> {'partial': 0.7, 'flow': 0.8}."""
    out = {}
    for item in (s or "").split(","):
        if item.strip():
            k, v = item.split("=")
            out[k.strip()] = float(v)
    return out


def kinematics(path: pd.DataFrame, t0: float, t1: float, hz: float, max_gap: float,
               pos_smooth: float, max_kmh: float, max_acc: float, max_jump: float = 1.5,
               src_scale: dict[str, float] | None = None) -> pd.DataFrame:
    """Grade regular de `hz`: posição, velocidade (m/s), aceleração (m/s²), passo (m) e a origem
    da homografia da observação mais próxima (`src`). `src_scale` multiplica passo e velocidade
    de cada origem (calibração contra GPS)."""
    n = int((t1 - t0) * hz) + 1
    t = t0 + np.arange(n) / hz
    x = np.full(n, np.nan)
    y = np.full(n, np.nan)
    src = np.full(n, "", dtype=object)
    p = path[(path.t >= t0) & (path.t <= t1)]
    if len(p) and "src" in p:
        pt0 = p.t.to_numpy()
        jj = np.clip(np.searchsorted(pt0, t), 1, len(pt0) - 1) if len(pt0) > 1 else np.zeros(n, int)
        if len(pt0) > 1:
            jj = np.where(np.abs(pt0[jj - 1] - t) < np.abs(pt0[jj] - t), jj - 1, jj)
        src = p.src.to_numpy().astype(object)[jj]
    if len(p) >= 2:
        pt = p.t.to_numpy()
        ix = np.interp(t, pt, p.x.to_numpy())
        iy = np.interp(t, pt, p.y.to_numpy())
        # só interpola onde a observação mais próxima de cada lado está a ≤ max_gap
        j = np.searchsorted(pt, t)
        prev_t = pt[np.clip(j - 1, 0, len(pt) - 1)]
        next_t = pt[np.clip(j, 0, len(pt) - 1)]
        exact = np.isclose(pt[np.clip(j, 0, len(pt) - 1)], t, atol=0.5 / hz)
        ok = exact | ((t >= pt[0]) & (t <= pt[-1]) & (next_t - prev_t <= max_gap))
        x[ok], y[ok] = ix[ok], iy[ok]
    valid = np.isfinite(x)
    # salto impossível entre amostras (troca de candidato, erro da homografia): corta o trecho em
    # vez de derivar a velocidade através dele
    jump = np.zeros(n, bool)
    jump[1:] = valid[1:] & valid[:-1] & (np.hypot(np.diff(x), np.diff(y)) > max_jump * 10 / hz)
    valid &= ~jump
    # trechos muito curtos não dão velocidade confiável
    for a, b in segments(valid):
        if b - a < hz:
            valid[a:b] = False
    win = max(1, int(round(pos_smooth * hz)) | 1)
    xs, ys = smooth(x, valid, win), smooth(y, valid, win)
    step = np.zeros(n)
    sp = np.full(n, np.nan)
    st = np.hypot(np.diff(xs), np.diff(ys))
    both = valid[1:] & valid[:-1]
    step[1:][both] = st[both]
    sp[1:][both] = st[both] * hz
    # trecho começando: primeira amostra herda a velocidade da segunda
    starts = valid & ~np.concatenate([[False], valid[:-1]])
    sp[starts] = np.concatenate([sp[1:], [np.nan]])[starts]
    if src_scale:
        f = np.array([src_scale.get(str(v), 1.0) for v in src])
        step, sp = step * f, sp * f
    bad = sp * 3.6 > max_kmh
    step[bad], valid[bad] = 0.0, False
    sp[bad] = np.nan
    # o descarte deixa pedaços soltos entre amostras ruins: também saem
    for a, b in segments(valid):
        if b - a < hz:
            valid[a:b], step[a:b], sp[a:b] = False, 0.0, np.nan
    sp1 = smooth(np.nan_to_num(sp), valid, max(1, int(round(hz)) | 1))        # 1 s: faixas
    sp05 = smooth(np.nan_to_num(sp), valid, max(1, int(round(0.5 * hz)) | 1))  # 0,5 s: acel.
    acc = np.full(n, np.nan)
    for a, b in segments(valid):
        if b - a >= 3:
            acc[a:b] = np.gradient(sp05[a:b], 1 / hz)
    acc = smooth(np.nan_to_num(acc), valid, max(1, int(round(0.5 * hz)) | 1))
    # nas bordas de cada trecho a derivada é de um lado só: não vale como aceleração
    edge = max(1, int(round(0.5 * hz)))
    for a, b in segments(valid):
        acc[a:a + edge] = np.nan
        acc[max(a, b - edge):b] = np.nan
    acc[np.abs(acc) > max_acc] = np.nan  # fisiologicamente implausível: erro da homografia
    return pd.DataFrame({"t": t, "x": xs, "y": ys, "valid": valid, "step": step,
                         "v": sp1, "v05": sp05, "acc": acc, "src": src})


# ----------------------------------------------------------------------------- métricas

def runs_above(mask: np.ndarray, min_len: int, merge: int = 0) -> list[tuple[int, int]]:
    seg = segments(mask)
    if merge and seg:
        m = [list(seg[0])]
        for a, b in seg[1:]:
            if a - m[-1][1] <= merge:
                m[-1][1] = b
            else:
                m.append([a, b])
        seg = [tuple(s) for s in m]
    return [(a, b) for a, b in seg if b - a >= min_len]


def top_peaks(k: pd.DataFrame, sign: int, n: int, sep: float, hz: float) -> list[int]:
    a = (k.acc * sign).to_numpy()
    a = np.where(k.valid & np.isfinite(a), a, -np.inf)
    picked: list[int] = []
    for i in np.argsort(-a):
        if not np.isfinite(a[i]) or a[i] <= 0 or len(picked) >= n:
            break
        if all(abs(i - j) > sep * hz for j in picked):
            picked.append(int(i))
    return picked


def clock(t: float, start: dt.datetime | None) -> str:
    if start is None:
        s = int(round(t))
        return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"
    return (start + dt.timedelta(seconds=t)).strftime("%H:%M:%S")


def half_report(k: pd.DataFrame, name: str, hz: float, args, start_clock) -> dict:
    t0 = float(k.t.iat[0])
    dur = float(k.t.iat[-1] - t0)
    valid = k.valid.to_numpy()
    kmh = k.v.to_numpy() * 3.6
    step = k.step.to_numpy()
    total = float(step.sum())
    bands = []
    for lo, hi in BANDS:
        m = valid & (kmh >= lo) & (kmh < hi if hi < 40 else True)
        bands.append(float(step[m].sum()))
    vis = float(valid.sum() / hz)
    # quanto da distância vem de homografia estimada (pontos parciais / fluxo óptico), que mede
    # ~30–45% mais m/min que a homografia completa neste tipo de transmissão
    src = k.src.astype(str).to_numpy() if "src" in k else np.full(len(k), "")
    est = np.isin(src, EST_SOURCES)
    by_source = {"full_m": round(float(step[valid & ~est].sum()), 0),
                 "est_m": round(float(step[valid & est].sum()), 0),
                 "full_s": round(float((valid & ~est).sum() / hz), 1),
                 "est_s": round(float((valid & est).sum() / hz), 1)}

    # corridas (≥ 20 km/h) e sprints (≥ 25 km/h)
    mr = int(round(args.min_run * hz))
    runs = []
    for a, b in runs_above(valid & (kmh >= 20), mr, merge=int(0.5 * hz)):
        seg = slice(a, b)
        vmax = float(np.nanmax(kmh[seg]))
        sprint = len(runs_above(kmh[seg] >= 25, max(1, int(round(args.min_sprint * hz))))) > 0
        runs.append({"t": round(float(k.t.iat[a]) - t0, 1), "x0": round(float(k.x.iat[a]), 2),
                     "y0": round(float(k.y.iat[a]), 2), "x1": round(float(k.x.iat[b - 1]), 2),
                     "y1": round(float(k.y.iat[b - 1]), 2), "vmax": round(vmax, 1),
                     "dist": round(float(step[seg].sum()), 1), "sprint": bool(sprint)})

    # acelerações/desacelerações ≥ 3 m/s² por ≥ 0,5 s
    acc = k.acc.to_numpy()
    me = max(1, int(round(args.acc_min_dur * hz)))
    events = []
    for sign, kind in ((1, "acel"), (-1, "desacel")):
        for a, b in runs_above(valid & (sign * np.nan_to_num(acc) >= args.acc_thr), me):
            i = a + int(np.argmax(sign * acc[a:b]))
            events.append({"kind": kind, "t": round(float(k.t.iat[i]) - t0, 1),
                           "value": round(float(acc[i]), 2)})

    def point(i: int, label: str) -> dict:
        tt = float(k.t.iat[i])
        return {"id": label, "clock": clock(tt, start_clock), "min": round((tt - t0) / 60, 1),
                "value": round(float(acc[i]), 1), "speed": round(float(k.v05.iat[i] * 3.6), 1),
                "x": round(float(k.x.iat[i]), 2), "y": round(float(k.y.iat[i]), 2),
                "t": round(tt - t0, 1)}

    peaks = [point(i, f"A{j + 1}") for j, i in enumerate(top_peaks(k, 1, 3, args.peak_sep, hz))]
    peaks += [point(i, f"D{j + 1}") for j, i in enumerate(top_peaks(k, -1, 3, args.peak_sep, hz))]

    # séries por segundo
    sec = ((k.t - t0)).astype(int).to_numpy()
    ns = int(sec.max()) + 1
    d_s = np.bincount(sec, step, ns)
    d20_s = np.bincount(sec, np.where(kmh >= 20, step, 0), ns)
    d25_s = np.bincount(sec, np.where(kmh >= 25, step, 0), ns)
    v_s = np.bincount(sec, valid.astype(float), ns) / hz
    roll = 60
    ker = np.ones(roll)
    rd = np.convolve(d_s, ker, "same")
    rd20 = np.convolve(d20_s, ker, "same")
    rv = np.convolve(v_s, ker, "same")
    ok = rv >= roll / 3
    mpm = np.where(ok, rd / np.maximum(rv, 1e-9) * 60, np.nan)
    mpm20 = np.where(ok, rd20 / np.maximum(rv, 1e-9) * 60, np.nan)
    stride = max(1, int(args.series_step))
    series = {"t": [round(i / 60, 3) for i in range(0, ns, stride)],
              "total": [None if not np.isfinite(v) else round(float(v), 1) for v in mpm[::stride]],
              "hi": [None if not np.isfinite(v) else round(float(v), 2) for v in mpm20[::stride]]}
    avg_mpm = total / vis * 60 if vis else None
    d20_total = float(d20_s.sum())
    avg_mpm20 = d20_total / vis * 60 if vis else None

    # pior janela (sem suavizar): ritmo no tempo visível, só janelas com cobertura suficiente
    W = int(min(args.worst_window, max(1, round(dur))))
    worst = []
    if W >= 1 and ns >= W:
        cs = lambda a: np.concatenate([[0], np.cumsum(a)])  # noqa: E731
        c_d, c20, c25, cv = cs(d_s), cs(d20_s), cs(d25_s), cs(v_s)
        wsum, w20 = c_d[W:] - c_d[:-W], c20[W:] - c20[:-W]
        wvis = cv[W:] - cv[:-W]
        enough = wvis >= args.worst_coverage * W
        for crit, arr in (("total", wsum), ("hi", w20)) if enough.any() else ():
            rate = np.where(enough, arr / np.maximum(wvis, 1e-9), -1)
            i = int(np.argmax(rate))
            n_acc = sum(e["kind"] == "acel" and i <= e["t"] < i + W for e in events)
            n_dec = sum(e["kind"] == "desacel" and i <= e["t"] < i + W for e in events)
            vis_w = float(wvis[i])
            worst.append({"criterion": crit, "start_min": round(i / 60, 2),
                          "end_min": round((i + W) / 60, 2), "total": round(float(wsum[i]), 0),
                          "mpm": round(float(wsum[i]) / vis_w * 60, 0) if vis_w else None,
                          "hi": round(float(w20[i]), 0), "sprint": round(float(c25[i + W] - c25[i]), 0),
                          "acc": n_acc, "dec": n_dec, "coverage": round(vis_w / W, 3)})

    # mapa de calor (1 m, gaussiana)
    P = k[k.valid]
    H, _, _ = np.histogram2d(P.x.clip(0, PITCH_LENGTH - 1e-6), P.y.clip(0, PITCH_WIDTH - 1e-6),
                             bins=[int(PITCH_LENGTH), int(PITCH_WIDTH)],
                             range=[[0, PITCH_LENGTH], [0, PITCH_WIDTH]])
    H = cv2.GaussianBlur(H.astype(np.float32), (0, 0), args.heat_sigma)
    if H.max() > 0:
        H = H / H.max()
    heat = [[round(float(v), 3) for v in row] for row in H]

    return {
        "name": name, "start": round(t0, 2), "duration_s": round(dur, 1),
        "visible_s": round(vis, 1), "coverage": round(vis / dur, 4) if dur else 0,
        "start_clock": clock(t0, start_clock),
        "distance": round(total, 0), "bands": [round(b, 0) for b in bands],
        "v_avg": round(total / vis * 3.6, 1) if vis else None,
        "v_max": round(float(np.nanmax(kmh[valid])), 1) if valid.any() else None,
        "runs20": len(runs), "sprints25": sum(r["sprint"] for r in runs),
        "acc3": sum(e["kind"] == "acel" for e in events),
        "dec3": sum(e["kind"] == "desacel" for e in events),
        "runs": runs, "events": events, "peaks": peaks,
        "series": series, "avg_mpm": round(avg_mpm, 1) if avg_mpm else None,
        "avg_mpm_hi": round(avg_mpm20, 2) if avg_mpm20 is not None else None,
        "worst_window_s": W, "worst": worst, "heat": heat, "by_source": by_source,
    }


# ----------------------------------------------------------------------------- decisões

def decision_indicators(args, det_path: Path, d: pd.DataFrame, kit_tids: set[int],
                        ks: list[pd.DataFrame], start_clock, out: Path, stem: str) -> dict | None:
    """Apitos, faltas e bolas paradas (foul_events.py) + indicadores de decisão e posicionamento."""
    import referee_decisions as rd

    print("      decisões: apitos, faltas, bolas paradas e posicionamento")
    try:
        tr, fouls, whistles, stops, ev, info = rd.detect_events(
            det_path, args.video, out, shlex.split(args.foul_args or ""))
    except SystemExit as e:
        print(f"      AVISO: indicadores de decisão desligados ({e})")
        return None
    poss_path = det_path.with_name(f"{stem}_possession.csv")
    poss = pd.read_csv(poss_path) if poss_path.exists() else None
    ar_obs = rd.ar_observations(d, kit_tids)
    res = rd.analyze(tr, fouls, whistles, stops, rd.RefTrack(ks), ks, HALF_NAMES[:len(ks)], ar_obs, poss,
                     ev, lambda t: clock(t, start_clock), args.far_ar_half == "esquerda",
                     args.diagonal_width, args.lead_margin, collective_whistle=args.collective_whistle)
    res["info"] = {**info, "possession": poss is not None, "ar_obs": len(ar_obs)}
    write_decisions_csv(res, out / f"{stem}_referee_decisions.csv", out / f"{stem}_referee_scenes.csv")
    n = len(res["decisions"])
    seen = sum(x["dist"] is not None for x in res["decisions"])
    print(f"      {info['whistles_audio']} apitos no áudio, {n} decisões ({seen} com o árbitro visível), "
          f"{len(res['setpieces'])} bolas paradas, {len(res['unmarked'])} contatos sem apito para revisar")
    return res


def write_decisions_csv(res: dict, path: Path, scenes: Path) -> None:
    cols = ["id", "foul_id", "half", "t", "t_src", "min", "clock", "tipo", "status", "conf", "fonte", "dist", "faixa",
            "angle", "angle_cat", "n_line", "blocked", "vision", "speed", "speed_cat", "coverage",
            "closed_angle", "ar_src", "ar_dist", "ar_angle", "ar_angle_cat", "likely_ar"]
    rows = []
    for x in res["decisions"]:
        r = {c: x.get(c) for c in cols}
        r["lance_x"], r["lance_y"] = x["point"]
        r["arbitro_x"], r["arbitro_y"] = x["ref"] or (None, None)
        r["assistente_x"], r["assistente_y"] = x["ar"] or (None, None)
        r["bola_x"], r["bola_y"] = x["scene"]["ball"] or (None, None)
        rows.append(r)
    pd.DataFrame(rows).to_csv(path, index=False)
    # coordenadas por lance: todos os atletas, bola, árbitro e assistente no apito
    sc = []
    for x in res["decisions"]:
        base = {"decisao": x["id"], "t": x["t"], "clock": x["clock"]}
        for p in x["scene"]["players"]:
            sc.append({**base, "papel": "goleiro" if p[4] else "jogador", "equipe": p[2], "track_id": p[3],
                       "x": p[0], "y": p[1]})
        for role, v in (("bola", x["scene"]["ball"]), ("arbitro", x["ref"]), ("assistente", x["ar"]),
                        ("lance", x["point"])):
            if v:
                sc.append({**base, "papel": role, "equipe": "", "track_id": "", "x": v[0], "y": v[1]})
    pd.DataFrame(sc).to_csv(scenes, index=False)


# ----------------------------------------------------------------------------- principal

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Relatório físico do árbitro (HTML) a partir do vídeo.")
    p.add_argument("video", help="vídeo da partida")
    p.add_argument("-o", "--output-dir", default="saida", help="pasta de saída (padrão: ./saida)")
    p.add_argument("--detections", help="CSV de detecções já gerado com --pitch (padrão: <saida>/<nome>_detections.csv)")
    p.add_argument("--source-scale", default=None,
                   help="fator de passo/velocidade por origem da homografia, calibrado contra GPS "
                        "(ex.: partial=0.72,flow=0.8; padrão sem correção)")
    p.add_argument("--frame-skip", type=int, default=3,
                   help="na detecção, analisa 1 a cada N quadros (padrão 3 = 10 q/s em vídeo de 30 fps, a "
                        "taxa da grade cinemática; ~2,8× mais rápido que 1)")
    p.add_argument("--redetect", action="store_true", help="roda a detecção mesmo se o CSV existir")
    p.add_argument("--pitch-weights", help="pesos do modelo do campo (repassado ao detect_soccer.py)")
    p.add_argument("--device", help="repassado ao detect_soccer.py")
    p.add_argument("--verbose", action="store_true", help="mostra toda a saída do detect_soccer.py")
    p.add_argument("--detect-args", nargs=argparse.REMAINDER,
                   help="demais opções do detect_soccer.py (sempre por último)")
    g = p.add_argument_group("partida")
    g.add_argument("--half", type=parse_half, action="append", default=[], metavar="INÍCIO-FIM",
                   help="trecho de um tempo no vídeo (s, mm:ss ou h:mm:ss); repita para o 2º tempo. "
                        "Padrão: o vídeo todo como 1º tempo")
    g.add_argument("--clock-start", help="horário local (HH:MM:SS) no instante 0 do vídeo; "
                                         "sem ele, a coluna Horário mostra o tempo do vídeo")
    g.add_argument("--referee", default="Árbitro", help="nome do árbitro")
    g.add_argument("--match", default="", help="jogo (ex.: Corinthians x Botafogo)")
    g.add_argument("--date", default="", help="data do jogo (ex.: 14/11/2026)")
    g = p.add_argument_group("identificação do árbitro")
    g.add_argument("--referee-color", type=parse_color,
                   help="cor da camisa do árbitro (#rrggbb ou nome: preto, amarelo...); padrão: automática")
    g.add_argument("--color-every", type=float, default=0.5, help="amostra de cor a cada N s (padrão 0.5)")
    g.add_argument("--color-margin", type=float, default=5.0,
                   help="folga mínima (Lab) entre a cor do árbitro e a das equipes (padrão 5)")
    g.add_argument("--label-ratio", type=float, default=0.5,
                   help="track vira árbitro se o modelo o rotula 'referee' nessa fração (padrão 0.5)")
    g.add_argument("--label-min", type=int, default=10,
                   help="mínimo de detecções do track para valer o rótulo (padrão 10)")
    g.add_argument("--min-team-sep", type=float, default=20.0,
                   help="distância mínima (Lab) entre as cores das equipes para usar a cor (padrão 20)")
    g.add_argument("--sideline", type=float, default=1.5,
                   help="ignora candidatos a menos de N m da linha lateral (assistentes; padrão 1.5)")
    g = p.add_argument_group("decisões e posicionamento")
    g.add_argument("--no-decisions", action="store_true",
                   help="não calcula apitos, decisões, bolas paradas e posicionamento")
    g.add_argument("--foul-args", help='opções do foul_events.py entre aspas (ex.: "--audio-offset -1.2")')
    g.add_argument("--far-ar-half", choices=["esquerda", "direita"], default="esquerda",
                   help="metade coberta pelo assistente do lado de cima, se ele não aparecer (padrão esquerda)")
    g.add_argument("--diagonal-width", type=float, default=12.0,
                   help="distância máx. (m) à diagonal para contar como dentro dela (padrão 12)")
    g.add_argument("--collective-whistle", type=float, default=8.0,
                   help="falta achada só pela parada coletiva vale só com apito do áudio entre 5 s antes e "
                        "N s depois (padrão 8; 0 = aceita todas)")
    g.add_argument("--lead-margin", type=float, default=3.0,
                   help="faixa (m) em que o árbitro está 'ao lado' da linha da bola (padrão 3)")
    g = p.add_argument_group("cálculo")
    g.add_argument("--hz", type=float, default=10.0, help="taxa da grade (padrão 10 Hz)")
    g.add_argument("--max-gap", type=float, default=1.0, help="lacuna máxima interpolada, s (padrão 1)")
    g.add_argument("--pos-smooth", type=float, default=0.7, help="suavização da posição, s (padrão 0.7)")
    g.add_argument("--max-speed-kmh", type=float, default=36.0, help="descarta passos acima disso (padrão 36)")
    g.add_argument("--max-jump", type=float, default=1.5,
                   help="salto máx. (m) entre amostras a 10 Hz; acima disso o trecho é cortado (padrão 1.5)")
    g.add_argument("--max-acc", type=float, default=9.0,
                   help="descarta acelerações acima disso, m/s² (erro da homografia; padrão 9)")
    g.add_argument("--min-run", type=float, default=1.0, help="duração mínima de corrida ≥20 km/h, s (padrão 1)")
    g.add_argument("--min-sprint", type=float, default=0.5, help="tempo ≥25 km/h para virar sprint, s (padrão 0.5)")
    g.add_argument("--acc-thr", type=float, default=3.0, help="limiar de acel./desacel., m/s² (padrão 3)")
    g.add_argument("--acc-min-dur", type=float, default=0.5, help="duração mínima do evento, s (padrão 0.5)")
    g.add_argument("--peak-sep", type=float, default=3.0, help="separação entre picos A1–A3/D1–D3, s (padrão 3)")
    g.add_argument("--worst-window", type=float, default=180, help="janela do pior cenário, s (padrão 180)")
    g.add_argument("--worst-coverage", type=float, default=0.7,
                   help="fração mínima da janela com o árbitro visível (padrão 0.7)")
    g.add_argument("--heat-sigma", type=float, default=3.0, help="suavização do mapa de calor, m (padrão 3)")
    g.add_argument("--series-step", type=int, default=5, help="passo das séries no HTML, s (padrão 5)")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = Path(args.video).stem
    vi = video_info(args.video)
    print(f"[i] {Path(args.video).name}: {vi['w']}x{vi['h']} @ {vi['fps']:.2f} fps, "
          f"{vi['frames']} quadros ({hms(vi['duration'])} de vídeo)")
    det_path = ensure_detections(args)
    d = load_detections(det_path)
    fps_t = d.drop_duplicates("frame").timestamp
    t_first, t_last = float(fps_t.min()), float(fps_t.max())

    col = track_colors(args.video, d, args.color_every, out / f"{stem}_track_colors.csv", det_path)
    print("[3/3] árbitro, métricas e relatório")
    tids, ref_info = identify_referee(d, col, args.referee_color, args.color_margin,
                                      args.label_ratio, args.label_min, args.min_team_sep)
    if not tids:
        raise SystemExit("árbitro não encontrado: informe --referee-color.")
    path = referee_path(d, tids, max_speed=11.0, sideline=args.sideline, reacquire=3.0, frame_h=vi["h"],
                        info=ref_info)
    for k in [k for k in ref_info if k.startswith("_")]:
        ref_info.pop(k)
    pitch_csv = det_path.with_name(det_path.stem.removesuffix("_detections") + "_pitch.csv")
    if pitch_csv.exists():
        ps = pd.read_csv(pitch_csv, usecols=["frame", "source"]).drop_duplicates("frame")
        path = path.merge(ps.rename(columns={"source": "src"}), on="frame", how="left")
        path["src"] = path.src.fillna("")
    if len(path) < 2:
        raise SystemExit("poucas posições do árbitro com campo calibrado.")

    halves = args.half or [(t_first, t_last)]
    if len(halves) > 2:
        raise SystemExit("no máximo dois tempos (--half duas vezes).")
    start_clock = None
    if args.clock_start:
        h, m, s = (int(float(v)) for v in (args.clock_start.split(":") + ["0", "0"])[:3])
        start_clock = dt.datetime(2000, 1, 1, h, m, s)

    reports, tracks = [], []
    for i, (a, b) in enumerate(halves):
        a, b = max(a, t_first), min(b, t_last)
        if b - a < 5:
            raise SystemExit(f"{HALF_NAMES[i]}: trecho {a:.0f}–{b:.0f} s fora das detecções.")
        k = kinematics(path, a, b, args.hz, args.max_gap, args.pos_smooth, args.max_speed_kmh, args.max_acc,
                       args.max_jump, parse_source_scale(args.source_scale))
        reports.append(half_report(k, HALF_NAMES[i], args.hz, args, start_clock))
        tracks.append(k.assign(half=HALF_NAMES[i], kmh=k.v * 3.6))

    decisions = None
    if not args.no_decisions:
        decisions = decision_indicators(args, det_path, d, tids, tracks, start_clock, out, stem)
        if decisions:
            for r, extra in zip(reports, decisions.pop("halves")):
                r["pos"] = extra

    pd.concat(tracks).round(3).to_csv(out / f"{stem}_referee_track.csv", index=False)
    fps = vi["fps"]
    total = sum(r["distance"] for r in reports)
    bands = [sum(r["bands"][j] for r in reports) for j in range(len(BANDS))]
    data = {
        "meta": {"referee": args.referee, "match": args.match, "date": args.date,
                 "video": Path(args.video).name, "fps": round(fps, 2) if fps else None,
                 "hz": args.hz, "clock": bool(start_clock),
                 "generated": dt.datetime.now().strftime("%d/%m/%Y %H:%M"),
                 "pitch": [PITCH_LENGTH, PITCH_WIDTH], "referee_id": ref_info,
                 "params": {"acc_thr": args.acc_thr, "acc_min_dur": args.acc_min_dur,
                            "min_run": args.min_run, "min_sprint": args.min_sprint,
                            "max_gap": args.max_gap, "pos_smooth": args.pos_smooth,
                            "max_speed_kmh": args.max_speed_kmh, "max_acc": args.max_acc, "worst_window": args.worst_window,
                            "worst_coverage": args.worst_coverage,
                            "source_scale": parse_source_scale(args.source_scale)}},
        "decisions": decisions,
        "bands": [list(b) for b in BANDS],
        "halves": reports,
        "game": {"distance": total, "bands": bands,
                 "v_max": max((r["v_max"] or 0) for r in reports),
                 "runs20": sum(r["runs20"] for r in reports),
                 "sprints25": sum(r["sprints25"] for r in reports),
                 "acc3": sum(r["acc3"] for r in reports), "dec3": sum(r["dec3"] for r in reports),
                 "visible_s": sum(r["visible_s"] for r in reports),
                 "duration_s": sum(r["duration_s"] for r in reports)},
    }
    js = out / f"{stem}_referee.json"
    js.write_text(json.dumps(data, ensure_ascii=False))
    html = TEMPLATE.read_text(encoding="utf-8")
    if DATA_MARK not in html:
        raise SystemExit(f"{TEMPLATE.name} sem o marcador {DATA_MARK}")
    payload = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    page = out / f"{stem}_referee_report.html"
    page.write_text(html.replace(DATA_MARK, payload), encoding="utf-8")

    print(f"[ok] árbitro: {ref_info['tracks']} tracks ({ref_info['method']}: cor {ref_info['tracks_color']}, "
          f"rótulo {ref_info['tracks_label']}; separação das equipes {ref_info['team_separation']}), "
          f"uniforme {ref_info['kit_color']}")
    for r in reports:
        print(f"  {r['name']}: {r['distance']:.0f} m em {r['visible_s'] / 60:.1f} min visíveis "
              f"({r['coverage']:.0%} do tempo), vmáx {r['v_max']} km/h, corridas≥20 {r['runs20']}, "
              f"sprints {r['sprints25']}, acel/desacel≥3 {r['acc3']}/{r['dec3']}")
    print(f"[ok] relatório: {page}\n[ok] dados: {js}\n[ok] trajetória: {out / f'{stem}_referee_track.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
