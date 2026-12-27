"""
Indicadores de decisão e posicionamento do árbitro, para o referee_report.py.

A decisão é o instante do apito (`foul_events.py`: apito do áudio ou, sem ele, a parada coletiva).
O ponto do lance é o do contato (`find_contact`) ou, sem contato claro, o da bola parada.

Por decisão: distância árbitro–lance e faixa, ângulo de visão, jogadores na linha de visão, visão
bloqueada, cobertura árbitro + assistente, velocidade do árbitro, posição do assistente e as
coordenadas de todos no apito. Ao longo do jogo: distância à bola, posição relativa à bola e à
diagonal, atraso nas transições, posicionamento em bolas paradas, área de cobertura, blocos de
15 min, lances com contato sem apito (para revisar) e alinhamento do assistente no impedimento.

Assistentes: observados quando aparecem (uniforme da arbitragem junto à linha lateral); senão,
estimados na linha do penúltimo defensor (ou na da bola, se ela estiver mais perto do gol), na
lateral e na metade do campo que cada um cobre, inferidas das próprias observações.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

import foul_events as fe

L, W = fe.PITCH_L, fe.PITCH_W
HZ = fe.HZ
DIST_BANDS = [(0, 5), (5, 10), (10, 15), (15, 20), (20, None)]
SPEED_CATS = [(3, "parado"), (15, "trotando"), (25, "correndo"), (None, "sprint")]
BODY_R = 0.3          # raio de um atleta visto de cima (m), para a oclusão
TARGET_R = 0.75       # raio do lance quando só há o ponto (sem o par do contato)
BOX_W = 40.32 / 2


# ----------------------------------------------------------------------------- utilidades

def faixa(d: float | None) -> str:
    if d is None or not np.isfinite(d):
        return "não visível"
    for lo, hi in DIST_BANDS:
        if hi is None or d < hi:
            return f"{lo}–{hi} m" if hi else f"> {lo} m"
    return ""


def speed_cat(kmh: float | None) -> str:
    if kmh is None or not np.isfinite(kmh):
        return ""
    for hi, name in SPEED_CATS:
        if hi is None or kmh < hi:
            return name
    return ""


def r2(v, nd=1):
    return None if v is None or not np.isfinite(v) else round(float(v), nd)


class RefTrack:
    """Posição e velocidade do árbitro (grade do referee_report) consultadas por instante."""

    def __init__(self, ks: list[pd.DataFrame]):
        k = pd.concat(ks).sort_values("t")
        self.t = k.t.to_numpy()
        self.x, self.y = k.x.to_numpy(), k.y.to_numpy()
        self.v = k.v.to_numpy()
        self.valid = k.valid.to_numpy(bool)

    def at(self, t: float, tol: float = 0.3) -> tuple[np.ndarray | None, float]:
        i = int(np.clip(np.searchsorted(self.t, t), 0, len(self.t) - 1))
        best = None
        for j in (i - 1, i, i + 1):
            if 0 <= j < len(self.t) and self.valid[j] and abs(self.t[j] - t) <= tol:
                if best is None or abs(self.t[j] - t) < abs(self.t[best] - t):
                    best = j
        if best is None:
            return None, math.nan
        return np.array([self.x[best], self.y[best]]), float(self.v[best] * 3.6)


def ball_at(tr: fe.Tracking, t: float, tol_bins: int = 3) -> np.ndarray | None:
    i = tr.bin(t)
    for d in range(tol_bins + 1):
        for j in (i - d, i + d):
            if 0 <= j < tr.n and np.isfinite(tr.ball[j, 0]):
                return tr.ball[j].copy()
    return None


def people_at(tr: fe.Tracking, t: float):
    q = tr.at(tr.bin(t))
    ok = np.isfinite(tr.p_xy[q][:, 0])
    return tr.p_xy[q][ok], tr.p_team[q][ok], tr.p_tid[q][ok], tr.p_gk[q][ok]


def track_pos(tr: fe.Tracking, tid, t: float, win: int = 3) -> np.ndarray | None:
    if tid in ("", None) or (isinstance(tid, float) and not np.isfinite(tid)):
        return None
    i = tr.bin(t)
    rows = fe._track_rows(tr, int(tid), i - win, i + win)
    if not len(rows):
        return None
    k = rows[np.argmin(np.abs(tr.p_bin[rows] - i))]
    return tr.p_xy[k].copy() if np.isfinite(tr.p_xy[k, 0]) else None


def left_team(tr: fe.Tracking, i0: int, i1: int) -> str | None:
    """Equipe que defende x = 0 no trecho (goleiros junto a cada gol)."""
    a, b = tr.start[max(0, i0)], tr.start[min(tr.n, i1)]
    xy, gk, team = tr.p_xy[a:b], tr.p_gk[a:b], tr.p_team[a:b]
    g = gk & ((xy[:, 0] < 16.5) | (xy[:, 0] > L - 16.5)) & (np.abs(xy[:, 1] - W / 2) < 12)
    left = xy[g, 0] < L / 2
    isA = team[g] == "A"
    votes = int((left == isA).sum()), int((left != isA).sum())
    if sum(votes) < 50 or max(votes) < 0.7 * sum(votes):
        return tr.left
    return "A" if votes[0] > votes[1] else "B"


def attacks_right(left: str | None, team: str) -> bool | None:
    return None if left is None or team not in ("A", "B") else team == left


def angle_between_lines(u: np.ndarray, v: np.ndarray) -> float:
    """Ângulo (0–90°) entre duas retas de direções u e v."""
    nu, nv = np.hypot(*u), np.hypot(*v)
    if nu < 1e-6 or nv < 1e-6:
        return math.nan
    c = abs(float(u @ v) / (nu * nv))
    return math.degrees(math.acos(min(1.0, c)))


def angle_at(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    """Ângulo (0–180°) em p entre p→a e p→b."""
    u, v = a - p, b - p
    nu, nv = np.hypot(*u), np.hypot(*v)
    if nu < 1e-6 or nv < 1e-6:
        return math.nan
    return math.degrees(math.acos(float(np.clip(u @ v / (nu * nv), -1, 1))))


# ----------------------------------------------------------------------------- assistentes

@dataclass
class ARSetup:
    far_left: bool            # o assistente do lado de cima (y = 0) cobre a metade esquerda
    source: str               # "observado" ou "padrão"
    n_far: int
    n_near: int


def ar_observations(d: pd.DataFrame, kit_tids: set[int]) -> pd.DataFrame:
    """Uniforme da arbitragem junto às laterais (sem o 4º árbitro, no meio do lado de baixo)."""
    c = d[d.track_id.isin(kit_tids) & d.pitch_x.notna() & d.pitch_y.notna()]
    c = c[(c.pitch_x > -2) & (c.pitch_x < L + 2)]
    far = (c.pitch_y < 2.5) & (c.pitch_y > -5)
    near = (c.pitch_y > W - 2.5) & (c.pitch_y < W + 5) & ~((np.abs(c.pitch_x - L / 2) < 10) & (c.pitch_y > W + 1))
    c = c[far | near]
    return pd.DataFrame({"t": c.timestamp.to_numpy(), "x": c.pitch_x.to_numpy(), "y": c.pitch_y.to_numpy(),
                         "far": (c.pitch_y < W / 2).to_numpy()}).sort_values("t").reset_index(drop=True)


def ar_setup(obs: pd.DataFrame, default_far_left: bool) -> ARSetup:
    far, near = obs[obs.far], obs[~obs.far]
    if len(far) >= 30 and len(far) >= len(near):
        return ARSetup(bool(far.x.median() < L / 2), "observado", len(far), len(near))
    if len(near) >= 30:
        return ARSetup(not bool(near.x.median() < L / 2), "observado", len(far), len(near))
    return ARSetup(default_far_left, "padrão", len(far), len(near))


def offside_line(xy, team, gk, defending: str, goal_left: bool) -> float:
    """x da linha do penúltimo defensor da equipe que defende o gol (sem o goleiro visível, ele
    está na linha do gol e vale o último jogador de linha)."""
    m = team == defending
    if m.sum() < 3:
        return math.nan
    xs = xy[m, 0] if goal_left else L - xy[m, 0]
    g = gk[m]
    xs_sorted = np.sort(xs)
    if g.any():
        line = xs_sorted[1] if len(xs_sorted) > 1 else math.nan
    else:
        line = xs_sorted[0]
    return float(line if goal_left else L - line)


class Assistants:
    def __init__(self, obs: pd.DataFrame, setup: ARSetup, tr: fe.Tracking, left_of):
        self.obs, self.setup, self.tr, self.left_of = obs, setup, tr, left_of
        self.ot = obs.t.to_numpy()

    def half_of(self, x: float) -> str:
        return "left" if x < L / 2 else "right"

    def is_far(self, half: str) -> bool:
        return (half == "left") == self.setup.far_left

    def observed(self, t: float, far: bool, tol: float = 0.4) -> np.ndarray | None:
        a, b = np.searchsorted(self.ot, t - tol), np.searchsorted(self.ot, t + tol)
        o = self.obs.iloc[a:b]
        o = o[o.far == far]
        if not len(o):
            return None
        k = int(np.argmin(np.abs(o.t.to_numpy() - t)))
        return np.array([o.x.iat[k], o.y.iat[k]])

    def line_x(self, t: float, half: str) -> float:
        xy, team, _, gk = people_at(self.tr, t)
        left = self.left_of(t)
        if left is None:
            return math.nan
        defending = left if half == "left" else fe.other(left)
        return offside_line(xy, team, gk, defending, half == "left")

    def at(self, t: float, half: str) -> tuple[np.ndarray | None, str]:
        """Assistente da metade `half` no instante t: observado, senão estimado."""
        far = self.is_far(half)
        o = self.observed(t, far)
        if o is not None:
            return o, "observado"
        line = self.line_x(t, half)
        b = ball_at(self.tr, t)
        if not np.isfinite(line):
            return None, ""
        x = line
        if b is not None:
            x = min(x, b[0]) if half == "left" else max(x, b[0])
        x = float(np.clip(x, 0, L / 2) if half == "left" else np.clip(x, L / 2, L))
        return np.array([x, -1.0 if far else W + 1.0]), "estimado"

    def diagonal(self) -> tuple[np.ndarray, np.ndarray]:
        """Diagonal do árbitro: liga os cantos opostos aos assistentes de cada metade (o lance
        fica entre o árbitro e o assistente)."""
        if self.setup.far_left:
            return np.array([0.0, W]), np.array([L, 0.0])
        return np.array([0.0, 0.0]), np.array([L, W])


def dist_to_line(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    u = b - a
    return abs(float(u[0] * (p[1] - a[1]) - u[1] * (p[0] - a[0]))) / float(np.hypot(*u))


# ----------------------------------------------------------------------------- visão

def occlusion(ref: np.ndarray, target: list[np.ndarray], others: np.ndarray) -> tuple[int, float]:
    """Quantos atletas ficam entre o árbitro e o lance e que fração do lance eles cobrem.

    O lance é o segmento entre os dois atletas do contato (ou um disco em volta do ponto); cada
    atleta é um disco de raio BODY_R. Tudo em ângulos vistos do árbitro, em 2D (sem altura).
    """
    def ang(p):
        return math.atan2(p[1] - ref[1], p[0] - ref[0])

    if len(target) == 2:
        a0, a1 = ang(target[0]), ang(target[1])
        d_t = min(np.hypot(*(target[0] - ref)), np.hypot(*(target[1] - ref)))
        pads = [math.asin(min(1.0, BODY_R / max(np.hypot(*(p - ref)), BODY_R))) for p in target]
        base = a0
        rel = [0.0, (a1 - base + math.pi) % (2 * math.pi) - math.pi]
        lo, hi = min(rel) - max(pads), max(rel) + max(pads)
        center = np.mean(target, axis=0)
    else:
        center = target[0]
        d_t = float(np.hypot(*(center - ref)))
        base = ang(center)
        h = math.asin(min(1.0, TARGET_R / max(d_t, TARGET_R)))
        lo, hi = -h, h
    if hi - lo <= 0:
        return 0, 0.0
    ivs = []
    n = 0
    for p in others:
        dp = float(np.hypot(*(p - ref)))
        if dp < 0.5 or dp >= d_t - 0.3:
            continue                                   # atrás do lance (ou o próprio árbitro)
        c = (ang(p) - base + math.pi) % (2 * math.pi) - math.pi
        h = math.asin(min(1.0, BODY_R / dp))
        a, b = max(lo, c - h), min(hi, c + h)
        if b > a:
            ivs.append((a, b))
            n += 1
    covered, cur = 0.0, None
    for a, b in sorted(ivs):
        if cur is None or a > cur[1]:
            if cur:
                covered += cur[1] - cur[0]
            cur = [a, b]
        else:
            cur[1] = max(cur[1], b)
    if cur:
        covered += cur[1] - cur[0]
    return n, covered / (hi - lo)


def vision_cat(frac: float) -> str:
    return "livre" if frac < 0.15 else "parcial" if frac < 0.7 else "total"


def view_angle(ref: np.ndarray, point: np.ndarray, axis: np.ndarray | None, play_dir: float | None
               ) -> tuple[float, str]:
    """Ângulo entre a linha de visão e o eixo do lance (par do contato, ou o sentido do jogo).

    ≥ 60° lateral (vê o espaço entre os atletas), 30–60° diagonal, < 30° alinhado: por trás (o
    árbitro olha no sentido do ataque de quem sofreu) ou de frente.
    """
    sight = point - ref
    ax = axis if axis is not None and np.hypot(*axis) > 0.2 else (
        np.array([1.0, 0.0]) if play_dir is not None else None)
    if ax is None:
        return math.nan, ""
    a = angle_between_lines(sight, ax)
    if not np.isfinite(a):
        return a, ""
    if a >= 60:
        return a, "lateral"
    if a >= 30:
        return a, "diagonal"
    if play_dir is None:
        return a, "alinhado"
    return a, "por trás" if sight[0] * play_dir > 0 else "de frente"


# ----------------------------------------------------------------------------- eventos

def detect_events(det_path: Path, video: str, out_dir: Path, fargs: list[str]):
    """Roda os passos do foul_events.py e devolve o tracking, as faltas, os apitos e as paradas."""
    p = fe.build_parser()
    args = p.parse_args([str(det_path), "--video", video, "--no-clips", *fargs])
    tr = fe.Tracking(det_path, args.defends_left)
    whistles: list[fe.Whistle] = []
    audio_ok = False
    if not args.no_audio:
        y = fe.load_audio(Path(args.audio or video))
        if y is not None and not fe.is_silent(y):
            whistles = fe.detect_whistles(y, min_prom_db=args.whistle_db)
            off = args.audio_offset if args.audio else 0.0
            for w in whistles:
                w.t += off
            whistles = [w for w in whistles if tr.t0 <= w.t <= tr.time(tr.n - 1)]
            audio_ok = True
    n_audio = len(whistles)
    if args.collective != "nunca":
        coll = fe.find_collective_stops(tr, args.collective_speed, args.collective_min,
                                        min_decel=args.collective_decel)
        whistles, _ = fe.fuse_whistles(whistles, coll)
    stem = det_path.stem.removesuffix("_detections")
    ev = args.team_events or det_path.with_name(f"{stem}_team_events.csv")
    fouls, _ = fe.detect_fouls(tr, whistles, args, fe.load_offside(ev))
    fe.write_csv(out_dir / f"{stem}_fouls.csv", fe.FOUL_FIELDS, fouls)
    stops = fe.find_stops(tr, args.stop_radius, args.min_stop)
    for s in stops:
        s.restart = fe.find_restart(tr, s)
    stops, _ = fe.drop_phantom(tr, stops, args.phantom_repeat)
    info = {"audio": audio_ok, "whistles_audio": n_audio,
            "whistles_total": len(whistles), "fouls": len(fouls)}
    return tr, fouls, whistles, stops, ev, info


def transitions(poss: pd.DataFrame) -> list[float]:
    """Instantes de troca de posse: o 1º toque da nova equipe na sequência que virou a posse
    (o possession.csv só confirma a troca alguns segundos depois)."""
    p = poss.possession_team.fillna("").astype(str).to_numpy()
    near = poss.team_near_ball.fillna("").astype(str).to_numpy()
    t = poss.timestamp.to_numpy()
    out = []
    for i in np.flatnonzero((p[1:] != p[:-1]) & (p[1:] != "") & (p[:-1] != "")) + 1:
        new, old = p[i], p[i - 1]
        j, first = i, i
        while j > 0 and near[j] != old and t[i] - t[j] < 20:
            if near[j] == new:
                first = j
            j -= 1
        out.append(float(t[first]))
    return out


# ----------------------------------------------------------------------------- principal

def analyze(tr: fe.Tracking, fouls: list[dict], whistles: list[fe.Whistle], stops, ref: RefTrack,
            ks: list[pd.DataFrame], half_names: list[str], ar_obs: pd.DataFrame, poss: pd.DataFrame | None,
            team_events: Path | None, clock, default_far_left: bool, diag_width: float,
            lead_margin: float, whistle_stop: float = 12.0, collective_whistle: float = 8.0) -> dict:
    starts = [float(k.t.iat[0]) for k in ks]
    ends = [float(k.t.iat[-1]) for k in ks]

    def half_idx(t: float) -> int | None:
        for h, (a, b) in enumerate(zip(starts, ends)):
            if a <= t <= b:
                return h
        return None

    lefts = [left_team(tr, tr.bin(a), tr.bin(b)) for a, b in zip(starts, ends)]

    def left_of(t: float):
        h = half_idx(t)
        return lefts[h] if h is not None else tr.left

    setups = []
    for a, b in zip(starts, ends):
        o = ar_obs[(ar_obs.t >= a) & (ar_obs.t <= b)]
        setups.append(ar_setup(o, default_far_left))
    asts = [Assistants(ar_obs, s, tr, left_of) for s in setups]

    def ast(t: float) -> Assistants:
        h = half_idx(t)
        return asts[h if h is not None else 0]

    # ---- decisões (apitos)
    def decision(t: float, h: int, point: np.ndarray, tipo: str, status: str, conf, fonte: str,
                 t_src: str, victim: str, tv="", ti="", foul_id="") -> dict:
        pv, po = track_pos(tr, tv, t), track_pos(tr, ti, t)
        pair = [p for p in (pv, po) if p is not None]
        if len(pair) == 2 and np.hypot(*(pair[0] - pair[1])) < 4:
            point = np.mean(pair, axis=0) if tipo != "penalti" else point
        rp, kmh = ref.at(t)
        A = ast(t)
        half_side = A.half_of(point[0])
        arp, ar_src = A.at(t, half_side)
        ar_ = attacks_right(lefts[h], victim) if victim else None
        play_dir = None if ar_ is None else (1.0 if ar_ else -1.0)
        xy, team, tid, gk = people_at(tr, t)
        excl = {int(v) for v in (tv, ti) if v not in ("", None)}
        others = xy[~np.isin(tid, list(excl))] if len(xy) else np.zeros((0, 2))
        row = {"id": 0, "foul_id": foul_id, "half": h, "t": round(t, 1), "min": round((t - starts[h]) / 60, 1),
               "clock": clock(t), "tipo": tipo, "status": status, "conf": conf,
               "fonte": fonte, "point": [r2(point[0], 2), r2(point[1], 2)], "t_src": t_src,
               "victim": victim, "ref": None, "dist": None, "faixa": "não visível", "angle": None,
               "angle_cat": "", "n_line": None, "blocked": None, "vision": "", "speed": r2(kmh),
               "speed_cat": speed_cat(kmh), "ar": None, "ar_src": ar_src, "ar_dist": None,
               "ar_angle": None, "ar_angle_cat": "", "closed_angle": None, "coverage": "",
               "likely_ar": False}
        if arp is not None:
            row["ar"] = [r2(arp[0], 2), r2(arp[1], 2)]
            row["ar_dist"] = r2(np.hypot(*(point - arp)))
            axis = (pair[0] - pair[1]) if len(pair) == 2 else None
            a, cat = view_angle(arp, point, axis, play_dir)
            row["ar_angle"], row["ar_angle_cat"] = r2(a, 0), cat
            near_line = min(point[1], W - point[1]) <= 10 and A.is_far(half_side) == (point[1] < W / 2)
            row["likely_ar"] = bool(tipo == "possivel_impedimento" or near_line)
        if rp is not None:
            d = float(np.hypot(*(point - rp)))
            axis = (pair[0] - pair[1]) if len(pair) == 2 else None
            a, cat = view_angle(rp, point, axis, play_dir)
            n, frac = occlusion(rp, pair if len(pair) == 2 else [point], others)
            row.update({"ref": [r2(rp[0], 2), r2(rp[1], 2)], "dist": r2(d), "faixa": faixa(d),
                        "angle": r2(a, 0), "angle_cat": cat, "n_line": n, "blocked": r2(frac, 2),
                        "vision": vision_cat(frac)})
            if arp is not None:
                ang = angle_at(point, rp, arp)
                row["closed_angle"] = r2(ang, 0)
                row["coverage"] = "fechado" if ang >= 90 else "aberto"
        b = ball_at(tr, t)
        row["scene"] = {
            "players": [[r2(p[0], 2), r2(p[1], 2), str(tm), int(k), bool(g)]
                        for p, tm, k, g in zip(xy, team, tid, gk)],
            "ball": None if b is None else [r2(b[0], 2), r2(b[1], 2)],
            "pair": [[r2(p[0], 2), r2(p[1], 2)] for p in pair],
        }
        return row

    # falta achada pela parada coletiva vale só com um apito do áudio por perto:
    # sem ele a parada costuma ser lateral, tiro de meta ou atendimento (no cam_principal_1t, 1 de
    # 11 era falta). Sem áudio não há como filtrar e todas ficam
    audio_t = np.array(sorted(w.t for w in whistles if w.source == "apito"))
    n_coll_dropped = 0
    if collective_whistle > 0 and len(audio_t):
        kept = []
        for f in fouls:
            t = float(f["t_apito"] if f["t_apito"] != "" else f["t_falta"])
            if f["fonte"] == "parada_coletiva" and not np.any((audio_t >= t - 5.0) & (audio_t <= t + collective_whistle)):
                n_coll_dropped += 1
                continue
            kept.append(f)
        fouls = kept

    decisions = []
    taken = []  # instantes já cobertos por uma falta registrada
    for f in fouls:
        t = f["t_apito"] if f["t_apito"] != "" else f["t_falta"]
        h = half_idx(float(t))
        if h is None:
            continue
        t = float(t)
        taken += [float(v) for v in (f["t_apito"], f["t_falta"], f["t_parada"]) if v != ""]
        # de onde vem o instante da decisão: o apito, a parada coletiva (≈ apito) ou, sem
        # nenhum dos dois, o início da interrupção (contato ou parada da bola)
        t_src = ({"apito": "apito", "parada_coletiva": "parada coletiva"}.get(f["fonte"], "estimado")
                 if f["t_apito"] != "" else "estimado")
        decisions.append(decision(t, h, np.array([float(f["x"]), float(f["y"])]), f["tipo"], f["status"],
                                  f["confianca"], f["fonte"], t_src, f["equipe_sofreu"],
                                  f["track_vitima"], f["track_infrator"], f["id"]))

    # apitos do áudio seguidos de interrupção que não viraram falta registrada: o reinício diz o
    # tipo provável (bola com o goleiro / tiro de meta depois de um apito = impedimento ou falta de
    # ataque; saída de centro = gol; tiro livre = falta não confirmada)
    WHISTLE_KIND = {"tiro_de_meta": "possivel_impedimento", "bola_com_goleiro": "possivel_impedimento",
                    "tiro_livre": "falta", "penalti": "penalti", "saida_de_centro": "gol"}
    coll = [w.t for w in whistles if w.source != "apito"]
    OUT = ("fora_do_campo", "sem_reinicio", "lateral", "escanteio")
    for w in sorted((w for w in whistles if w.source == "apito"), key=lambda w: w.t):
        h = half_idx(w.t)
        if h is None or w.t - starts[h] < 5.0 or any(-3.0 <= x - w.t <= 8.0 for x in taken):
            continue  # apito de início do tempo, ou lance já registrado
        # a cobrança pode vir até `whistle_stop` s depois do apito (bola buscada, barreira); a parada
        # pode começar um pouco antes dele (a bola já parou junto ao lance)
        cand = [s for s in stops if -5.0 <= tr.time(s.i0) - w.t <= whistle_stop
                and (s.i1 - s.i0) / fe.HZ >= 1.5 and tr.time(s.i1) > w.t + 1.0]
        # como no foul_events: uma cobrança de verdade (com cobrador) vale mais que a bola fora
        live = [s for s in cand if s.restart.kind not in OUT and s.restart.kicker >= 0]
        pool = live or cand
        s = min(pool, key=lambda s: abs(tr.time(s.i0) - w.t)) if pool else None
        stopped = s is not None or any(-1.0 <= c - w.t <= 5.0 for c in coll)
        # apito final: sem cobrança depois dele não é decisão
        if not stopped or (ends[h] - w.t < 5.0 and not live):
            continue
        r = s.restart if s is not None else None
        kind = r.kind if r is not None else ""
        tipo = WHISTLE_KIND.get(kind, "interrupcao")
        b = ball_at(tr, w.t)
        if tipo == "possivel_impedimento" and b is not None:
            point = b  # o lance é onde a bola estava no apito, não onde o goleiro repõe
        elif s is not None:
            point = np.array(s.pos, float)
        elif b is not None:
            point = b
        else:
            continue
        # bola claramente fora do campo (> 3 m): saída pela lateral ou pelo fundo. Junto à linha a
        # homografia erra 1–2 m (e o reinício sai "fora do campo"), então o lance é posto na linha
        inside = -3.0 <= point[0] <= L + 3.0 and -3.0 <= point[1] <= W + 3.0
        if not inside:
            continue
        point = np.array([np.clip(point[0], 0, L), np.clip(point[1], 0, W)])
        victim = r.team if r is not None and r.team else ""
        taken.append(w.t)
        decisions.append(decision(w.t, h, point, tipo, "revisar", fe.fmt(w.score), "apito", "apito",
                                  victim))
    decisions.sort(key=lambda d: d["t"])
    for k, d in enumerate(decisions, 1):
        d["id"] = k

    # ---- lances com contato relevante e sem apito (para revisar)
    whistle_t = np.array(sorted(w.t for w in whistles))
    unmarked = []
    last_t = -1e9
    for i in range(0, tr.n, 2):
        t = tr.time(i)
        if t - last_t < 5 or half_idx(t) is None or not np.isfinite(tr.ball[i, 0]):
            continue
        q = tr.at(i)
        xy, v, team, tid = tr.p_xy[q], tr.p_v[q], tr.p_team[q], tr.p_tid[q]
        A_, B_ = np.flatnonzero(team == "A"), np.flatnonzero(team == "B")
        if not len(A_) or not len(B_):
            continue
        D = np.hypot(xy[A_, 0][:, None] - xy[B_, 0], xy[A_, 1][:, None] - xy[B_, 1])
        for a, bb in zip(*np.nonzero(D <= 1.2)):
            m = (xy[A_[a]] + xy[B_[bb]]) / 2
            if np.hypot(*(tr.ball[i] - m)) > 3:
                continue
            u = xy[B_[bb]] - xy[A_[a]]
            rel = v[A_[a]] - v[B_[bb]]
            closing = float(rel @ u / max(np.hypot(*u), 0.2)) if np.isfinite(rel).all() else 0.0
            fell = [k for k in (int(tid[A_[a]]), int(tid[B_[bb]])) if fe.has_fallen(tr, k, i)]
            if not fell and closing < 3.0:
                continue
            j = np.searchsorted(whistle_t, t - 2)
            if j < len(whistle_t) and whistle_t[j] <= t + 5:
                continue
            rp, kmh = ref.at(t)
            h = half_idx(t)
            unmarked.append({"t": round(t, 1), "half": h, "min": round((t - starts[h]) / 60, 1),
                             "clock": clock(t), "point": [r2(m[0], 2), r2(m[1], 2)],
                             "dist": r2(np.hypot(*(m - rp))) if rp is not None else None,
                             "faixa": faixa(np.hypot(*(m - rp)) if rp is not None else None),
                             "fall": bool(fell), "closing_kmh": r2(closing * 3.6),
                             "ref": None if rp is None else [r2(rp[0], 2), r2(rp[1], 2)]})
            last_t = t
            break

    # ---- bolas paradas: cobranças das faltas registradas (instante do reinício) e escanteios
    items = []
    for f in fouls:
        if f["tipo"] not in ("falta", "penalti") or f["t_reinicio"] == "":
            continue
        pos = np.array([float(f["x"]), float(f["y"])])
        if f["tipo"] == "penalti":
            pos = np.array([11.0 if pos[0] < L / 2 else L - 11.0, W / 2])
        items.append((float(f["t_reinicio"]), pos, f["equipe_sofreu"], f["tipo"]))
    for st in stops:
        r = st.restart
        if r.kind == "escanteio" and r.kicker >= 0 and (st.i1 - st.i0) / HZ >= 3:
            items.append((tr.time(r.i), np.array(st.pos, float), r.team, "escanteio"))
    setpieces = []
    for t, pos, team, what in sorted(items, key=lambda x: x[0]):
        h = half_idx(t)
        if h is None:
            continue
        x, y = pos
        ar_ = attacks_right(lefts[h], team)
        goal_right = ar_ if ar_ is not None else x > L / 2
        gx = (L - x) if goal_right else x
        if what == "escanteio":
            kind = "escanteio"
        elif what == "penalti":
            kind = "pênalti"
        elif gx <= 30:
            kind = "falta perto da área"
        elif min(y, W - y) <= 15:
            kind = "falta lateral"
        else:
            continue
        rp, _ = ref.at(t, tol=0.5)
        zone, dist = "", None
        if rp is not None:
            rgx = (L - rp[0]) if goal_right else rp[0]
            central = abs(rp[1] - W / 2) <= BOX_W
            zone = ("dentro da área" if rgx <= 16.5 and central else
                    "entrada da área" if rgx <= 30 and central else
                    "corredor lateral" if rgx <= 30 else
                    "intermediária ofensiva" if rgx <= L / 2 else "campo defensivo")
            dist = r2(np.hypot(*(rp - pos)))
        setpieces.append({"t": round(t, 1), "half": h, "min": round((t - starts[h]) / 60, 1),
                          "clock": clock(t), "kind": kind, "ball": [r2(x, 2), r2(y, 2)],
                          "ref": None if rp is None else [r2(rp[0], 2), r2(rp[1], 2)],
                          "zone": zone, "dist": dist, "team": team})

    # ---- séries por amostra do árbitro: bola, posição relativa, diagonal
    pos_team = None
    if poss is not None and len(poss):
        pt_t = poss.timestamp.to_numpy()
        pt_v = poss.possession_team.fillna("").astype(str).to_numpy()
        pos_team = (pt_t, pt_v)
    trans = transitions(poss) if poss is not None else []

    halves_out = []
    for h, k in enumerate(ks):
        A = asts[h]
        da, db = A.diagonal()
        v = k[k.valid]
        T, X, Y = v.t.to_numpy(), v.x.to_numpy(), v.y.to_numpy()
        bins = np.clip(np.round((T - tr.t0) * HZ).astype(int), 0, tr.n - 1)
        B = tr.ball[bins]
        okb = np.isfinite(B[:, 0]) & ~tr.aerial[bins]
        dball = np.where(okb, np.hypot(X - B[:, 0], Y - B[:, 1]), np.nan)
        rel = np.full(len(T), "", object)
        if pos_team is not None:
            j = np.clip(np.searchsorted(pos_team[0], T), 0, len(pos_team[0]) - 1)
            team_now = pos_team[1][j]
            for side, team in (("A", "A"), ("B", "B")):
                ar_ = attacks_right(lefts[h], team)
                if ar_ is None:
                    continue
                m = okb & (team_now == team)
                ahead = (X - B[:, 0]) * (1 if ar_ else -1)
                rel[m & (ahead > lead_margin)] = "frente"
                rel[m & (ahead < -lead_margin)] = "atras"
                rel[m & (np.abs(ahead) <= lead_margin)] = "lado"
        ddiag = np.array([dist_to_line(np.array([x, y]), da, db) for x, y in zip(X, Y)]) if len(X) else np.zeros(0)
        indiag = ddiag <= diag_width
        mins = (T - starts[h]) / 60

        def block_stats(m):
            n_rel = int((rel[m] != "").sum())
            return {
                "ball_dist": r2(np.nanmean(dball[m])) if np.isfinite(dball[m]).any() else None,
                "rel": {c: r2(100 * (rel[m] == c).sum() / n_rel, 0) if n_rel else None
                        for c in ("frente", "lado", "atras")},
                "diag_in": r2(100 * indiag[m].mean(), 0) if m.any() else None,
            }

        # atraso nas transições
        tl = []
        for t0 in trans:
            if not starts[h] <= t0 <= ends[h] - 5:
                continue
            row = {"t": round(t0, 1), "min": round((t0 - starts[h]) / 60, 1), "clock": clock(t0)}
            for dt in (3, 5):
                rp, _ = ref.at(t0 + dt)
                b = ball_at(tr, t0 + dt)
                row[f"d{dt}"] = r2(np.hypot(*(rp - b))) if rp is not None and b is not None else None
            tl.append(row)

        # área de cobertura (células de 2 m com 90% / 50% do tempo)
        area = {}
        if len(X):
            H, _, _ = np.histogram2d(np.clip(X, 0, L - 1e-6), np.clip(Y, 0, W - 1e-6),
                                     bins=[int(L / 2), int(W / 2)], range=[[0, L], [0, W]])
            c = np.sort(H.ravel())[::-1]
            cs = np.cumsum(c) / c.sum()
            for q in (50, 90):
                area[f"a{q}"] = int((np.searchsorted(cs, q / 100) + 1) * 4)

        # alinhamento do assistente no impedimento
        align = []
        if team_events is not None and Path(team_events).exists():
            te = pd.read_csv(team_events)
            tcol = next((c for c in ("timestamp", "t") if c in te.columns), None)
            ecol = next((c for c in ("evento", "event") if c in te.columns), None)
            qcol = next((c for c in ("equipe", "team") if c in te.columns), None)
            if tcol and ecol:
                te = te[te[ecol].astype(str).str.contains("impedimento") & te[tcol].between(starts[h], ends[h])]
                for _, e in te.iterrows():
                    t0 = float(e[tcol])
                    att = str(e[qcol]) if qcol else ""
                    ar_ = attacks_right(lefts[h], att)
                    if ar_ is None:
                        continue
                    half_side = "right" if ar_ else "left"
                    o = A.observed(t0, A.is_far(half_side), tol=0.3)
                    line = A.line_x(t0, half_side)
                    if o is None or not np.isfinite(line):
                        continue
                    align.append({"t": round(t0, 1), "min": round((t0 - starts[h]) / 60, 1),
                                  "clock": clock(t0), "ar_x": r2(o[0], 2), "line_x": r2(line, 2),
                                  "delta": r2(abs(o[0] - line), 2)})

        # blocos de 15 min
        dur_min = (ends[h] - starts[h]) / 60
        edges = [0, 15, 30, 45]
        blocks = []
        for b0 in edges:
            b1 = edges[edges.index(b0) + 1] if b0 != 45 else max(dur_min, 45)
            if b0 >= dur_min:
                break
            m = (mins >= b0) & (mins < b1 if b0 != 45 else True)
            kb = k[(k.t - starts[h] >= b0 * 60) & ((k.t - starts[h] < b1 * 60) if b0 != 45 else True)]
            vis = float(kb.valid.sum() / HZ)
            kmh = kb.v.to_numpy() * 3.6
            step = kb.step.to_numpy()
            dec = [d for d in decisions if d["half"] == h and b0 <= d["min"] < (b1 if b0 != 45 else 1e9)]
            dd = [d["dist"] for d in dec if d["dist"] is not None]
            blocks.append({
                "label": f"{b0}–{b1:.0f}" if b0 != 45 else "45+",
                "visible_min": r2(vis / 60), "coverage": r2(vis / max(1, (min(b1, dur_min) - b0) * 60), 2),
                "distance": r2(step.sum(), 0), "mpm": r2(step.sum() / vis * 60, 0) if vis else None,
                "hi": r2(step[kmh >= 20].sum(), 0), "v_max": r2(np.nanmax(kmh)) if kb.valid.any() else None,
                **block_stats(m),
                "decisions": len(dec), "dec_dist": r2(np.mean(dd)) if dd else None,
                "trans_d5": r2(np.mean([x["d5"] for x in tl if x["d5"] is not None
                                        and b0 <= x["min"] < (b1 if b0 != 45 else 1e9)]))
                if any(x["d5"] is not None and b0 <= x["min"] < (b1 if b0 != 45 else 1e9) for x in tl) else None,
            })

        all_m = np.ones(len(T), bool)
        halves_out.append({
            **block_stats(all_m), "area": area, "blocks": blocks, "transitions": tl,
            "trans_d3": r2(np.mean([x["d3"] for x in tl if x["d3"] is not None])) if any(x["d3"] is not None for x in tl) else None,
            "trans_d5": r2(np.mean([x["d5"] for x in tl if x["d5"] is not None])) if any(x["d5"] is not None for x in tl) else None,
            "ar_setup": {"far_left": A.setup.far_left, "source": A.setup.source,
                         "n_far": A.setup.n_far, "n_near": A.setup.n_near},
            "diagonal": [[float(da[0]), float(da[1])], [float(db[0]), float(db[1])]],
            "left_team": lefts[h], "align": align,
        })

    return {"decisions": decisions, "unmarked": unmarked, "setpieces": setpieces,
            "halves": halves_out, "params": {"diag_width": diag_width, "lead_margin": lead_margin,
                       "collective_whistle": collective_whistle, "collective_dropped": n_coll_dropped,
                                             "body_r": BODY_R}}
