"""
Indicadores coletivos (por equipe) calculados em tempo real a partir das posições no campo.

Recebe, quadro a quadro, as posições em metros já filtradas pelo PitchSpeedFilter
(`FrameRecord` do detect_soccer.py) e calcula:

  * forma da equipe: centroide, comprimento, largura, área do convex hull, stretch index;
  * linhas: altura e alinhamento da linha defensiva, distância entre linhas, formação,
    linha de impedimento e adversários além dela;
  * sincronização: entre as equipes (velocidade dos centroides) e dentro de cada equipe;
  * controle de espaço: Voronoi e pitch control (modelo simplificado de Spearman),
    restritos à parte do campo que a câmera mostra;
  * espaço livre, pressão sobre o portador da bola e superioridade numérica perto da bola;
  * eventos: passes (progressivos, linhas superadas, impedimento), perdas, recuperações,
    PPDA, reação após a perda, contra-ataques, linha defensiva desalinhada.

Coordenadas: x = comprimento (0..105), y = largura (0..68), como no detect_soccer.py.
O "sentido de ataque" de cada equipe é estimado automaticamente (ou fixado em
MetricsConfig.attack_a); várias medidas usam x_att = distância a partir do próprio gol.

Limitação importante: só entram os atletas que a câmera mostra. Comprimento, área,
formação e linha de impedimento descrevem a parte visível de cada equipe.
"""
from __future__ import annotations

import math
from collections import Counter, deque
from dataclasses import dataclass

import cv2
import numpy as np

PITCH_L, PITCH_W = 105.0, 68.0
SHORT = ("A", "B")
NAN = float("nan")
THIRDS = ("defensivo", "medio", "ofensivo")
CORRIDORS = ("esquerda", "centro", "direita")


@dataclass
class MetricsConfig:
    attack_a: str = "auto"          # sentido de ataque da equipe A: auto, right (x crescente), left
    grid: float = 1.0               # lado (m) da célula da grade de Voronoi / pitch control
    pressure_radius: float = 5.0    # raio (m) em volta do portador da bola para contar marcadores
    local_radius: float = 15.0      # raio (m) em volta da bola para a superioridade numérica
    free_dist: float = 5.0          # jogador livre: adversário mais próximo além disso (m)
    line_std_alert: float = 3.0     # desvio-padrão (m) da linha defensiva que dispara o alerta
    alert_min_time: float = 1.0     # segundos que uma condição de alerta precisa durar
    sync_window: float = 10.0       # janela (s) da sincronização
    sync_every: float = 1.0         # recalcula a sincronização a cada N segundos
    sync_step: float = 0.5          # intervalo (s) entre amostras usadas nas velocidades da sincronização
    touch_samples: int = 2          # quadros analisados seguidos com a bola para confirmar um toque
    pass_max_gap: float = 6.0       # tempo máx. (s) entre dois toques para ligar um ao outro
    same_player_dist: float = 2.0   # toques da mesma equipe mais próximos que isso = troca de id
    progressive_dist: float = 10.0  # avanço mínimo (m) para o passe ser progressivo
    ppda_zone: float = 0.6          # PPDA: passes do adversário nos seus 60% defensivos do campo
    reaction_window: float = 5.0    # janela (s) da reação após a perda
    press_dist: float = 3.0         # distância (m) ao portador que conta como "chegou para pressionar"
    counter_dist: float = 20.0      # avanço (m) da bola após a recuperação para ser contra-ataque
    counter_time: float = 10.0      # ... dentro deste tempo (s)
    pc_reaction: float = 0.7        # pitch control: tempo de reação (s)
    pc_vmax: float = 5.0            # pitch control: velocidade máxima (m/s)
    pc_sigma: float = 0.45          # pitch control: incerteza do tempo de chegada (s)
    vel_window: float = 0.4         # janela (s) para estimar a velocidade de cada atleta
    pitch_margin: float = 3.0       # posições além disso fora do campo são ignoradas (m)


TEAM_KEYS = [
    "n", "centroid_x", "centroid_y", "length", "width", "hull_area", "stretch",
    "def_line", "last_defender", "def_line_std", "line_gap_dm", "line_gap_ma", "formation",
    "offside_line_x", "opp_offside", "voronoi_pct", "pitch_control_pct",
    "free_space", "free_players", "press_n", "press_dist", "press_closing", "local_n", "sync",
]
METRIC_FIELDS = ["frame", "timestamp", "attack_A", "view_area", "ball_x", "ball_y",
                 "possession_team", "holder_team", "sync_AB_x", "sync_AB_y",
                 *[f"{t}_{k}" for t in SHORT for k in TEAM_KEYS]]
EVENT_FIELDS = ["frame", "timestamp", "event", "team", "x", "y", "x_end", "y_end", "value", "details"]
# médias por equipe no resumo
MEAN_KEYS = ["n", "length", "width", "hull_area", "stretch", "def_line", "def_line_std",
             "line_gap_dm", "line_gap_ma", "voronoi_pct", "pitch_control_pct", "free_space",
             "free_players", "press_n", "press_dist", "local_n", "sync"]


# --------------------------------------------------------------------------- #
# Funções auxiliares
# --------------------------------------------------------------------------- #
def split_lines(x: np.ndarray) -> list[np.ndarray] | None:
    """Divide as posições x (no sentido de ataque) dos jogadores de linha em 3 linhas
    (defesa, meio, ataque), cortando nas 2 maiores folgas. Precisa de 6 jogadores."""
    if len(x) < 6:
        return None
    xs = np.sort(np.asarray(x, float))
    cuts = np.sort(np.argsort(np.diff(xs))[-2:]) + 1
    return np.split(xs, cuts)


def hull_of(P: np.ndarray) -> tuple[np.ndarray | None, float]:
    if len(P) < 3:
        return None, NAN
    h = cv2.convexHull(P.astype(np.float32).reshape(-1, 1, 2))
    return h.reshape(-1, 2), float(cv2.contourArea(h))


def corr(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 5:
        return NAN
    sa, sb = a.std(), b.std()
    if sa < 1e-6 or sb < 1e-6:
        return NAN
    return float(np.mean((a - a.mean()) * (b - b.mean())) / (sa * sb))


def fnum(v, nd: int = 2):
    """Número arredondado para o CSV; vazio para NaN/None."""
    if v is None:
        return ""
    if isinstance(v, (int, np.integer)):
        return int(v)
    v = float(v)
    return round(v, nd) if math.isfinite(v) else ""


class _Alert:
    """Dispara uma vez quando a condição dura `min_time` segundos; rearma quando ela some."""

    def __init__(self, min_time: float):
        self.min_time, self.since, self.fired = min_time, None, False

    def update(self, cond: bool, t: float) -> bool:
        if not cond:
            self.since, self.fired = None, False
            return False
        if self.since is None:
            self.since = t
        if not self.fired and t - self.since >= self.min_time - 1e-9:
            self.fired = True
            return True
        return False


def _new_stats() -> dict:
    return {
        "passes": 0, "progressive_passes": 0, "pass_length_sum": 0.0, "lines_broken_sum": 0,
        "opp_surpassed_sum": 0, "offside_passes": 0, "losses": 0, "recoveries": 0,
        "losses_by_third": [0, 0, 0], "recoveries_by_third": [0, 0, 0],
        "ppda_opp_passes": 0, "ppda_def_actions": 0, "counters": 0,
        "line_alerts": 0, "superiority": 0,
        "reaction_press": [], "reaction_compaction": [], "reaction_regain": 0, "reaction_n": 0,
        "zone_seconds": np.zeros((6, 3)), "formations": Counter(),
    }


# --------------------------------------------------------------------------- #
# Indicadores
# --------------------------------------------------------------------------- #
class TeamMetrics:
    def __init__(self, cfg: MetricsConfig, names: list[str], frame_size: tuple[int, int]):
        self.cfg = cfg
        self.names = names
        self.fw, self.fh = frame_size
        g = cfg.grid
        gx, gy = np.meshgrid(np.arange(g / 2, PITCH_L, g), np.arange(g / 2, PITCH_W, g))
        self.grid = np.stack([gx.ravel(), gy.ravel()], 1).astype(np.float64)
        self.cell = g * g
        self.pc_scale = math.sqrt(3) * cfg.pc_sigma / math.pi
        self.dir_ema, self.dir_t = 0.0, None
        self.hist: dict[int, deque] = {}            # track -> (t, pos) recentes
        self.snaps: deque = deque()                 # retratos dos quadros, para consultar nos passes
        self.sync_buf: deque = deque()
        self.sync = {"sync_AB_x": NAN, "sync_AB_y": NAN, "A_sync": NAN, "B_sync": NAN}
        self.sync_t = -math.inf
        self.prev_t: float | None = None
        self.prev_press: dict[int, tuple[int, float, float]] = {}
        self.cand: dict | None = None               # toque ainda não confirmado
        self.own: dict | None = None                # último jogador com toque confirmado
        self.reactions: list[dict] = []
        self.counters: list[dict] = []
        self.alerts = {(k, t): _Alert(cfg.alert_min_time) for k in ("line", "sup") for t in (0, 1)}
        self.events: list[dict] = []
        self.stats = [_new_stats(), _new_stats()]
        self.acc = [{k: [0.0, 0] for k in MEAN_KEYS} for _ in (0, 1)]
        self.sync_acc = {k: [0.0, 0] for k in self.sync}
        self.cur_area = [NAN, NAN]
        self.frames = 0

    # ------------------------------------------------------------ direção
    def attack_sign(self, team: int) -> int:
        """+1 se a equipe ataca no sentido de x crescente (gol da direita), -1 se não."""
        a = self.cfg.attack_a
        sa = 1 if a == "right" else -1 if a == "left" else (1 if self.dir_ema >= 0 else -1)
        return sa if team == 0 else -sa

    def att(self, P: np.ndarray, team: int) -> np.ndarray:
        """Converte posições absolutas para o referencial de ataque da equipe
        (x_att = distância a partir do próprio gol, y_att da esquerda para a direita)."""
        P = np.asarray(P, float)
        return P if self.attack_sign(team) > 0 else np.array([PITCH_L, PITCH_W]) - P

    def att_x(self, x: float, team: int) -> float:
        return x if self.attack_sign(team) > 0 else PITCH_L - x

    def _update_direction(self, t: float, cent: list, gk: list) -> None:
        """Evidência de que A ataca para a direita: centroide de A à esquerda do de B e
        goleiro de A perto do gol da esquerda (o de B perto do da direita). Média móvel de 60 s."""
        ev, w = 0.0, 0.0
        if cent[0] is not None and cent[1] is not None:
            ev += cent[1][0] - cent[0][0]
            w += 1
        for team, xs in enumerate(gk):
            for x in xs:
                ev += 2.0 * (PITCH_L / 2 - x) * (1 if team == 0 else -1)
                w += 1
        if w == 0:
            return
        dt = 0.0 if self.dir_t is None else max(0.0, t - self.dir_t)
        self.dir_t = t
        a = 1.0 if self.dir_ema == 0 else 1 - math.exp(-dt / 60.0)
        self.dir_ema += a * (ev / w - self.dir_ema)

    # ------------------------------------------------------------ apoio
    def _visible(self, H: np.ndarray | None) -> np.ndarray:
        """Células da grade que aparecem no quadro (projeção inversa da homografia)."""
        if H is None:
            return np.ones(len(self.grid), bool)
        try:
            Hi = np.linalg.inv(H)
        except np.linalg.LinAlgError:
            return np.ones(len(self.grid), bool)
        hom = np.c_[self.grid, np.ones(len(self.grid))] @ Hi.T
        # sinal de w para pontos à frente da câmera: o do centro da imagem projetado no campo
        c = H @ np.array([self.fw / 2, self.fh / 2, 1.0])
        sgn = np.sign((Hi @ (c / c[2]))[2]) or 1.0
        w = hom[:, 2] * sgn
        ok = w > 1e-9
        u = np.where(ok, hom[:, 0] * sgn / np.where(ok, w, 1), -1)
        v = np.where(ok, hom[:, 1] * sgn / np.where(ok, w, 1), -1)
        return ok & (u >= 0) & (u < self.fw) & (v >= 0) & (v < self.fh)

    def _velocity(self, tid: int, t: float) -> np.ndarray:
        h = self.hist.get(tid)
        if not h or len(h) < 2:
            return np.zeros(2)
        t1, p1 = h[-1]
        for t0, p0 in h:
            if t1 - t0 <= self.cfg.vel_window + 1e-9:
                break
        if t1 - t0 < 1e-6:
            return np.zeros(2)
        v = (p1 - p0) / (t1 - t0)
        s = float(np.linalg.norm(v))
        return v * (12.0 / s) if s > 12.0 else v

    def _pos_at(self, tid: int, t: float) -> np.ndarray | None:
        h = self.hist.get(tid)
        if not h:
            return None
        best = min(h, key=lambda e: abs(e[0] - t))
        return best[1] if abs(best[0] - t) <= 0.5 else None

    def _snap_at(self, t: float) -> dict | None:
        if not self.snaps:
            return None
        best = min(self.snaps, key=lambda s: abs(s["t"] - t))
        return best if abs(best["t"] - t) <= 0.5 else None

    def _event(self, rec_idx: int, t: float, kind: str, team: int, p=None, q=None,
               value=None, details: str = "") -> None:
        self.events.append({
            "frame": rec_idx, "timestamp": round(t, 3), "event": kind,
            "team": SHORT[team] if team >= 0 else "",
            "x": fnum(p[0]) if p is not None else "", "y": fnum(p[1]) if p is not None else "",
            "x_end": fnum(q[0]) if q is not None else "", "y_end": fnum(q[1]) if q is not None else "",
            "value": fnum(value), "details": details,
        })

    def pop_events(self) -> list[dict]:
        ev, self.events = self.events, []
        return ev

    def _third(self, p: np.ndarray, team: int) -> int:
        return int(min(2, max(0, self.att(p, team)[0] // (PITCH_L / 3))))

    # ------------------------------------------------------------ quadro
    def update(self, rec, poss_team: int = -1) -> dict:
        """Calcula os indicadores de um quadro já com as posições definitivas.

        Devolve a linha do CSV (com chaves privadas "_..." para o desenho) e guarda em rec.metrics.
        """
        cfg = self.cfg
        t = float(rec.ts)
        dt = 0.0 if self.prev_t is None else max(0.0, t - self.prev_t)
        self.prev_t = t
        row: dict = {"frame": rec.idx, "timestamp": round(t, 3)}
        rec.metrics = row
        if rec.pts is None:
            return row
        self.frames += 1

        cls = [self.names[int(c)] if 0 <= int(c) < len(self.names) else "" for c in rec.det.class_id]
        is_player = np.array([c == "player" for c in cls], bool)
        is_gk = np.array([c == "goalkeeper" for c in cls], bool)
        is_ball = np.array([c == "ball" for c in cls], bool)
        pts = np.asarray(rec.pts, float).reshape(-1, 2)
        m = cfg.pitch_margin
        inside = np.isfinite(pts).all(1) & (pts[:, 0] >= -m) & (pts[:, 0] <= PITCH_L + m) \
            & (pts[:, 1] >= -m) & (pts[:, 1] <= PITCH_W + m)
        teams = np.asarray(rec.teams, int)
        on = [inside & (teams == T) & (is_player | is_gk) for T in (0, 1)]
        out = [on[T] & is_player for T in (0, 1)]
        gk = [on[T] & is_gk for T in (0, 1)]
        tracks = np.asarray(rec.track, int)

        # histórico por atleta (velocidade, posição no momento do passe)
        for k in np.flatnonzero(on[0] | on[1]):
            tid = int(tracks[k])
            if tid < 0:
                continue
            h = self.hist.setdefault(tid, deque())
            h.append((t, pts[k].copy()))
            while h and t - h[0][0] > 3.0:
                h.popleft()
        for tid in [k for k, h in self.hist.items() if t - h[-1][0] > 3.0]:
            del self.hist[tid]

        cent = [pts[out[T]].mean(0) if out[T].any() else None for T in (0, 1)]
        self._update_direction(t, cent, [list(pts[gk[T], 0]) for T in (0, 1)])
        row["attack_A"] = "direita" if self.attack_sign(0) > 0 else "esquerda"

        # bola: pés do portador, senão a detecção da bola
        holder = rec.holder if rec.holder is not None and inside[rec.holder] \
            and teams[rec.holder] >= 0 else None
        holder_team = int(teams[holder]) if holder is not None else -1
        ball = pts[holder] if holder is not None else None
        if ball is None:
            bi = np.flatnonzero(is_ball & inside)
            if len(bi):
                ball = pts[bi[0]]
        row.update(ball_x=fnum(ball[0]) if ball is not None else "",
                   ball_y=fnum(ball[1]) if ball is not None else "",
                   possession_team=SHORT[poss_team] if poss_team >= 0 else "",
                   holder_team=SHORT[holder_team] if holder_team >= 0 else "")

        team_vals = [dict.fromkeys(TEAM_KEYS, NAN) for _ in (0, 1)]
        hulls: list = [None, None]
        offside_abs = [NAN, NAN]
        for T in (0, 1):
            v = team_vals[T]
            v["formation"] = ""
            P = pts[out[T]]
            Pa = self.att(P, T)
            v["n"] = int(on[T].sum())
            if len(P):
                v["centroid_x"], v["centroid_y"] = P.mean(0)
                v["last_defender"] = Pa[:, 0].min()
                v["def_line"] = v["last_defender"]
            if len(P) >= 2:
                v["length"] = np.ptp(Pa[:, 0])
                v["width"] = np.ptp(Pa[:, 1])
                v["stretch"] = float(np.linalg.norm(P - P.mean(0), axis=1).mean())
            hulls[T], v["hull_area"] = hull_of(P)
            lines = split_lines(Pa[:, 0])
            if lines:
                v["def_line"] = lines[0].mean()
                v["def_line_std"] = lines[0].std() if len(lines[0]) >= 3 else NAN
                v["line_gap_dm"] = lines[1].mean() - lines[0].mean()
                v["line_gap_ma"] = lines[2].mean() - lines[1].mean()
                v["formation"] = "-".join(str(len(g)) for g in lines)
                self.stats[T]["formations"][v["formation"]] += 1
            # linha de impedimento que esta equipe impõe: penúltimo atleta (com o goleiro);
            # sem goleiro visível, supõe o goleiro na linha do gol
            xs = sorted(self.att(pts[on[T]], T)[:, 0]) if on[T].any() else []
            if not gk[T].any():
                xs = [0.0] + xs
            if len(xs) >= 2:
                line = min(xs[1], PITCH_L / 2)
                if ball is not None:
                    line = min(line, self.att(ball, T)[0])
                offside_abs[T] = self.att_x(line, T)
                O = 1 - T
                xo = self.att(pts[out[O]], T)[:, 0]
                v["opp_offside"] = int((xo < line - 1e-6).sum())
                v["offside_line_x"] = offside_abs[T]
            self.cur_area[T] = v["hull_area"]

        # controle de espaço na parte visível do campo
        mask = self._visible(rec.H)
        G = self.grid[mask]
        row["view_area"] = fnum(mask.sum() * self.cell, 0)
        P_all = [pts[on[T]] for T in (0, 1)]
        if len(G) and len(P_all[0]) and len(P_all[1]):
            dmin, tmin = [], []
            for T in (0, 1):
                P = P_all[T]
                dmin.append(np.linalg.norm(G[:, None, :] - P[None], axis=2).min(1))
                vel = np.array([self._velocity(int(tracks[k]), t) if tracks[k] >= 0 else np.zeros(2)
                                for k in np.flatnonzero(on[T])])
                start = P + vel * cfg.pc_reaction
                tti = cfg.pc_reaction + np.linalg.norm(G[:, None, :] - start[None], axis=2) / cfg.pc_vmax
                tmin.append(tti.min(1))
            vor = float(np.mean(dmin[0] < dmin[1])) * 100
            pc = float(np.mean(1 / (1 + np.exp(-(tmin[1] - tmin[0]) / self.pc_scale)))) * 100
            team_vals[0]["voronoi_pct"], team_vals[1]["voronoi_pct"] = vor, 100 - vor
            team_vals[0]["pitch_control_pct"], team_vals[1]["pitch_control_pct"] = pc, 100 - pc

        # espaço livre: distância de cada atleta ao adversário mais próximo
        if len(P_all[0]) and len(P_all[1]):
            d = np.linalg.norm(P_all[0][:, None] - P_all[1][None], axis=2)
            for T, near in ((0, d.min(1)), (1, d.min(0))):
                team_vals[T]["free_space"] = float(near.mean())
                team_vals[T]["free_players"] = int((near > cfg.free_dist).sum())

        # pressão sobre o portador da bola (exercida pela equipe sem a bola)
        if holder is not None:
            O = 1 - holder_team
            if len(P_all[O]):
                d = np.linalg.norm(P_all[O] - pts[holder], axis=1)
                dm = float(d.min())
                v = team_vals[O]
                v["press_n"] = int((d <= cfg.pressure_radius).sum())
                v["press_dist"] = dm
                htid = int(tracks[holder])
                prev = self.prev_press.get(O)
                if prev and prev[0] == htid and htid >= 0 and t - prev[2] > 1e-6:
                    v["press_closing"] = (prev[1] - dm) / (t - prev[2])
                self.prev_press[O] = (htid, dm, t)
            self.prev_press.pop(holder_team, None)
        else:
            self.prev_press.clear()

        # superioridade numérica perto da bola
        attacking = holder_team if holder_team >= 0 else poss_team
        for T in (0, 1):
            if ball is not None:
                team_vals[T]["local_n"] = int((np.linalg.norm(P_all[T] - ball, axis=1)
                                               <= cfg.local_radius).sum()) if len(P_all[T]) else 0
        for T in (0, 1):
            cond = False
            if ball is not None and attacking == T:
                na, nd = team_vals[T]["local_n"], team_vals[1 - T]["local_n"]
                cond = na >= 2 and na > nd
            if self.alerts[("sup", T)].update(cond, t):
                self.stats[T]["superiority"] += 1
                self._event(rec.idx, t, "superioridade_numerica", T, ball,
                            value=team_vals[T]["local_n"] - team_vals[1 - T]["local_n"],
                            details=f"{team_vals[T]['local_n']}x{team_vals[1 - T]['local_n']}"
                                    f" em {cfg.local_radius:g} m")

        # linha defensiva desalinhada (só para a equipe sem a bola)
        for T in (0, 1):
            std = team_vals[T]["def_line_std"]
            cond = attacking == 1 - T and math.isfinite(std) and std > cfg.line_std_alert
            if self.alerts[("line", T)].update(cond, t):
                self.stats[T]["line_alerts"] += 1
                self._event(rec.idx, t, "linha_desalinhada", T,
                            value=std, details=f"desvio {std:.1f} m na linha defensiva")

        # posse por zona (18 zonas: 6 faixas no sentido de ataque x 3 corredores)
        if poss_team >= 0 and ball is not None and dt > 0:
            xa, ya = self.att(ball, poss_team)
            band = int(min(5, max(0, xa // (PITCH_L / 6))))
            corr_i = int(min(2, max(0, ya // (PITCH_W / 3))))
            self.stats[poss_team]["zone_seconds"][band, corr_i] += dt

        # retrato do quadro para os passes
        self.snaps.append({"t": t, "out": [pts[out[T]].copy() for T in (0, 1)],
                           "offside": list(offside_abs)})
        while self.snaps and t - self.snaps[0]["t"] > self.cfg.pass_max_gap + 2:
            self.snaps.popleft()

        # toques, passes, perdas e recuperações
        if holder is not None and tracks[holder] >= 0:
            self._touch(rec.idx, t, int(tracks[holder]), holder_team, pts[holder].copy())
        self._update_reactions(rec.idx, t, holder, holder_team, ball, pts, on)
        self._update_counters(rec.idx, t, ball)

        # sincronização
        self.sync_buf.append((t, cent, {int(tracks[k]): (T, pts[k].copy()) for T in (0, 1)
                                        for k in np.flatnonzero(out[T]) if tracks[k] >= 0}))
        while self.sync_buf and t - self.sync_buf[0][0] > cfg.sync_window:
            self.sync_buf.popleft()
        if t - self.sync_t >= cfg.sync_every:
            self.sync_t = t
            self._compute_sync()
        team_vals[0]["sync"], team_vals[1]["sync"] = self.sync["A_sync"], self.sync["B_sync"]
        row["sync_AB_x"], row["sync_AB_y"] = fnum(self.sync["sync_AB_x"]), fnum(self.sync["sync_AB_y"])
        for k, val in self.sync.items():
            if math.isfinite(val):
                self.sync_acc[k][0] += val
                self.sync_acc[k][1] += 1

        for T in (0, 1):
            for k, val in team_vals[T].items():
                row[f"{SHORT[T]}_{k}"] = val if isinstance(val, str) else fnum(val)
                if k in self.acc[T] and not isinstance(val, str) and math.isfinite(float(val)):
                    self.acc[T][k][0] += float(val)
                    self.acc[T][k][1] += 1

        # dados para o desenho (não vão para o CSV)
        row["_hull"] = hulls
        row["_centroid"] = cent
        row["_offside"] = offside_abs
        row["_defending"] = 1 - attacking if attacking >= 0 else -1
        row["_vals"] = team_vals
        return row

    # ------------------------------------------------------------ eventos
    def _touch(self, idx: int, t: float, tid: int, team: int, pos: np.ndarray) -> None:
        if self.own is not None and tid == self.own["tid"]:
            self.own.update(t=t, pos=pos)
            self.cand = None
            return
        if self.cand is not None and self.cand["tid"] == tid:
            self.cand["n"] += 1
            self.cand["t"], self.cand["pos"] = t, pos
        else:
            self.cand = {"tid": tid, "team": team, "n": 1, "t0": t, "pos0": pos, "t": t, "pos": pos}
        if self.cand["n"] < self.cfg.touch_samples:
            return
        new, old = self.cand, self.own
        self.cand = None
        self.own = {"tid": new["tid"], "team": new["team"], "t0": new["t0"], "pos0": new["pos0"],
                    "t": new["t"], "pos": new["pos"]}
        if old is None or new["t0"] - old["t"] > self.cfg.pass_max_gap:
            return
        if new["team"] == old["team"]:
            if np.linalg.norm(new["pos0"] - old["pos"]) < self.cfg.same_player_dist:
                return  # o mesmo jogador trocou de id
            self._pass(idx, old, new)
        else:
            self._turnover(idx, old, new)

    def _pass(self, idx: int, old: dict, new: dict) -> None:
        cfg = self.cfg
        T, O = old["team"], 1 - old["team"]
        st = self.stats[T]
        a, b = self.att(old["pos"], T), self.att(new["pos0"], T)
        length = float(np.linalg.norm(b - a))
        fwd = float(b[0] - a[0])
        progressive = fwd >= cfg.progressive_dist
        lines_broken = surpassed = 0
        offside = False
        snap = self._snap_at(old["t"])
        if snap is not None:
            xo = self.att(snap["out"][O], T)[:, 0] if len(snap["out"][O]) else np.zeros(0)
            if fwd > 0 and len(xo):
                surpassed = int(((xo > a[0]) & (xo < b[0])).sum())
                # linhas do adversário no referencial dele; a defesa dele fica no meu ataque
                lines = split_lines(PITCH_L - xo)
                if lines:
                    means = [PITCH_L - g.mean() for g in lines]
                    lines_broken = int(sum(a[0] < mm < b[0] for mm in means))
            recv = self._pos_at(new["tid"], old["t"])
            if recv is not None and math.isfinite(snap["offside"][O]):
                offside = self.att(recv, T)[0] > self.att_x(snap["offside"][O], T) + 1e-6
        progressive, offside = bool(progressive), bool(offside)
        st["passes"] += 1
        st["pass_length_sum"] += length
        st["progressive_passes"] += int(progressive)
        st["lines_broken_sum"] += int(lines_broken)
        st["opp_surpassed_sum"] += int(surpassed)
        st["offside_passes"] += int(offside)
        if a[0] < cfg.ppda_zone * PITCH_L:
            self.stats[O]["ppda_opp_passes"] += 1
        tags = [f"avanco {fwd:.1f} m", f"linhas superadas {lines_broken}",
                f"adversarios superados {surpassed}"]
        if progressive:
            tags.insert(0, "progressivo")
        if offside:
            tags.insert(0, "receptor em impedimento")
            self._event(idx, old["t"], "impedimento_no_passe", T, old["pos"], new["pos0"])
        self._event(idx, old["t"], "passe", T, old["pos"], new["pos0"], length, "; ".join(tags))

    def _turnover(self, idx: int, old: dict, new: dict) -> None:
        cfg = self.cfg
        T, R = old["team"], new["team"]
        self.stats[T]["losses"] += 1
        self.stats[T]["losses_by_third"][self._third(old["pos"], T)] += 1
        self.stats[R]["recoveries"] += 1
        third = self._third(new["pos0"], R)
        self.stats[R]["recoveries_by_third"][third] += 1
        if self.att(new["pos0"], R)[0] >= (1 - cfg.ppda_zone) * PITCH_L:
            self.stats[R]["ppda_def_actions"] += 1
        self._event(idx, old["t"], "perda", T, old["pos"], new["pos0"],
                    details=f"terco {THIRDS[self._third(old['pos'], T)]}")
        self._event(idx, new["t0"], "recuperacao", R, new["pos0"], details=f"terco {THIRDS[third]}")
        self.reactions.append({"team": T, "t0": new["t0"], "area0": self.cur_area[T], "press": None})
        self.counters.append({"team": R, "t0": new["t0"], "x0": self.att(new["pos0"], R)[0],
                              "pos0": new["pos0"]})

    def _update_reactions(self, idx, t, holder, holder_team, ball, pts, on, force=False) -> None:
        cfg = self.cfg
        keep = []
        for r in self.reactions:
            T, el = r["team"], t - r["t0"]
            regained = self.own is not None and self.own["team"] == T and self.own["t0"] > r["t0"]
            carrier = pts[holder] if holder is not None and holder_team != T else ball
            if r["press"] is None and carrier is not None and on[T].any():
                if float(np.linalg.norm(pts[on[T]] - carrier, axis=1).min()) <= cfg.press_dist:
                    r["press"] = el
            if not force and not regained and el < cfg.reaction_window:
                keep.append(r)
                continue
            st = self.stats[T]
            st["reaction_n"] += 1
            st["reaction_regain"] += int(regained)
            if r["press"] is not None:
                st["reaction_press"].append(r["press"])
            comp = self.cur_area[T] / r["area0"] if r["area0"] and math.isfinite(r["area0"]) \
                and math.isfinite(self.cur_area[T]) else NAN
            if math.isfinite(comp):
                st["reaction_compaction"].append(comp)
            parts = ["chegou ao portador em " + (f"{r['press']:.1f} s" if r["press"] is not None
                                                 else f"mais de {cfg.reaction_window:g} s")]
            if math.isfinite(comp):
                parts.append(f"area do bloco x{comp:.2f}")
            if regained:
                parts.append(f"recuperou em {el:.1f} s")
            self._event(idx, t, "reacao_pos_perda", T, value=r["press"], details="; ".join(parts))
        self.reactions = keep

    def _update_counters(self, idx, t, ball) -> None:
        cfg = self.cfg
        keep = []
        for c in self.counters:
            T = c["team"]
            if self.own is None or self.own["team"] != T or t - c["t0"] > cfg.counter_time:
                continue
            if ball is not None:
                adv = self.att(ball, T)[0] - c["x0"]
                if adv >= cfg.counter_dist:
                    self.stats[T]["counters"] += 1
                    self._event(idx, t, "contra_ataque", T, c["pos0"], ball, adv,
                                f"avancou {adv:.0f} m em {t - c['t0']:.1f} s")
                    continue
            keep.append(c)
        self.counters = keep

    def _compute_sync(self) -> None:
        # reamostra a janela em passos de sync_step: velocidade entre quadros seguidos é só ruído
        buf, last_t = [], -math.inf
        for e in self.sync_buf:
            if e[0] - last_t >= self.cfg.sync_step - 1e-9:
                buf.append(e)
                last_t = e[0]
        out = dict.fromkeys(self.sync, NAN)
        both = [(t, c[0], c[1]) for t, c, _ in buf if c[0] is not None and c[1] is not None]
        if len(both) >= 6:
            tt = np.array([b[0] for b in both])
            dtt = np.diff(tt)
            ok = dtt > 1e-6
            if ok.sum() >= 5:
                ca = np.array([b[1] for b in both])
                cb = np.array([b[2] for b in both])
                va = np.diff(ca, axis=0)[ok] / dtt[ok, None]
                vb = np.diff(cb, axis=0)[ok] / dtt[ok, None]
                out["sync_AB_x"], out["sync_AB_y"] = corr(va[:, 0], vb[:, 0]), corr(va[:, 1], vb[:, 1])
        for T in (0, 1):
            series: dict[int, tuple[list, list]] = {}
            for (t0, c0, p0), (t1, c1, p1) in zip(buf, buf[1:]):
                if c0[T] is None or c1[T] is None or t1 - t0 < 1e-6:
                    continue
                vc = (c1[T][0] - c0[T][0]) / (t1 - t0)
                for tid, (team, pos) in p1.items():
                    if team == T and tid in p0:
                        s = series.setdefault(tid, ([], []))
                        s[0].append((pos[0] - p0[tid][1][0]) / (t1 - t0))
                        s[1].append(vc)
            cs = [corr(np.array(a), np.array(b)) for a, b in series.values() if len(a) >= 5]
            cs = [c for c in cs if math.isfinite(c)]
            out[f"{SHORT[T]}_sync"] = float(np.mean(cs)) if cs else NAN
        self.sync = out

    # ------------------------------------------------------------ fim
    def finish(self, idx: int, t: float) -> None:
        """Fecha as reações após a perda ainda abertas no fim do vídeo."""
        if self.reactions:
            self._update_reactions(idx, t, None, -1, None, np.zeros((0, 2)),
                                   [np.zeros(0, bool)] * 2, force=True)

    def summary(self) -> dict:
        res = {"frames": self.frames, "teams": {}}
        res["sync"] = {k: (round(s / n, 3) if n else None) for k, (s, n) in self.sync_acc.items()}
        res["attack_A_final"] = "direita" if self.attack_sign(0) > 0 else "esquerda"
        for T in (0, 1):
            st = self.stats[T]
            means = {k: (round(s / n, 2) if n else None) for k, (s, n) in self.acc[T].items()}
            attempts = st["passes"] + st["losses"]
            zs = st["zone_seconds"]
            tot = zs.sum()
            res["teams"][SHORT[T]] = {
                "means": means,
                "formation_mode": st["formations"].most_common(1)[0][0] if st["formations"] else None,
                "passes_completed": st["passes"],
                "pass_accuracy_pct": round(100 * st["passes"] / attempts, 1) if attempts else None,
                "progressive_passes": st["progressive_passes"],
                "avg_pass_length": round(st["pass_length_sum"] / st["passes"], 1) if st["passes"] else None,
                "avg_lines_broken": round(st["lines_broken_sum"] / st["passes"], 2) if st["passes"] else None,
                "avg_opp_surpassed": round(st["opp_surpassed_sum"] / st["passes"], 2) if st["passes"] else None,
                "offside_passes": st["offside_passes"],
                "losses": st["losses"],
                "losses_by_third": dict(zip(THIRDS, st["losses_by_third"])),
                "recoveries": st["recoveries"],
                "recoveries_by_third": dict(zip(THIRDS, st["recoveries_by_third"])),
                "ppda": round(st["ppda_opp_passes"] / st["ppda_def_actions"], 2)
                if st["ppda_def_actions"] else None,
                "ppda_opp_passes": st["ppda_opp_passes"],
                "ppda_def_actions": st["ppda_def_actions"],
                "counter_attacks": st["counters"],
                "line_misalignment_alerts": st["line_alerts"],
                "local_superiority_events": st["superiority"],
                "reaction_after_loss": {
                    "losses_analyzed": st["reaction_n"],
                    "avg_time_to_press_s": round(float(np.mean(st["reaction_press"])), 2)
                    if st["reaction_press"] else None,
                    "pressed_within_window_pct": round(100 * len(st["reaction_press"]) / st["reaction_n"], 1)
                    if st["reaction_n"] else None,
                    "avg_area_ratio": round(float(np.mean(st["reaction_compaction"])), 2)
                    if st["reaction_compaction"] else None,
                    "regained_within_window": st["reaction_regain"],
                },
                "possession_seconds_by_zone": {
                    "rows_from_own_goal": [[round(float(v), 1) for v in r] for r in zs],
                    "corridors": list(CORRIDORS),
                },
                "possession_pct_by_third": {th: round(100 * float(zs[2 * i:2 * i + 2].sum()) / tot, 1)
                                            if tot else None for i, th in enumerate(THIRDS)},
            }
        return res

    def counts(self, T: int) -> dict:
        st = self.stats[T]
        return {"passes": st["passes"], "losses": st["losses"],
                "ppda": st["ppda_opp_passes"] / st["ppda_def_actions"] if st["ppda_def_actions"] else NAN}


# --------------------------------------------------------------------------- #
# Desenho
# --------------------------------------------------------------------------- #
def draw_metrics_panel(img: np.ndarray, row: dict | None, metrics: TeamMetrics, colors: list,
                       box: tuple[int, int, int, int]) -> None:
    """Painel com os principais indicadores coletivos, dentro de `box` = (x0, y0, w, h)."""
    x0, y0, pw, ph = box
    if x0 < 0 or y0 < 0 or pw <= 0 or ph <= 0:
        return
    s = img.shape[0] / 1080
    font = cv2.FONT_HERSHEY_SIMPLEX
    t1, t2 = max(1, int(2 * s)), max(1, int(1.5 * s))
    roi = img[y0:y0 + ph, x0:x0 + pw]
    roi[:] = cv2.addWeighted(roi, 0.35, np.full_like(roi, 20), 0.65, 0)
    inner = int(14 * s)
    cv2.putText(img, "INDICADORES COLETIVOS", (x0 + inner, y0 + int(32 * s)), font, 0.75 * s,
                (255, 255, 255), t1, cv2.LINE_AA)
    col = [x0 + int(285 * s), x0 + int(385 * s)]
    hy = y0 + int(62 * s)
    sw = int(18 * s)
    for T in (0, 1):
        cv2.rectangle(img, (col[T], hy - sw), (col[T] + sw, hy), colors[T], -1)
        cv2.rectangle(img, (col[T], hy - sw), (col[T] + sw, hy), (255, 255, 255), 1)
        cv2.putText(img, SHORT[T], (col[T] + sw + int(6 * s), hy - int(2 * s)), font, 0.6 * s,
                    (255, 255, 255), t2, cv2.LINE_AA)
    vals = row.get("_vals") if row else None

    def g(T, k, fmt="{:.0f}"):
        if not vals:
            return "--"
        v = vals[T][k]
        if isinstance(v, str):
            return v or "--"
        return fmt.format(v) if math.isfinite(float(v)) else "--"

    def pair(T, a, b, fa="{:.0f}", fb="{:.0f}", sep="x"):
        x, y = g(T, a, fa), g(T, b, fb)
        return "--" if x == "--" and y == "--" else f"{x}{sep}{y}"

    rows = [
        ("Compr. x Larg. (m)", lambda T: pair(T, "length", "width")),
        ("Area do bloco (m2)", lambda T: g(T, "hull_area")),
        ("Linha def. (m)", lambda T: g(T, "def_line")),
        ("Entre linhas (m)", lambda T: pair(T, "line_gap_dm", "line_gap_ma", sep="/")),
        ("Formacao", lambda T: g(T, "formation")),
        ("Controle espaco (%)", lambda T: g(T, "pitch_control_pct")),
        ("Voronoi (%)", lambda T: g(T, "voronoi_pct")),
        ("Pressao (n / m)", lambda T: pair(T, "press_n", "press_dist", fb="{:.1f}", sep=" / ")),
        ("Jogadores livres", lambda T: g(T, "free_players")),
        ("Passes / perdas", lambda T: f"{metrics.stats[T]['passes']}/{metrics.stats[T]['losses']}"),
        ("PPDA", lambda T: (lambda v: f"{v:.1f}" if math.isfinite(v) else "--")(metrics.counts(T)["ppda"])),
    ]
    ry = hy + int(30 * s)
    step = int(27 * s)
    for label, fn in rows:
        cv2.putText(img, label, (x0 + inner, ry), font, 0.55 * s, (220, 220, 220), t2, cv2.LINE_AA)
        for T in (0, 1):
            cv2.putText(img, fn(T), (col[T], ry), font, 0.55 * s, (255, 255, 255), t2, cv2.LINE_AA)
        ry += step
    sync = metrics.sync["sync_AB_x"]
    txt = f"Sincronia A-B: {sync:.2f}" if math.isfinite(sync) else "Sincronia A-B: --"
    cv2.putText(img, txt, (x0 + inner, ry), font, 0.55 * s, (220, 220, 220), t2, cv2.LINE_AA)


def metrics_panel_height(H: int) -> int:
    s = H / 1080
    return int(62 * s) + int(30 * s) + 12 * int(27 * s)
