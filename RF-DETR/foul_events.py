#!/usr/bin/env python3
"""
Registro de faltas marcadas, a partir do CSV de detecções do detect_soccer.py (com --pitch) e do
áudio do vídeo. Não usa GPU nem o detector.

  1. apito:    tom plano (frequência fixa), curto e muito mais estreito que o som em volta, na
               faixa do apito do árbitro, estimada no próprio jogo (moda dos tons fortes e planos,
               ~3,5 a 4,6 kHz). Cânticos e vaias da torcida deslizam de altura e são descartados;
     1b. "parada coletiva": todos os atletas desaceleram juntos e ficam andando por alguns
         segundos. Confirma o apito que vem junto (sobe a pontuação dele) e, sozinha, cobre o
         apito encoberto pela torcida ou o vídeo sem áudio (fonte = parada_coletiva, nunca
         "confirmada");
  2. parada:   bola imóvel no campo, descartando bolas reservas e marcas do gramado;
  3. reinício: a bola sai do ponto com um cobrador ao lado; lateral, escanteio, tiro de meta,
               saída de centro e bola com o goleiro são descartados. Quem cobra sofreu a falta.
               Depois do apito vale o 1º reinício limpo (a bola ainda fica uns instantes no lugar
               da falta), e "lateral" logo após o apito, sem a bola ter saído, é falta junto à linha;
  4. contato:  par de adversários em disputa perto da bola pouco antes do apito ou da parada;
  5. registro: uma linha por falta em <nome>_fouls.csv e um clipe para revisão.

Sem apito (vídeo sem áudio), parada coletiva + parada da bola + reinício ainda geram candidatos,
sempre como "revisar". O instante da falta é o início da interrupção, não o da cobrança.
Para medir o resultado contra um gabarito por minuto de jogo, use eval_fouls.py.
`confianca` é uma pontuação heurística de 0 a 1, não uma probabilidade calibrada.

    python foul_events.py saida/jogo_detections.csv --video original/jogo.mp4
    python foul_events.py saida/jogo_detections.csv --audio transmissao.mp4 --audio-offset -12.4
"""
from __future__ import annotations

import argparse
import csv
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

PITCH_L, PITCH_W = 105.0, 68.0
HZ = 10                      # taxa da grade de análise
NAN = float("nan")
AUDIO_SR, N_FFT, HOP = 16000, 1024, 256

FOUL_FIELDS = [
    "id", "tipo", "status", "confianca", "fonte", "t_falta", "frame", "t_apito", "t_parada",
    "t_reinicio", "tempo_ate_cobranca", "x", "y", "zona", "corredor", "dist_gol_m",
    "equipe_sofreu", "equipe_cometeu", "track_vitima", "track_infrator", "contato_score",
    "dist_contato_m", "vel_aproximacao_kmh", "queda", "posse_antes", "track_cobrador",
    "adv_mais_proximo_m", "cobranca", "desloc_contato_cobranca_m", "observacoes", "clipe",
]
CAND_FIELDS = ["origem", "t_apito", "t_parada", "t_reinicio", "x", "y", "reinicio", "equipe",
               "contato_score", "confianca", "resultado"]


# --------------------------------------------------------------------------- #
# Passo 1: apito
# --------------------------------------------------------------------------- #
@dataclass
class Whistle:
    t: float
    dur: float
    freq: float
    score: float
    source: str = "apito"                # "apito" (áudio) ou "parada_coletiva" (passo 1b)


def load_audio(path: Path) -> np.ndarray | None:
    """Áudio mono em 16 kHz, com t = 0 no primeiro quadro de vídeo. None se não há faixa de áudio."""
    try:
        import av
    except ImportError:
        return _load_audio_ffmpeg(path)
    with av.open(str(path)) as c:
        if not c.streams.audio:
            return None
        v = c.streams.video[0] if c.streams.video else None
        t_video = float(v.start_time * v.time_base) if v is not None and v.start_time is not None else 0.0
        rs = av.AudioResampler("s16", "mono", AUDIO_SR)
        parts, n, shift = [], 0, None
        for packet in c.demux(audio=0):
            try:
                frames = packet.decode()
            except av.error.InvalidDataError:
                continue
            for fr in frames:
                if fr.time is not None:
                    # preenche lacunas pelo PTS, para o tempo não escorregar ao longo do jogo
                    want = int(round((fr.time - t_video) * AUDIO_SR))
                    if shift is None:
                        shift = min(want, 0)     # áudio que começa antes do vídeo é cortado no fim
                        n = shift
                    if want - n > AUDIO_SR // 10:
                        parts.append(np.zeros(want - n, np.int16))
                        n = want
                for g in rs.resample(fr):
                    a = g.to_ndarray().ravel()
                    parts.append(a)
                    n += len(a)
    if not parts:
        return None
    y = np.concatenate(parts)
    return y[-shift:] if shift else y


def _load_audio_ffmpeg(path: Path) -> np.ndarray | None:
    if not shutil.which("ffmpeg"):
        raise SystemExit("Para ler o áudio instale o PyAV (pip install av) ou o ffmpeg; "
                         "ou rode com --no-audio.")
    # mapear só o áudio mantém o deslocamento dele em relação ao início do arquivo
    r = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-i", str(path), "-map", "0:a:0?", "-af",
                        "aresample=async=1:first_pts=0", "-ac", "1", "-ar", str(AUDIO_SR), "-f", "s16le",
                        "-"], capture_output=True)
    return np.frombuffer(r.stdout, np.int16) if r.stdout else None


def is_silent(y: np.ndarray) -> bool:
    return float(np.percentile(np.abs(y[::97].astype(np.float32)), 99)) < 8


def _tonal_frames(y: np.ndarray, fmin: float, fmax: float) -> tuple[np.ndarray, ...]:
    """Por quadro de 16 ms: frequência do pico, proeminência local (pico menos a mediana de ±100 a
    ±400 Hz em volta: tom estreito) e subida (pico menos o fundo daquela frequência no minuto)."""
    win = np.hanning(N_FFT).astype(np.float32)
    freqs = np.fft.rfftfreq(N_FFT, 1 / AUDIO_SR)
    band = np.flatnonzero((freqs >= fmin) & (freqs <= fmax))
    bf, dt = freqs[band], HOP / AUDIO_SR
    n_frames = max(0, (len(y) - N_FFT) // HOP + 1)
    block = int(60 / dt)
    near = np.r_[-26:-6, 6:26]                    # vizinhança em bins (15,6 Hz cada)
    prom, peak, rise = (np.zeros(n_frames, np.float32) for _ in range(3))
    for a in range(0, n_frames, block):
        b = min(a + block, n_frames)
        seg = y[a * HOP:(b - 1) * HOP + N_FFT].astype(np.float32)
        fr = np.lib.stride_tricks.sliding_window_view(seg, N_FFT)[::HOP] * win
        db = 10 * np.log10(np.abs(np.fft.rfft(fr, axis=1)[:, band]) ** 2 + 1.0)
        k = db.argmax(1)
        rows = np.arange(len(k))
        pk = db[rows, k]
        nb = np.clip(k[:, None] + near, 0, len(band) - 1)
        prom[a:b] = pk - np.median(db[rows[:, None], nb], axis=1)
        rise[a:b] = pk - np.median(db, axis=0)[k]
        peak[a:b] = bf[k]
    return prom, rise, peak, dt


def _tonal_events(prom, rise, peak, dt, min_frames: int = 6) -> list[dict]:
    """Trechos contínuos de tom estreito, com frequência, oscilação e inclinação."""
    ok = (prom >= 10) & (rise >= 6)
    ev, i, n = [], 0, len(ok)
    while i < n:
        if not ok[i]:
            i += 1
            continue
        j, miss, k = i, 0, i + 1
        while k < n and miss <= 2:                # tolera até 2 quadros (32 ms) falhos
            if ok[k] and abs(peak[k] - peak[j]) < 120:
                j, miss = k, 0
            else:
                miss += 1
            k += 1
        sel = np.arange(i, j + 1)[ok[i:j + 1]]
        if len(sel) >= min_frames:
            t, f = sel * dt, peak[sel].astype(np.float64)
            fit = np.polyfit(t - t[0], f, 1)
            ev.append({"t": i * dt, "dur": (j - i + 1) * dt, "f": float(np.median(f)),
                       "slope": float(fit[0]), "jit": float(np.std(f - np.polyval(fit, t - t[0]))),
                       "prom": float(np.median(prom[sel])), "rise": float(np.median(rise[sel]))})
        i = j + 1
    return ev


def referee_band(ev: list[dict], fmin: float = 3000, fmax: float = 4600, half: float = 600
                 ) -> tuple[float, float]:
    """Faixa do apito deste árbitro: moda da frequência dos tons fortes e planos do jogo (o apito
    é o som mais estreito do estádio; cânticos e vaias variam de altura)."""
    f = np.array([e["f"] for e in ev if e["prom"] >= 24 and e["jit"] < 25 and fmin <= e["f"] <= fmax])
    if len(f) < 3:
        return 3300.0, fmax
    h, edges = np.histogram(f, bins=np.arange(fmin, fmax + 1, 100))
    c = np.convolve(h, np.ones(5), "same")        # janela de 500 Hz
    mode = float(edges[c.argmax()] + 50)
    return max(fmin, mode - half), min(fmax, mode + half)


def detect_whistles(y: np.ndarray, fmin: float = 1800, fmax: float = 5000, min_prom_db: float = 20,
                    max_jitter: float = 40, merge: float = 1.2, band: tuple[float, float] | None = None
                    ) -> list[Whistle]:
    """Apito do árbitro: tom plano (frequência fixa), muito estreito e acima do fundo, na faixa
    de frequência do apito do jogo. Torcida e cornetas dão tons largos, deslizantes ou longos."""
    prom, rise, peak, dt = _tonal_frames(y, fmin, fmax)
    ev = _tonal_events(prom, rise, peak, dt)
    lo, hi = band or referee_band(ev)
    raw = []
    for e in ev:
        if not (lo <= e["f"] <= hi and e["prom"] >= min_prom_db and e["jit"] < max_jitter
                and e["dur"] <= 1.5):
            continue
        s = (np.clip((e["prom"] - min_prom_db) / 15, 0, 1) * 0.6
             + np.clip(1 - e["jit"] / max_jitter, 0, 1) * 0.2 + np.clip(e["dur"] / 0.4, 0, 1) * 0.2)
        raw.append(Whistle(e["t"], e["dur"], e["f"], float(s)))
    out: list[Whistle] = []
    for w in raw:                                # sopros em sequência = um apito
        if out and w.t - (out[-1].t + out[-1].dur) <= merge:
            # o instante é o do sopro mais forte: um som fraco logo antes não adianta o apito
            o = out[-1]
            end = w.t + w.dur
            if w.score > o.score + 0.15:
                o.t, o.freq, o.score = w.t, w.freq, w.score
            o.dur = end - o.t
        else:
            out.append(w)
    detect_whistles.band = (lo, hi)
    return out


# --------------------------------------------------------------------------- #
# Dados de rastreamento numa grade de 10 Hz
# --------------------------------------------------------------------------- #
class Tracking:
    def __init__(self, csv_path: Path, defends_left: str | None = None):
        cols = ["frame", "timestamp", "class_name", "confidence", "x1", "y1", "x2", "y2", "team",
                "pitch_x", "pitch_y", "pitch_flag", "track_id", "ball_state", "ball_aerial"]
        head = list(pd.read_csv(csv_path, nrows=0).columns)
        missing = {"pitch_x", "pitch_y", "track_id", "team"} - set(head)
        if missing:
            raise SystemExit(f"{csv_path.name} não tem {', '.join(sorted(missing))}: "
                             "gere as detecções com --pitch e a posse ativa.")
        d = pd.read_csv(csv_path, usecols=[c for c in cols if c in head], low_memory=False,
                        dtype={c: "category" for c in ("class_name", "team", "pitch_flag", "ball_state")
                               if c in head})
        if d.empty:
            raise SystemExit(f"{csv_path.name} está vazio.")
        fr = d.drop_duplicates("frame")
        self.frame_t, self.frame_n = fr.timestamp.to_numpy(), fr.frame.to_numpy()
        self.t0 = float(self.frame_t[0])
        self.n = int((self.frame_t[-1] - self.t0) * HZ) + 1
        # um quadro por posição da grade: o primeiro de cada intervalo
        bins = ((self.frame_t - self.t0) * HZ + 1e-6).astype(int)
        _, first = np.unique(bins, return_index=True)
        d = d[d.frame.isin(self.frame_n[first])]
        d = d[d.pitch_x.notna() & d.pitch_y.notna()]
        d = d.assign(bin=((d.timestamp - self.t0) * HZ + 1e-6).astype(int))
        d = d[d.bin < self.n]
        self._load_ball(d[d.class_name == "ball"])
        self._load_people(d[d.class_name.isin(["player", "goalkeeper"]) & d.team.isin(["A", "B"])])
        self.left = defends_left or self._infer_left()

    def time(self, i: int | float) -> float:
        return self.t0 + i / HZ

    def bin(self, t: float) -> int:
        return int(np.clip(round((t - self.t0) * HZ), 0, self.n - 1))

    def frame_at(self, t: float) -> int:
        return int(self.frame_n[np.abs(self.frame_t - t).argmin()])

    def _load_ball(self, b: pd.DataFrame) -> None:
        self.ball = np.full((self.n, 2), NAN)
        self.ball_px = np.full((self.n, 2), NAN)
        b = b.sort_values("confidence").drop_duplicates("bin", keep="last")
        if "ball_aerial" in b:
            self.aerial = np.zeros(self.n, bool)
            self.aerial[b.bin] = b.ball_aerial.fillna(0).to_numpy() > 0
        else:
            self.aerial = np.zeros(self.n, bool)
        self.ball[b.bin] = b[["pitch_x", "pitch_y"]].to_numpy()
        self.ball_px[b.bin] = np.c_[(b.x1 + b.x2) / 2, b.y2]

    def _load_people(self, p: pd.DataFrame) -> None:
        # o mesmo atleta sai às vezes em duas caixas (player + goalkeeper): fica a mais confiante,
        # senão a duplicata viraria um "contato"
        p = p.sort_values(["bin", "confidence"], ascending=[True, False]).reset_index(drop=True)
        box = p[["x1", "y1", "x2", "y2"]].to_numpy()
        b = p.bin.to_numpy()
        keep = np.ones(len(p), bool)
        cut = np.r_[0, np.flatnonzero(np.diff(b)) + 1, len(b)]
        for s, e in zip(cut[:-1], cut[1:]):
            q = box[s:e]
            lt, rb = np.maximum(q[:, None, :2], q[None, :, :2]), np.minimum(q[:, None, 2:], q[None, :, 2:])
            wh = np.clip(rb - lt, 0, None)
            inter = wh[..., 0] * wh[..., 1]
            area = (q[:, 2] - q[:, 0]) * (q[:, 3] - q[:, 1])
            small = np.minimum(area[:, None], area[None])
            iou = inter / (area[:, None] + area[None] - inter + 1e-9)
            dup = np.triu((iou > 0.6) | (inter / (small + 1e-9) > 0.9), 1)
            for i, j in zip(*np.nonzero(dup)):
                if keep[s + i]:
                    keep[s + j] = False
        self.n_dup = int((~keep).sum())
        p = p[keep]
        tid = p.track_id.fillna(-1).to_numpy(int)
        p = p[tid >= 0].assign(tid=tid[tid >= 0]).sort_values(["tid", "bin"]).drop_duplicates(["tid", "bin"])
        # posição suavizada (±0,2 s) e velocidade (±0,4 s) dentro de cada track
        key = p.tid.to_numpy(np.int64) * (self.n + 100) + p.bin.to_numpy(np.int64)
        xy = p[["pitch_x", "pitch_y"]].to_numpy()

        def shifted(k: int) -> np.ndarray:
            i = np.clip(np.searchsorted(key, key + k), 0, len(key) - 1)
            return np.where((key[i] == key + k)[:, None], xy[i], NAN)

        if len(key):
            sm = np.nanmean(np.stack([shifted(k) for k in range(-2, 3)]), axis=0)
            num, den = np.zeros_like(xy), np.zeros(len(xy))
            for k in (2, 3, 4):
                v = (shifted(k) - shifted(-k)) / (2 * k / HZ)
                good = np.isfinite(v[:, 0])
                num[good] += v[good]
                den[good] += 1
            with np.errstate(invalid="ignore", divide="ignore"):
                vel = num / den[:, None]
            vel[np.hypot(vel[:, 0], vel[:, 1]) > 11] = NAN
        else:
            sm, vel = xy, np.zeros_like(xy)
        w, h = (p.x2 - p.x1).to_numpy(), (p.y2 - p.y1).to_numpy()
        order = np.argsort(p.bin.to_numpy(), kind="stable")
        self.p_bin = p.bin.to_numpy()[order]
        self.p_tid = p.tid.to_numpy()[order]
        self.p_xy, self.p_v = sm[order], vel[order]
        self.p_team = p.team.astype(str).to_numpy()[order]
        self.p_gk = (p.class_name == "goalkeeper").to_numpy()[order]
        self.p_aspect = (w / np.maximum(h, 1))[order]
        self.p_foot = np.c_[(p.x1 + p.x2) / 2, p.y2][order]
        self.p_h = h[order]
        self.start = np.searchsorted(self.p_bin, np.arange(self.n + 1))
        sp = np.hypot(self.p_v[:, 0], self.p_v[:, 1])
        good = np.isfinite(sp)
        s = np.bincount(self.p_bin[good], sp[good], self.n)
        c = np.bincount(self.p_bin[good], minlength=self.n)
        self.mean_speed = np.where(c >= 5, s / np.maximum(c, 1), NAN)

    def at(self, i: int) -> slice:
        i = int(np.clip(i, 0, self.n - 1))
        return slice(self.start[i], self.start[i + 1])

    def px_heights(self, i: int) -> np.ndarray:
        """Distância na imagem dos pés de cada atleta à bola, em alturas do próprio atleta.

        Não depende da homografia: perto em metros e longe aqui = posição projetada errada.
        """
        q = self.at(i)
        return np.hypot(*(self.p_foot[q] - self.ball_px[int(np.clip(i, 0, self.n - 1))]).T) / np.maximum(self.p_h[q], 1)

    def _infer_left(self) -> str | None:
        """Equipe que defende x = 0: goleiros junto a cada gol (o trecho deve ser de um só tempo)."""
        g = self.p_gk & ((self.p_xy[:, 0] < 16.5) | (self.p_xy[:, 0] > PITCH_L - 16.5))
        g &= np.abs(self.p_xy[:, 1] - PITCH_W / 2) < 12
        left = self.p_xy[g, 0] < PITCH_L / 2
        a = self.p_team[g] == "A"
        votes = int((left == a).sum()), int((left != a).sum())
        if sum(votes) < 50 or max(votes) < 0.7 * sum(votes):
            return None
        return "A" if votes[0] > votes[1] else "B"

    def attacks_right(self, team: str) -> bool | None:
        return None if self.left is None or team not in ("A", "B") else team == self.left


def other(t: str) -> str:
    return {"A": "B", "B": "A"}.get(t, "")


# --------------------------------------------------------------------------- #
# Passo 1b: parada coletiva (substitui o apito quando não há áudio)
# --------------------------------------------------------------------------- #
def _smooth(x: np.ndarray, k: int) -> np.ndarray:
    """Média móvel que ignora NaN; NaN onde há menos de 40% de amostras na janela."""
    ok = np.isfinite(x)
    num = np.convolve(np.where(ok, x, 0.0), np.ones(k), "same")
    den = np.convolve(ok.astype(float), np.ones(k), "same")
    return np.where(den >= 0.4 * k, num / np.maximum(den, 1), NAN)


def find_collective_stops(tr: Tracking, thr: float = 1.8, min_s: float = 3.0, gap_s: float = 4.0,
                          min_decel: float = 1.0) -> list[Whistle]:
    """Instantes em que o jogo para: os atletas desaceleram juntos e ficam devagar por ≥ `min_s`.

    Ao apito todos param de correr ao mesmo tempo; num trecho de posse lenta a velocidade média já
    vinha baixa, então exige-se uma queda de pelo menos `min_decel` m/s nos 3 s anteriores. O
    instante devolvido é o início da desaceleração (≈ apito). Lacunas sem rastreamento (corte de
    câmera, replay) de até 10 s não interrompem a parada. `score` (0–1) cresce com a queda, a
    duração e a profundidade da parada.
    """
    s = _smooth(tr.mean_speed, int(1.5 * HZ))
    low = s < thr
    out: list[Whistle] = []
    i = 0
    while i < tr.n:
        if not low[i]:
            i += 1
            continue
        j = last = i
        while j + 1 < tr.n and (low[j + 1] or not np.isfinite(s[j + 1]) or j + 1 - last <= gap_s * HZ):
            j += 1
            if low[j]:
                last = j
            if not np.isfinite(s[j]) and j - last > 10 * HZ:
                break
        dur = (last - i) / HZ
        pre = s[max(0, i - 3 * HZ):i]
        if dur >= min_s and np.isfinite(pre).any():
            k = max(0, i - 3 * HZ) + int(np.nanargmax(pre))       # pico de velocidade antes da parada
            decel = float(s[k] - np.nanmin(s[i:last + 1]))
            if decel >= min_decel:
                # início da queda: o último instante, a partir do pico, ainda perto do pico
                onset = k + int(np.argmax(np.nan_to_num(s[k:i + 1], nan=np.inf) < s[k] - 0.3 * decel))
                depth = float(np.nanmean(s[i:last + 1]))
                score = (0.4 * np.clip(decel / 3.5, 0, 1) + 0.35 * np.clip(dur / 15, 0, 1)
                         + 0.25 * np.clip((thr - depth) / thr, 0, 1))
                out.append(Whistle(tr.time(onset), dur, NAN, float(score), "parada_coletiva"))
        i = last + 1
    return out


def fuse_whistles(whistles: list[Whistle], coll: list[Whistle], before: float = 4.0, after: float = 3.0
                  ) -> tuple[list[Whistle], int]:
    """Junta os apitos do áudio às paradas coletivas do tracking.

    Um apito seguido pelos atletas parando juntos é uma interrupção quase certa: o apito fica com
    o instante (mais preciso) e ganha pontuação. A parada coletiva sem apito continua como
    candidata própria, porque a torcida pode encobrir o apito.
    """
    used, n = set(), 0
    for w in whistles:
        near = [k for k, c in enumerate(coll) if c.t - before <= w.t <= c.t + after and k not in used]
        if near:
            k = min(near, key=lambda k: abs(coll[k].t - w.t))
            used.add(k)
            w.score = min(1.0, w.score + 0.3)
            n += 1
    rest = [c for k, c in enumerate(coll) if k not in used]
    return sorted(whistles + rest, key=lambda w: w.t), n


# --------------------------------------------------------------------------- #
# Passo 2: parada
# --------------------------------------------------------------------------- #
@dataclass
class Stop:
    i0: int
    i1: int                              # último instante com a bola no ponto
    pos: np.ndarray
    seen: float                          # fração do trecho em que a bola foi vista
    speed: float = NAN                   # velocidade média dos atletas durante a parada
    restart: "Restart | None" = None


STANDARD_SPOTS = np.array([[52.5, 34], [11, 34], [94, 34], [0, 0], [0, 68], [105, 0], [105, 68]], float)


def find_stops(tr: Tracking, radius: float, min_s: float, max_gap_s: float = 4.0) -> list[Stop]:
    ball = tr.ball
    known = np.flatnonzero(np.isfinite(ball[:, 0]) & ~tr.aerial)
    stops: list[Stop] = []
    k = 0
    while k < len(known):
        members = [k]
        anchor = ball[known[k]]
        j, out = k + 1, 0
        while j < len(known) and known[j] - known[members[-1]] <= max_gap_s * HZ:
            if np.hypot(*(ball[known[j]] - anchor)) <= radius:
                members.append(j)
                out = 0
                if len(members) <= 20:
                    anchor = np.median(ball[known[members]], axis=0)
            else:
                out += 1                 # até 0,4 s seguidos fora do raio é ruído
                if out > 4:
                    break
            j += 1
        i0, i1 = int(known[members[0]]), int(known[members[-1]])
        seen = len(members) / (i1 - i0 + 1)
        if (i1 - i0) / HZ >= min_s and seen >= 0.4:
            seg = tr.mean_speed[i0:i1 + 1]
            sp = float(np.nanmean(seg)) if np.isfinite(seg).any() else NAN
            stops.append(Stop(i0, i1, np.median(ball[known[members]], axis=0), seen, sp))
            k = members[-1] + 1
        else:
            k += 1
    return stops


def drop_phantom(tr: Tracking, stops: list[Stop], min_repeat: int, radius: float = 3.5
                 ) -> tuple[list[Stop], int]:
    """Remove bolas reservas e marcas: o mesmo ponto "parado" muitas vezes, espalhadas no tempo.

    Pontos regulamentares (centro, pênalti, escanteio) repetem por natureza e são mantidos. Contam
    só as paradas sem cobrador, e uma parada com cobrador nunca sai: uma falta real pode cair
    perto do ponto de uma bola reserva. Requer `restart` já preenchido.
    """
    if not stops:
        return [], 0
    P = np.array([s.pos for s in stops])
    T = np.array([s.i0 for s in stops]) / HZ
    no_kicker = np.array([s.restart.kicker < 0 for s in stops])
    keep = []
    for s, p, t in zip(stops, P, T):
        far = np.abs(T - t) > 45         # vizinhos no tempo são a mesma parada interrompida
        rep = T[(np.hypot(*(P - p).T) < radius) & far & no_kicker]
        n = 0 if not len(rep) else 1 + int((np.diff(np.sort(rep)) > 45).sum())
        standard = np.hypot(*(STANDARD_SPOTS - p).T).min() < 2.5
        if standard or s.restart.kicker >= 0 or n + 1 < min_repeat:
            keep.append(s)
    return keep, len(stops) - len(keep)


# --------------------------------------------------------------------------- #
# Passo 3: reinício
# --------------------------------------------------------------------------- #
@dataclass
class Restart:
    kind: str
    i: int
    team: str = ""
    kicker: int = -1
    opp_dist: float = NAN                # adversário mais próximo da bola na cobrança
    play: str = ""                       # curta / longa / direta
    notes: list[str] = field(default_factory=list)


def ball_left_pitch(tr: Tracking, i0: int, seconds: float = 8, margin: float = 0.7) -> bool:
    """A bola cruzou a linha antes da parada, por um caminho contínuo (não um salto para a reserva)."""
    a = max(0, i0 - int(seconds * HZ))
    b = tr.ball[a:i0 + 1]
    n_out, prev = 0, None
    for k, p in enumerate(b):
        if not np.isfinite(p[0]):
            continue
        out = p[0] < -margin or p[0] > PITCH_L + margin or p[1] < -margin or p[1] > PITCH_W + margin
        jump = prev is not None and np.hypot(*(p - prev[1])) > 4 * (k - prev[0]) + 2
        if jump:
            n_out = 0
        n_out = n_out + 1 if out else n_out
        if n_out >= 3:
            return True
        prev = (k, p)
    return False


def find_restart(tr: Tracking, s: Stop, kick_dist: float = 3.0, window: float = 2.0, max_px: float = 2.5) -> Restart:
    """Quando e por quem a bola saiu do ponto, e que tipo de reinício foi."""
    n_win = int(window * HZ)
    moved, prev = None, (s.i1, s.pos)
    for i in range(s.i1 + 1, min(tr.n, s.i1 + n_win + 1)):
        p = tr.ball[i]
        if not np.isfinite(p[0]):
            continue
        if np.hypot(*(p - prev[1])) > 4.0 * (i - prev[0]) + 1.5:   # > 40 m/s: pulou para outra bola
            continue
        prev = (i, p)
        if np.hypot(*(p - s.pos)) >= kick_dist:
            moved = i
            break
    # cobrador: quem está mais perto do ponto em volta do instante da saída, por voto
    votes: dict[int, float] = {}
    team_of: dict[int, str] = {}
    gk_of: dict[int, bool] = {}
    votes_near = 0
    for i in range(s.i1 - 4, s.i1 + 3):
        q = tr.at(i)
        D = np.hypot(*(tr.p_xy[q] - s.pos).T)
        # depois da saída a bola já está longe: na imagem, vale a última vista no ponto
        px = tr.px_heights(i) if i <= s.i1 else None
        for k in np.argsort(D)[:2]:
            if D[k] <= 2.5 and (px is None or not np.isfinite(px[k]) or px[k] <= max_px):
                tid = int(tr.p_tid[q][k])
                votes_near += px is not None and np.isfinite(px[k])
                votes[tid] = votes.get(tid, 0) + 1 / (0.5 + D[k])
                team_of[tid], gk_of[tid] = str(tr.p_team[q][k]), bool(tr.p_gk[q][k])
    r = Restart("tiro_livre" if moved is not None else "sem_reinicio", s.i1)
    if votes and votes_near:
        r.kicker = max(votes, key=votes.get)
        r.team = team_of[r.kicker]
        rival = sum(v for k, v in votes.items() if team_of[k] != r.team)
        if rival > 0.5 * sum(votes.values()):
            r.team = ""
        elif rival > 0.25 * sum(votes.values()):
            r.notes.append("equipe que cobra incerta")
    if r.team:
        ds = [np.hypot(*(tr.p_xy[q] - s.pos).T)[tr.p_team[q] == other(r.team)]
              for q in (tr.at(i) for i in range(s.i1 - 5, s.i1 + 1))]
        ds = [d.min() for d in ds if len(d)]
        r.opp_dist = float(np.median(ds)) if ds else NAN
    if moved is None:
        # o detector perde a bola num chute forte ou salta para uma reserva. Se havia um cobrador, a
        # parada foi longa e os adversários estavam longe, vale como reinício, com ressalva
        if not (r.team and (s.i1 - s.i0) / HZ >= 3 and r.opp_dist >= 4):
            return r
        r.notes.append("saida da bola nao vista")
    r.kind = classify_restart(tr, s, r, gk_of.get(r.kicker, False))
    r.play = classify_kick(tr, s, r)
    return r


def kicker_line_dist(tr: Tracking, tid: int, i: int) -> float:
    """Distância (m) do cobrador à linha lateral mais próxima, < 0 = fora do campo."""
    if tid < 0:
        return NAN
    rows = _track_rows(tr, tid, i - 10, i)
    if not len(rows):
        return NAN
    y = float(np.median(tr.p_xy[rows, 1]))
    return min(y, PITCH_W - y)


def classify_restart(tr: Tracking, s: Stop, r: Restart, kicker_is_gk: bool) -> str:
    x, y = s.pos
    dx, dy = min(x, PITCH_L - x), min(y, PITCH_W - y)       # < 0 = fora do campo
    out = ball_left_pitch(tr, s.i0)
    if dx < 2.5 and dy < 2.5:
        return "escanteio"
    if dy < -1.0 or dx < -1.0:
        return "fora_do_campo"
    if dy < 2.5:
        # lateral: a bola saiu, está além da linha ou quem repõe está fora do campo. Falta junto à
        # linha é cobrada com o cobrador dentro do campo e sem a bola ter saído
        kdy = kicker_line_dist(tr, r.kicker, s.i1)
        if out or dy < 0.0 or (kdy < 0.3 if np.isfinite(kdy) else dy < 1.0):
            return "lateral"
    if np.hypot(x - 52.5, y - 34) < 2.5:
        q = tr.at(s.i1)
        px, pt = tr.p_xy[q][:, 0], tr.p_team[q]
        if (pt == "A").sum() >= 4 and (pt == "B").sum() >= 4:
            a, b = (px[pt == "A"] < 53.5).mean(), (px[pt == "B"] < 53.5).mean()
            if (a > 0.8 and b < 0.3) or (b > 0.8 and a < 0.3):
                return "saida_de_centro"
    if abs(dx - 11) < 2.0 and abs(y - 34) < 2.0:
        # na marca, com a área vazia fora o cobrador e o goleiro
        q = tr.at(s.i1)
        p = tr.p_xy[q]
        near = p[:, 0] if x < PITCH_L / 2 else PITCH_L - p[:, 0]
        inside = (near < 15.5) & (np.abs(p[:, 1] - 34) < 19)
        ar = tr.attacks_right(r.team)
        if inside.sum() <= 3 and (ar is None or ar == (x > PITCH_L / 2)):
            return "penalti"
    if dx < 7.0 and abs(y - 34) < 10.5:
        return "tiro_de_meta"
    in_box = dx < 17.5 and abs(y - 34) < 21.2
    if in_box and kicker_is_gk:
        return "tiro_de_meta" if out else "bola_com_goleiro"
    if in_box and out and (s.i1 - s.i0) / HZ > 4:
        return "tiro_de_meta"
    return "tiro_livre"


def classify_kick(tr: Tracking, s: Stop, r: Restart) -> str:
    a = s.i1 + 1
    b = tr.ball[a:a + 2 * HZ]
    ok = np.isfinite(b[:, 0])
    if ok.sum() < 5:
        return ""
    # o deslocamento máximo sem saltos impossíveis
    last, far = s.pos, s.pos
    for p in b[ok]:
        if np.hypot(*(p - last)) < 9:
            last = p
            if np.hypot(*(p - s.pos)) > np.hypot(*(far - s.pos)):
                far = p
    d = float(np.hypot(*(far - s.pos)))
    ar = tr.attacks_right(r.team)
    if ar is not None:
        goal = np.array([PITCH_L if ar else 0.0, PITCH_W / 2])
        v, g = far - s.pos, goal - s.pos
        dist = np.hypot(*g)
        if dist < 35 and d > 0.5 * dist and (v @ g) / (d * dist + 1e-9) > 0.95:
            return "direta"
    return "longa" if d >= 20 else "curta"


# --------------------------------------------------------------------------- #
# Passo 4: contato
# --------------------------------------------------------------------------- #
@dataclass
class Contact:
    i: int
    score: float
    tids: dict[str, int]                 # equipe -> track_id
    dist: float
    closing: float                       # m/s
    pos: np.ndarray
    fall: str = ""                       # equipe de quem caiu
    ball_dist: float = NAN


def _track_rows(tr: Tracking, tid: int, i0: int, i1: int) -> np.ndarray:
    a, b = tr.start[max(0, i0)], tr.start[min(tr.n, i1 + 1)]
    return a + np.flatnonzero(tr.p_tid[a:b] == tid)


def has_fallen(tr: Tracking, tid: int, i: int) -> bool:
    """A caixa fica deitada (proporção bem maior que a do próprio atleta) por ≥ 0,3 s e ele quase para."""
    before = tr.p_aspect[_track_rows(tr, tid, i - 30, i - 5)]
    rows = _track_rows(tr, tid, i, i + 20)
    if len(before) < 5 or len(rows) < 4:
        return False
    sp = np.hypot(*tr.p_v[rows].T)
    down = (tr.p_aspect[rows] > 0.85) & (tr.p_aspect[rows] > 1.5 * np.median(before)) & ~(sp > 3)
    return int(down.sum()) >= 3


def find_contact(tr: Tracking, lo: float, hi: float, spot: np.ndarray | None,
                 max_dist: float, max_ball: float) -> Contact | None:
    """Melhor disputa entre adversários em [lo, hi] (s)."""
    i0, i1 = tr.bin(lo), tr.bin(hi)
    best: dict[tuple[int, int], Contact] = {}
    for i in range(i0, i1 + 1):
        q = tr.at(i)
        xy, v, team, tid = tr.p_xy[q], tr.p_v[q], tr.p_team[q], tr.p_tid[q]
        A, B = np.flatnonzero(team == "A"), np.flatnonzero(team == "B")
        if not len(A) or not len(B):
            continue
        D = np.hypot(xy[A, 0][:, None] - xy[B, 0], xy[A, 1][:, None] - xy[B, 1])
        for a, b in zip(*np.nonzero(D <= max_dist)):
            m = (xy[A[a]] + xy[B[b]]) / 2
            bd = float(np.hypot(*(tr.ball[i] - m)))
            sd = float(np.hypot(*(spot - m))) if spot is not None else NAN
            # sem bola visível vale a distância ao ponto da cobrança
            ref = bd if np.isfinite(bd) else sd
            if not np.isfinite(ref) or ref > max_ball * (1 if np.isfinite(bd) else 2):
                continue
            # aproximação: maior velocidade relativa na direção do outro, até 0,5 s antes
            closing = 0.0
            ta, tb = int(tid[A[a]]), int(tid[B[b]])
            for k in range(0, 6):
                ra, rb = _track_rows(tr, ta, i - k, i - k), _track_rows(tr, tb, i - k, i - k)
                if len(ra) and len(rb):
                    u = tr.p_xy[rb[0]] - tr.p_xy[ra[0]]
                    rel = tr.p_v[ra[0]] - tr.p_v[rb[0]]
                    n = np.hypot(*u)
                    if n > 0.2 and np.isfinite(rel).all():
                        closing = max(closing, float(rel @ u / n))
            score = (0.30 * (1 - D[a, b] / max_dist) + 0.25 * (1 - min(ref / max_ball, 1))
                     + 0.25 * min(closing / 5, 1))
            if np.isfinite(sd):
                score += 0.20 * max(0.0, 1 - sd / 8)
            c = best.get((ta, tb))
            if c is None or score > c.score:
                best[(ta, tb)] = Contact(i, float(score), {"A": ta, "B": tb}, float(D[a, b]), closing, m,
                                         ball_dist=bd)
    if not best:
        return None
    # a queda é cara de calcular: só nos melhores pares
    top = sorted(best.values(), key=lambda c: -c.score)[:4]
    for c in top:
        fell = [t for t, k in c.tids.items() if has_fallen(tr, k, c.i)]
        if len(fell) == 1:
            c.fall = fell[0]
        if fell:
            c.score = min(1.0, c.score + 0.2)
    return max(top, key=lambda c: c.score)


# --------------------------------------------------------------------------- #
# Passo 5: fusão e registro
# --------------------------------------------------------------------------- #
def possession_before(tr: Tracking, i: int) -> str:
    """Equipe mais vezes perto da bola (≤ 2 m) nos 4 s anteriores."""
    n = {"A": 0, "B": 0}
    for k in range(max(0, i - 4 * HZ), i):
        if np.isfinite(tr.ball[k, 0]):
            q = tr.at(k)
            D = np.hypot(*(tr.p_xy[q] - tr.ball[k]).T)
            if len(D) and D.min() <= 2:
                n[str(tr.p_team[q][D.argmin()])] += 1
    return "" if n["A"] == n["B"] else max(n, key=n.get)


def load_offside(path: Path | None) -> list[tuple[float, str]]:
    """Instantes de `impedimento_no_passe` do *_team_events.csv do detect_soccer.py, se houver."""
    if path is None or not path.exists():
        return []
    d = pd.read_csv(path)
    tcol = next((c for c in ("timestamp", "t", "ts") if c in d.columns), None)
    if tcol is None or "evento" not in d.columns:
        return []
    d = d[d.evento.astype(str).str.contains("impedimento")]
    team = d["equipe"].astype(str) if "equipe" in d.columns else [""] * len(d)
    return list(zip(d[tcol].astype(float), team))


def deep_pass(tr: Tracking, i: int, team: str) -> bool:
    """A bola avançou ≥ 15 m rumo ao gol adversário de `team` nos 4 s anteriores."""
    ar = tr.attacks_right(team)
    b = tr.ball[max(0, i - 4 * HZ):i + 1, 0]
    b = b[np.isfinite(b)]
    if ar is None or len(b) < 10:
        return False
    d = b if ar else -b
    # avanço contínuo: ignora saltos entre amostras (troca de bola)
    step = np.diff(d)
    return float(step[np.abs(step) < 4].sum()) >= 15


def score_candidate(w: Whistle | None, s: Stop, r: Restart, c: Contact | None) -> float:
    """Pontuação 0–1. Sem apito o máximo é 0,65."""
    dur = (s.i1 - s.i0) / HZ
    stop = 0.6 * np.clip(dur / 6, 0, 1) + 0.4 * s.seen
    calm = 0.5 if not np.isfinite(s.speed) else float(np.clip((2.8 - s.speed) / 1.8, 0, 1))
    space = 0.3 if not np.isfinite(r.opp_dist) else float(np.clip((r.opp_dist - 2) / 6, 0, 1))
    team = 1.0 if r.team else 0.0
    cs = 0.0 if c is None else min(1.0, c.score / 0.7)
    v = 0.10 * stop + 0.15 * calm + 0.18 * space + 0.07 * team + 0.15 * cs
    if w is not None:
        # a parada coletiva é indício mais fraco que o apito: no máximo 0,25
        v += (0.35 if w.source == "apito" else 0.25) * (0.5 + 0.5 * w.score)
    return float(v)


def zone(tr: Tracking, pos: np.ndarray, team: str) -> tuple[str, str, float]:
    """Terço, corredor e distância ao gol atacado, do ponto de vista de quem sofreu a falta."""
    ar = tr.attacks_right(team)
    if ar is None:
        return "", "", NAN
    d = pos[0] if ar else PITCH_L - pos[0]
    lat = pos[1] if ar else PITCH_W - pos[1]       # y cresce para a câmera: direita de quem ataca à direita
    third = ("defensivo", "medio", "ofensivo")[int(np.clip(d // 35, 0, 2))]
    side = ("esquerda", "centro", "direita")[int(np.clip(lat // (PITCH_W / 3), 0, 2))]
    goal = np.array([PITCH_L if ar else 0.0, PITCH_W / 2])
    return third, side, float(np.hypot(*(goal - pos)))


def fmt(v, nd: int = 2):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return ""
    return round(float(v), nd) if isinstance(v, (float, np.floating)) else v


def detect_fouls(tr: Tracking, whistles: list[Whistle], args, offside: list[tuple[float, str]]
                 ) -> tuple[list[dict], list[dict]]:
    stops = find_stops(tr, args.stop_radius, args.min_stop)
    for s in stops:
        s.restart = find_restart(tr, s)
    stops, n_ph = drop_phantom(tr, stops, args.phantom_repeat)
    print(f"Paradas: {len(stops)} ({n_ph} descartadas como bola reserva/marca)")

    fouls, cands = [], []

    def note(origin, w, s, result, c=None, conf=None):
        r = s.restart if s else None
        cands.append({"origem": origin, "t_apito": fmt(w.t if w else None),
                      "t_parada": fmt(tr.time(s.i0)) if s else "", "t_reinicio": fmt(tr.time(r.i)) if r else "",
                      "x": fmt(float(s.pos[0]), 1) if s else "", "y": fmt(float(s.pos[1]), 1) if s else "",
                      "reinicio": r.kind if r else "", "equipe": r.team if r else "",
                      "contato_score": fmt(c.score) if c else "", "confianca": fmt(conf), "resultado": result})

    def consider(w: Whistle | None, s: Stop) -> None:
        r, origin = s.restart, w.source if w else "parada"
        t_stop = tr.time(s.i0)
        ref = w.t if w else t_stop
        # com apito a falta é logo antes dele; a parada coletiva começa um pouco depois do apito; sem
        # nenhum dos dois a bola pode rolar ou ser reposta antes de parar
        if w is None:
            lo, hi = t_stop - args.contact_back, t_stop + 0.5
        elif w.source == "apito":
            lo, hi = w.t - 3.0, w.t + 0.3
        else:
            lo, hi = w.t - 4.0, w.t + 1.0
        c = find_contact(tr, lo, hi, s.pos, args.contact_dist, args.contact_ball)
        conf = score_candidate(w, s, r, c)
        if np.isfinite(r.opp_dist) and r.opp_dist < args.min_opp_dist and r.kind != "penalti":
            return note(origin, w, s, "adversario_perto_bola_em_jogo", c, conf)
        if w is None and (s.i1 - s.i0) / HZ < args.min_stop_silent:
            return note(origin, w, s, "parada_curta_sem_apito", c, conf)
        if r.kicker < 0 or not r.team:
            return note(origin, w, s, "sem_cobrador", c, conf)
        if conf < args.min_conf:
            return note(origin, w, s, "confianca_baixa", c, conf)

        obs = list(r.notes)
        victim, kind = r.team, "penalti" if r.kind == "penalti" else "falta"
        weak = c is None or c.score < args.min_contact
        off = [t for t, e in offside if ref - 8 <= t <= ref + 1 and e in ("", "nan", other(victim))]
        own_half = tr.attacks_right(victim) is not None and (s.pos[0] < 52.5) == tr.attacks_right(victim)
        if kind == "falta" and weak and (off or (own_half and deep_pass(tr, tr.bin(ref), other(victim)))):
            kind = "possivel_impedimento"
            obs.append("impedimento no passe" if off else "passe em profundidade sem contato")
        if c is not None and c.fall and victim and c.fall != victim:
            obs.append("queda foi da outra equipe")
        shift = float(np.hypot(*(c.pos - s.pos))) if c else NAN
        if shift > 15:
            obs.append("contato longe da cobranca")
        if weak:
            obs.append("sem contato claro")
        if w is None or w.source != "apito":
            obs.append("sem apito")
        if not victim:
            obs.append("equipe indefinida")
        if tr.left is None:
            obs.append("lado do campo indefinido")
        sure = (w is not None and w.source == "apito" and conf >= args.confirm_conf and bool(victim) and not weak
                and tr.time(s.i0) - w.t <= 8 and not shift > 15 and kind != "possivel_impedimento" and "equipe que cobra incerta" not in obs)
        i_foul = c.i if c and not weak else tr.bin(ref)
        t_foul = tr.time(i_foul)
        # no pênalti a cobrança é na marca, então o local é o do contato
        pos = c.pos if kind == "penalti" and c and not weak else s.pos
        z, side, dg = zone(tr, pos, victim)
        fouls.append({
            "tipo": kind, "status": "confirmada" if sure else "revisar", "confianca": fmt(conf),
            "fonte": origin, "t_falta": fmt(t_foul), "frame": tr.frame_at(t_foul),
            "t_apito": fmt(w.t if w else None), "t_parada": fmt(t_stop), "t_reinicio": fmt(tr.time(r.i)),
            "tempo_ate_cobranca": fmt(tr.time(r.i) - ref, 1),
            "x": fmt(float(pos[0]), 1), "y": fmt(float(pos[1]), 1), "zona": z, "corredor": side,
            "dist_gol_m": fmt(dg, 1), "equipe_sofreu": victim, "equipe_cometeu": other(victim),
            "track_vitima": c.tids.get(victim, "") if c and not weak else "",
            "track_infrator": c.tids.get(other(victim), "") if c and not weak else "",
            "contato_score": fmt(c.score) if c else "", "dist_contato_m": fmt(c.dist) if c else "",
            "vel_aproximacao_kmh": fmt(c.closing * 3.6, 1) if c else "",
            "queda": c.fall if c else "", "posse_antes": possession_before(tr, i_foul),
            "track_cobrador": r.kicker if r.kicker >= 0 else "", "adv_mais_proximo_m": fmt(r.opp_dist, 1),
            "cobranca": r.play, "desloc_contato_cobranca_m": fmt(shift, 1), "observacoes": "; ".join(obs),
            "clipe": "", "_s": s})
        note(origin, w, s, kind, c, conf)

    LIVE = ("tiro_livre", "penalti")
    # o apito casa com o 1º reinício que vem depois dele; um mesmo reinício pode ter vários apitos
    # (falta e autorização da cobrança): fica o mais forte, desempatando pelo mais antigo
    # o árbitro não apita lateral: "lateral" logo depois de um apito, sem a bola ter saído, é falta
    # cobrada junto à linha
    audio = [w.t for w in whistles if w.source == "apito"]
    for s in stops:
        r = s.restart
        if (r.kind == "lateral" and r.kicker >= 0 and not ball_left_pitch(tr, s.i0)
                and any(0 <= tr.time(s.i0) - t <= args.max_whistle_stop for t in audio)):
            r.kind = "tiro_livre"
            r.notes.append("junto a lateral, depois do apito")
    by_stop: dict[int, list[Whistle]] = {}
    def kickable(s: Stop) -> bool:
        r = s.restart
        return (r.kind in LIVE and r.kicker >= 0 and bool(r.team)
                and not (r.opp_dist < args.min_opp_dist and r.kind != "penalti"))

    for w in whistles:
        # bola reserva fora do campo não responde ao apito
        nxt = [k for k, s in enumerate(stops) if s.restart.kind not in ("sem_reinicio", "fora_do_campo")
               and (s.restart.kicker >= 0 or s.restart.kind not in LIVE)
               and tr.time(s.i0) - w.t <= (args.max_whistle_stop if w.source == "apito" else args.max_collective_stop)
               and tr.time(s.i1) > w.t + 1.0]
        if w.source == "apito":
            # depois do apito a bola ainda fica uns instantes no lugar da falta, com o infrator
            # junto: é a cobrança (o 1º reinício limpo) que confirma a falta, não o 1º toque
            ok = [k for k in nxt if kickable(stops[k])]
            nxt = ok or nxt
        if not nxt:
            note(w.source, w, None, "sem_parada_e_reinicio")
            continue
        by_stop.setdefault(min(nxt, key=lambda k: stops[k].i1), []).append(w)
    for k, s in enumerate(stops):
        ws = by_stop.get(k, [])
        if s.restart.kind not in LIVE:
            for w in ws or [None]:
                note(w.source if w else "parada", w, s, "descartado_" + s.restart.kind)
            continue
        early = [w for w in ws if w.t <= tr.time(s.i1) - 1.0]
        w = max(early, key=lambda w: (round(w.score, 1), -w.t)) if early else None
        for x in early:
            if x is not w:
                note(x.source, x, s, "outro_apito_da_mesma_parada")
        # bola parada bem antes: o apito autorizou a cobrança. Na parada coletiva a bola pode ter
        # parado um pouco antes de todos desacelerarem
        if w is not None and tr.time(s.i0) < w.t - (3 if w.source == "apito" else 5):
            note(w.source, w, s, "bola_ja_parada_antes_do_apito")
            w = None
        if w is not None and (s.i1 - s.i0) / HZ < args.min_stop_silent and (
                w.score < 0.5 or not s.speed <= 2.2):
            note(w.source, w, s, "parada_curta_apito_fraco_ou_jogo_correndo")
            continue
        consider(w, s)

    # a mesma falta em duas paradas (bola ajeitada, atendimento): fica a de maior confiança. Só dois
    # apitos em locais diferentes contam como duas faltas num intervalo tão curto
    fouls.sort(key=lambda f: f["_s"].i0)
    # Sem apito de verdade não há como separar duas faltas seguidas; e uma parada coletiva longa
    # (atendimento, bola ajeitada, cobrança demorada) é uma falta só, mesmo que a bola pare várias vezes
    spans = [(w.t - 5.0, w.t + w.dur + 3.0) for w in whistles if w.source == "parada_coletiva"]

    def same_stoppage(a: dict, b: dict) -> bool:
        ta, tb = tr.time(a["_s"].i0), tr.time(b["_s"].i0)
        return any(lo <= min(ta, tb) and max(ta, tb) <= hi for lo, hi in spans)

    rank = {"apito": 2, "parada_coletiva": 1}
    out: list[dict] = []
    for f in fouls:
        p = out[-1] if out else None
        close = p is not None and (f["_s"].i0 - p["_s"].i1) / HZ < args.merge_gap and (
            "apito" != f["fonte"] or "apito" != p["fonte"] or np.hypot(*(f["_s"].pos - p["_s"].pos)) < 12)
        if p and same_stoppage(p, f):
            # a cobrança de verdade é a parada mais longa (as outras são toques na bola durante a
            # interrupção); o instante da falta é o do início da interrupção
            keep, drop = (f, p) if f["_s"].i1 - f["_s"].i0 > p["_s"].i1 - p["_s"].i0 else (p, f)
            if drop["t_falta"] < keep["t_falta"]:
                for k in ("t_falta", "frame", "t_apito", "fonte"):
                    keep[k] = drop[k]
            keep["confianca"] = max(keep["confianca"], drop["confianca"])
            out[-1] = keep
        elif p and close:
            if (rank.get(f["fonte"], 0), f["confianca"]) > (rank.get(p["fonte"], 0), p["confianca"]):
                out[-1] = f
        else:
            out.append(f)
    for k, f in enumerate(out, 1):
        f["id"] = k
        f.pop("_s")
    return out, cands


def cut_clip(video: Path, dst: Path, t0: float, t1: float) -> bool:
    """Copia o trecho sem recodificar (começa no quadro-chave anterior a t0)."""
    if shutil.which("ffmpeg"):
        r = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-y", "-ss", f"{t0:.2f}", "-i", str(video),
                            "-t", f"{t1 - t0:.2f}", "-map", "0:v:0", "-map", "0:a:0?", "-c", "copy",
                            "-avoid_negative_ts", "make_zero", str(dst)], capture_output=True)
        return r.returncode == 0
    try:
        import av
    except ImportError:
        return False
    with av.open(str(video)) as src, av.open(str(dst), "w") as out:
        v = src.streams.video[0]
        base = float(v.start_time * v.time_base) if v.start_time is not None else 0.0
        streams = [v] + list(src.streams.audio[:1])
        omap = {s.index: out.add_stream_from_template(s) for s in streams}
        src.seek(int((t0 + base) / v.time_base), stream=v, backward=True)
        origin, done = None, set()
        for pk in src.demux(streams):
            if pk.dts is None or pk.stream.index in done:
                continue
            t = float(pk.dts * pk.time_base)
            if origin is None:
                if pk.stream.index != v.index or not pk.is_keyframe:
                    continue
                origin = t
            if t < origin:
                continue
            if t > t1 + base:
                done.add(pk.stream.index)
                if len(done) == len(streams):
                    break
                continue
            off = int(round(origin / pk.time_base))
            pk.dts -= off
            if pk.pts is not None:
                pk.pts -= off
            pk.stream = omap[pk.stream.index]
            out.mux(pk)
    return origin is not None


def write_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Registra faltas marcadas a partir do tracking e do áudio.")
    p.add_argument("detections", type=Path, help="<nome>_detections.csv gerado com --pitch")
    p.add_argument("--video", type=Path, help="vídeo original (áudio e clipes)")
    p.add_argument("--audio", type=Path, help="outro arquivo para o áudio (ex.: transmissão)")
    p.add_argument("--audio-offset", type=float, default=0.0,
                   help="segundos somados ao tempo do --audio para chegar ao tempo do vídeo")
    p.add_argument("--no-audio", action="store_true", help="só parada e reinício")
    p.add_argument("-o", "--output", type=Path, help="pasta de saída (padrão: a do CSV)")
    p.add_argument("--defends-left", choices=["A", "B"], help="equipe que defende o gol de x = 0")
    p.add_argument("--team-events", type=Path, help="*_team_events.csv, para o impedimento "
                                                    "(padrão: procura ao lado do CSV)")
    p.add_argument("--no-clips", action="store_true")
    p.add_argument("--clip-before", type=float, default=6.0)
    p.add_argument("--clip-after", type=float, default=8.0)
    g = p.add_argument_group("calibração")
    g.add_argument("--whistle-db", type=float, default=20.0,
                   help="proeminência mínima do apito sobre as frequências vizinhas (dB)")
    g.add_argument("--max-whistle-stop", type=float, default=12.0, help="máx. (s) entre apito e bola parada")
    g.add_argument("--collective", choices=["sempre", "nunca"], default="sempre",
                   help="usar a parada coletiva do tracking: confirma apitos e cobre os encobertos")
    g.add_argument("--collective-speed", type=float, default=1.8,
                   help="velocidade média (m/s) abaixo da qual o jogo está parado")
    g.add_argument("--collective-min", type=float, default=3.0, help="duração mínima (s) da parada coletiva")
    g.add_argument("--collective-decel", type=float, default=1.0,
                   help="queda mínima (m/s) da velocidade média ao parar")
    g.add_argument("--max-collective-stop", type=float, default=15.0,
                   help="máx. (s) entre a parada coletiva e a bola parada")
    g.add_argument("--stop-radius", type=float, default=1.5, help="raio (m) da bola parada")
    g.add_argument("--min-stop", type=float, default=1.5, help="duração mínima (s) da parada")
    g.add_argument("--min-stop-silent", type=float, default=3.0, help="idem, quando não há apito")
    g.add_argument("--phantom-repeat", type=int, default=4,
                   help="paradas no mesmo ponto, afastadas no tempo, que indicam bola reserva")
    g.add_argument("--min-opp-dist", type=float, default=3.0,
                   help="adversário mais perto que isso (m) na cobrança = bola em jogo")
    g.add_argument("--contact-dist", type=float, default=2.0, help="distância (m) entre os atletas")
    g.add_argument("--contact-ball", type=float, default=5.0, help="distância (m) do par à bola")
    g.add_argument("--contact-back", type=float, default=12.0, help="sem apito: busca (s) antes da parada")
    g.add_argument("--min-contact", type=float, default=0.35, help="score mínimo de contato claro")
    g.add_argument("--min-conf", type=float, default=0.35, help="confiança mínima para registrar")
    g.add_argument("--confirm-conf", type=float, default=0.60, help="confiança para 'confirmada'")
    g.add_argument("--merge-gap", type=float, default=25.0, help="paradas mais próximas (s) = mesma falta")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    for f in (args.detections, args.video, args.audio):
        if f and not f.exists():
            raise SystemExit(f"Arquivo não encontrado: {f}")
    out = args.output or args.detections.parent
    out.mkdir(parents=True, exist_ok=True)
    stem = args.detections.stem.removesuffix("_detections")

    tr = Tracking(args.detections, args.defends_left)
    print(f"Tracking: {(tr.n - 1) / HZ:.0f} s, bola em {np.isfinite(tr.ball[:, 0]).mean():.0%} da grade, "
          f"{tr.n_dup} caixas duplicadas removidas, defende a esquerda: {tr.left or 'indefinido'}")

    whistles: list[Whistle] = []
    src = None if args.no_audio else args.audio or args.video
    if src:
        y = load_audio(src)
        if y is None:
            print(f"AVISO: {src.name} não tem áudio; a parada coletiva substitui o apito.", file=sys.stderr)
        elif is_silent(y):
            print(f"AVISO: o áudio de {src.name} está mudo; a parada coletiva substitui o apito.", file=sys.stderr)
        else:
            off = args.audio_offset if args.audio else 0.0
            whistles = detect_whistles(y, min_prom_db=args.whistle_db)
            for w in whistles:
                w.t += off
            whistles = [w for w in whistles if tr.t0 <= w.t <= tr.time(tr.n - 1)]
            lo, hi = detect_whistles.band
            print(f"Apitos candidatos: {len(whistles)} (faixa do apito {lo:.0f}–{hi:.0f} Hz)")
    if args.collective != "nunca":
        coll = find_collective_stops(tr, args.collective_speed, args.collective_min,
                                     min_decel=args.collective_decel)
        whistles, n_conf = fuse_whistles(whistles, coll)
        print(f"Paradas coletivas: {len(coll)} ({n_conf} confirmam um apito)")
    write_csv(out / f"{stem}_whistles.csv", ["t", "dur", "freq", "score", "source"],
              [{k: v if k == "source" else fmt(float(v), 3) for k, v in vars(w).items()} for w in whistles])

    ev = args.team_events or args.detections.with_name(f"{stem}_team_events.csv")
    fouls, cands = detect_fouls(tr, whistles, args, load_offside(ev))

    if args.video and not args.no_clips and fouls:
        clips = out / f"{stem}_fouls"
        clips.mkdir(exist_ok=True)
        ext = ".mp4" if args.video.suffix.lower() in (".mp4", ".mov", ".m4v") else ".mkv"
        for f in fouls:
            dst = clips / f"falta_{f['id']:03d}_{int(f['t_falta']):05d}s{ext}"
            try:
                ok = cut_clip(args.video, dst, max(0.0, f["t_falta"] - args.clip_before),
                              f["t_falta"] + args.clip_after)
            except Exception as e:       # um clipe que falha não derruba o registro
                ok = False
                print(f"AVISO: clipe {dst.name}: {e}", file=sys.stderr)
            if ok:
                f["clipe"] = f"{clips.name}/{dst.name}"
        if not any(f["clipe"] for f in fouls):
            print("AVISO: nenhum clipe gravado (instale o PyAV ou o ffmpeg).", file=sys.stderr)

    write_csv(out / f"{stem}_fouls.csv", FOUL_FIELDS, fouls)
    write_csv(out / f"{stem}_foul_candidates.csv", CAND_FIELDS, cands)
    n = {k: sum(f["tipo"] == k for f in fouls) for k in ("falta", "penalti", "possivel_impedimento")}
    print("Registrados: " + ", ".join(f"{k}={v}" for k, v in n.items())
          + f"; confirmadas={sum(f['status'] == 'confirmada' for f in fouls)} -> {out / f'{stem}_fouls.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
