#!/usr/bin/env python3
"""
Detecção de objetos em vídeos de futebol com RF-DETR (SoccerNet).

Modelo: https://huggingface.co/julianzu9612/RFDETR-Soccernet
        RF-DETR-Large fine-tuned no SoccerNet-Tracking — classes: bola, jogador,
        árbitro, goleiro.

Saídas:
  * vídeo anotado (caixas + rótulos; a bola é marcada com um triângulo)
  * CSV com uma linha por detecção (frame, tempo, classe, caixa, confiança...)
  * resumo por classe no terminal

Exemplos:
  python detect_soccer.py teste_corte23.mp4
  python detect_soccer.py teste_corte23.mp4 --frame-skip 5 --max-frames 300
  python detect_soccer.py jogo.mp4 --weights ./checkpoint.pth --device cuda \
      --class-threshold player=0.7 --class-threshold ball=0.4
  python detect_soccer.py teste_corte23.mp4 --pitch   # homografia do campo (modelo Soccana)
"""
from __future__ import annotations

import argparse
import csv
import shutil
import queue
import subprocess
import sys
import threading
import time
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import json

import cv2
import numpy as np

from team_metrics import (EVENT_FIELDS, METRIC_FIELDS, MetricsConfig, TeamMetrics,
                          draw_metrics_panel, metrics_panel_height)

HF_REPO = "julianzu9612/RFDETR-Soccernet"

# Ordem de classes usada quando o checkpoint não traz os nomes embutidos.
# O model card informa IDs 0-3 sem mapear cada um; confira com --class-names
# se os rótulos saírem trocados.
DEFAULT_CLASS_NAMES = ["ball", "player", "referee", "goalkeeper"]

# Cores BGR por classe
CLASS_COLORS = {
    "ball": (0, 255, 255),        # amarelo
    "player": (255, 140, 0),      # azul
    "referee": (40, 40, 40),      # preto
    "goalkeeper": (60, 200, 60),  # verde
}
FALLBACK_COLOR = (200, 0, 200)


# --------------------------------------------------------------------------- #
# Detecções
# --------------------------------------------------------------------------- #
@dataclass
class Detections:
    xyxy: np.ndarray        # (N, 4) float, coordenadas no quadro original
    confidence: np.ndarray  # (N,)
    class_id: np.ndarray    # (N,) int

    @classmethod
    def empty(cls) -> "Detections":
        return cls(np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros(0, int))

    def __len__(self) -> int:
        return len(self.class_id)

    def filter(self, mask: np.ndarray) -> "Detections":
        return Detections(self.xyxy[mask], self.confidence[mask], self.class_id[mask])


class SoccerDetector:
    """Envolve o RF-DETR; recebe quadros BGR (OpenCV) e devolve Detections."""

    def __init__(self, weights: str | None, device: str | None, resolution: int | None,
                 class_names: list[str] | None, optimize: bool, precision: str = "auto"):
        try:
            import warnings
            # O rfdetr compila funções de perda (só usadas no treino) com torch.jit.script
            # ao ser importado; versões recentes do PyTorch emitem um FutureWarning inofensivo.
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message=r".*torch\.jit\.script.*deprecated",
                                        category=FutureWarning)
                from rfdetr.detr import RFDETR
        except ImportError:
            sys.exit("Pacote 'rfdetr' não encontrado. Instale com: pip install -r requirements.txt")

        weights_path = weights or download_weights()
        kwargs = {}
        if device:
            kwargs["device"] = device
        if resolution:
            kwargs["resolution"] = resolution

        print(f"[modelo] carregando {weights_path}")
        # trust_checkpoint=True é necessário para checkpoints salvos por versões
        # antigas do rfdetr (contêm objetos Python além dos tensores) — só use com
        # arquivos confiáveis.
        try:
            self.model = RFDETR.from_checkpoint(weights_path, trust_checkpoint=True, **kwargs)
        except ValueError as exc:
            if "patch_size" not in str(exc):
                raise
            # O checkpoint do SoccerNet foi treinado com o RF-DETR Large antigo
            # (DINOv2-base, patch 14). Nas versões novas do rfdetr, "RFDETRLarge" é
            # outra arquitetura (patch 16) e o from_checkpoint escolhe a errada.
            self.model = load_legacy_large(weights_path, device, resolution)

        self._optimize(device, optimize, precision)

        self.class_names = class_names or self._names_from_checkpoint()
        print(f"[modelo] classes: {self.class_names}")

    def _optimize(self, device: str | None, compile_model: bool, precision: str) -> None:
        """fp16 (padrão em GPU: ~30% mais rápido, mesmas detecções) e, opcionalmente, compilação."""
        import torch
        on_cuda = (device or ("cuda" if torch.cuda.is_available() else "cpu")).startswith("cuda")
        fp16 = precision == "fp16" or (precision == "auto" and on_cuda)
        if not (fp16 or compile_model):
            return
        dtype = torch.float16 if fp16 else torch.float32
        try:
            self.model.inference(compile=compile_model, dtype=dtype)
            print(f"[modelo] inferência {'fp16' if fp16 else 'fp32'}"
                  f"{' compilada' if compile_model else ''}")
        except Exception as exc:  # noqa: BLE001 - otimização é opcional
            print(f"[modelo] otimização indisponível ({exc}); seguindo em fp32")

    def _names_from_checkpoint(self) -> list[str]:
        try:
            names = list(self.model.class_names)
        except Exception:  # noqa: BLE001
            names = []
        # Sem nomes embutidos o rfdetr devolve as 80 classes do COCO.
        if not names or len(names) >= 80:
            return DEFAULT_CLASS_NAMES
        # Datasets exportados pelo Roboflow às vezes trazem uma superclasse na
        # posição 0 (ex.: "players-ball-referee"); ela nunca é prevista.
        return [n.lower() for n in names]

    def __call__(self, frame_bgr: np.ndarray, threshold: float) -> Detections:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        det = self.model.predict(rgb, threshold=threshold, include_source_image=False)
        if det is None or len(det) == 0:
            return Detections.empty()
        return Detections(
            np.asarray(det.xyxy, np.float32),
            np.asarray(det.confidence, np.float32),
            np.asarray(det.class_id, int),
        )


def checkpoint_args(path: str) -> dict:
    """Lê os hiperparâmetros gravados no checkpoint (sem carregar tudo na RAM)."""
    import torch
    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    except Exception:  # noqa: BLE001 - formato antigo sem suporte a mmap
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
    args = ckpt.get("args") if isinstance(ckpt, dict) else None
    out = dict(args) if isinstance(args, dict) else dict(vars(args)) if args is not None else {}
    del ckpt
    return out


def load_legacy_large(path: str, device: str | None, resolution: int | None):
    """Carrega o checkpoint com a arquitetura RF-DETR Large legada (DINOv2-base, patch 14)."""
    import warnings
    from rfdetr import RFDETRLargeDeprecated

    args = checkpoint_args(path)
    patch, windows = int(args.get("patch_size", 14)), int(args.get("num_windows", 4))
    step = patch * windows
    res = resolution or args.get("resolution") or 1288
    if res % step:
        fixed = max(step, round(res / step) * step)
        print(f"[modelo] resolução {res} não é múltipla de {step}; usando {fixed}")
        res = fixed
    kwargs = {"pretrain_weights": path, "resolution": int(res)}
    if device:
        kwargs["device"] = device
    print(f"[modelo] arquitetura RF-DETR Large legada (patch {patch}), resolução {res}")
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=FutureWarning)
        warnings.filterwarnings("ignore", category=DeprecationWarning)
        # num_classes não é informado: o rfdetr usa o do checkpoint (4 classes).
        return RFDETRLargeDeprecated(trust_checkpoint=True, **kwargs)


def nms_per_class(det: Detections, iou_thr: float = 0.5) -> Detections:
    """Supressão de não-máximos por classe (remove duplicatas na sobreposição dos blocos)."""
    if len(det) == 0:
        return det
    keep_all = []
    for cid in np.unique(det.class_id):
        idx = np.flatnonzero(det.class_id == cid)
        idx = idx[np.argsort(-det.confidence[idx])]
        boxes = det.xyxy
        while idx.size:
            i, rest = idx[0], idx[1:]
            keep_all.append(i)
            xx1 = np.maximum(boxes[i, 0], boxes[rest, 0]); yy1 = np.maximum(boxes[i, 1], boxes[rest, 1])
            xx2 = np.minimum(boxes[i, 2], boxes[rest, 2]); yy2 = np.minimum(boxes[i, 3], boxes[rest, 3])
            inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
            area = lambda b: (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])  # noqa: E731
            # IoU, mas também descarta caixa quase toda contida em outra (objeto cortado na borda do bloco)
            iou = inter / (area(boxes[i]) + area(boxes[rest]) - inter + 1e-6)
            ios = inter / (np.minimum(area(boxes[i]), area(boxes[rest])) + 1e-6)
            idx = rest[(iou < iou_thr) & (ios < 0.8)]
    keep = np.zeros(len(det), bool)
    keep[keep_all] = True
    return det.filter(keep)


def detect_tiled(detector, frame: np.ndarray, threshold: float, grid: int, overlap: float) -> Detections:
    """Roda o detector em uma grade grid x grid de blocos sobrepostos + no quadro inteiro.

    Útil em vídeos 4K com câmera aberta: o modelo reduz a imagem para ~1280 px,
    e a bola/jogadores distantes ficam pequenos demais. Custo: grid² + 1 inferências.
    """
    H, W = frame.shape[:2]
    parts = [detector(frame, threshold)]
    tw, th = int(np.ceil(W / (grid - (grid - 1) * overlap))), int(np.ceil(H / (grid - (grid - 1) * overlap)))
    xs = np.linspace(0, W - tw, grid).astype(int)
    ys = np.linspace(0, H - th, grid).astype(int)
    for y0 in ys:
        for x0 in xs:
            d = detector(frame[y0:y0 + th, x0:x0 + tw], threshold)
            if len(d):
                d.xyxy = d.xyxy + np.array([x0, y0, x0, y0], np.float32)
                parts.append(d)
    merged = Detections(np.concatenate([p.xyxy for p in parts]),
                        np.concatenate([p.confidence for p in parts]),
                        np.concatenate([p.class_id for p in parts]))
    return nms_per_class(merged)


def download_weights() -> str:
    """Baixa o checkpoint .pth do Hugging Face (fica em cache após a 1ª vez)."""
    try:
        from huggingface_hub import hf_hub_download, list_repo_files
    except ImportError:
        sys.exit("Instale huggingface_hub ou informe --weights com o caminho do .pth")
    files = [f for f in list_repo_files(HF_REPO) if f.endswith((".pth", ".pt"))]
    if not files:
        sys.exit(f"Nenhum arquivo .pth encontrado em {HF_REPO}; use --weights")
    # Prioriza o melhor checkpoint (EMA / best) quando houver vários.
    files.sort(key=lambda f: (("best" not in f.lower()), ("ema" not in f.lower()), len(f)))
    print(f"[modelo] baixando {files[0]} de {HF_REPO} (~1,4 GB na primeira vez)")
    return hf_hub_download(HF_REPO, files[0])


# --------------------------------------------------------------------------- #
# Desenho
# --------------------------------------------------------------------------- #
LABELS_PT = {"ball": "bola", "player": "jogador", "referee": "arbitro", "goalkeeper": "goleiro"}


def class_name(names: list[str], cid: int) -> str:
    return names[cid] if 0 <= cid < len(names) else f"class_{cid}"


def text_color_for(bgr: tuple[int, int, int]) -> tuple[int, int, int]:
    """Preto ou branco, o que tiver mais contraste com a cor de fundo."""
    b, g, r = bgr
    return (0, 0, 0) if 0.299 * r + 0.587 * g + 0.114 * b > 140 else (255, 255, 255)


def annotate(frame: np.ndarray, det: Detections, names: list[str], show_conf: bool = True,
             teams: np.ndarray | None = None, team_colors: list | None = None,
             holder: int | None = None) -> np.ndarray:
    out = frame.copy()
    h = out.shape[0]
    thick = max(2, h // 540)
    font_scale = max(0.5, h / 1600)
    for i, ((x1, y1, x2, y2), conf, cid) in enumerate(zip(det.xyxy, det.confidence, det.class_id)):
        name = class_name(names, int(cid))
        color = CLASS_COLORS.get(name, FALLBACK_COLOR)
        team = int(teams[i]) if teams is not None and i < len(teams) else -1
        if team >= 0 and team_colors:
            color = team_colors[team]
        x1, y1, x2, y2 = map(int, (x1, y1, x2, y2))
        if i == holder:
            # jogador com a bola: elipse vermelha nos pés
            cv2.ellipse(out, ((x1 + x2) // 2, y2), (max(12, (x2 - x1) // 2 + 6), max(5, (x2 - x1) // 5 + 3)),
                        0, 0, 360, (0, 0, 255), thick + 1, cv2.LINE_AA)
        if name == "ball":
            # triângulo acima da bola — mais visível que uma caixa minúscula
            cx, s = (x1 + x2) // 2, max(10, h // 90)
            pts = np.array([[cx, y1 - 4], [cx - s, y1 - 4 - 2 * s], [cx + s, y1 - 4 - 2 * s]])
            if conf > 0:
                cv2.fillPoly(out, [pts], color)
                cv2.polylines(out, [pts], True, (0, 0, 0), max(1, thick // 2))
            else:  # posição prevista pelo BallTracker (sem detecção): só o contorno
                cv2.polylines(out, [pts], True, color, thick, cv2.LINE_AA)
            continue
        cv2.rectangle(out, (x1, y1), (x2, y2), color, thick)
        label = LABELS_PT.get(name, name) + (f" {TEAM_SHORT[team]}" if team >= 0 else "") \
            + (f" {conf:.2f}" if show_conf else "")
        (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thick)
        ty = max(y1, th + base + 2)
        cv2.rectangle(out, (x1, ty - th - base - 2), (x1 + tw + 4, ty), color, -1)
        if team >= 0:
            txt_color = text_color_for(color)
        else:
            txt_color = (255, 255, 255) if name in ("referee", "player") else (0, 0, 0)
        cv2.putText(out, label, (x1 + 2, ty - base), cv2.FONT_HERSHEY_SIMPLEX, font_scale,
                    txt_color, thick, cv2.LINE_AA)
    return out


# --------------------------------------------------------------------------- #
# Equipes e posse de bola
# --------------------------------------------------------------------------- #
# O modelo não distingue equipes: elas são separadas pela cor da camisa
# (k-means com 2 grupos sobre a cor do tronco de cada jogador).
TEAM_NAMES = ["Equipe A", "Equipe B"]
TEAM_SHORT = ["A", "B"]
# Peso dos canais L, a, b no agrupamento — o brilho varia com sombra/iluminação,
# então pesa menos que a tonalidade.
LAB_WEIGHTS = np.array([0.5, 1.0, 1.0], np.float32)


def jersey_feature(frame: np.ndarray, box: np.ndarray) -> np.ndarray | None:
    """Cor mediana (Lab) do tronco do jogador, ignorando pixels de grama."""
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    if w < 4 or h < 8:
        return None
    H, W = frame.shape[:2]
    cx1, cx2 = int(max(0, x1 + 0.2 * w)), int(min(W, x2 - 0.2 * w))
    cy1, cy2 = int(max(0, y1 + 0.15 * h)), int(min(H, y1 + 0.5 * h))
    if cx2 - cx1 < 2 or cy2 - cy1 < 2:
        return None
    crop = frame[cy1:cy2, cx1:cx2]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV).reshape(-1, 3)
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).reshape(-1, 3)
    grass = (hsv[:, 0] >= 35) & (hsv[:, 0] <= 85) & (hsv[:, 1] > 50) & (hsv[:, 2] > 40)
    px = lab[~grass]
    if len(px) < max(4, 0.15 * len(lab)):
        px = lab  # camisa verde (ou recorte só de grama): usa tudo
    return np.median(px, axis=0).astype(np.float32)


class TeamClassifier:
    """Agrupa jogadores em 2 equipes pela cor da camisa."""

    def __init__(self):
        self.centers: np.ndarray | None = None
        self.colors: list[tuple[int, int, int]] = [(255, 255, 255), (0, 0, 255)]

    @property
    def fitted(self) -> bool:
        return self.centers is not None

    def fit(self, feats: list[np.ndarray]) -> None:
        data = np.stack(feats).astype(np.float32) * LAB_WEIGHTS
        crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.2)
        _, _, centers = cv2.kmeans(data, 2, None, crit, 10, cv2.KMEANS_PP_CENTERS)
        # ordem estável entre execuções: equipe A = camisa mais clara
        self.centers = centers[np.argsort(-centers[:, 0])]
        lab = (self.centers / LAB_WEIGHTS).clip(0, 255).astype(np.uint8).reshape(1, 2, 3)
        self.colors = [tuple(int(c) for c in v) for v in cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)[0]]

    def margins(self, frame: np.ndarray, det: Detections, names: list[str]) -> np.ndarray:
        """Margem de cada jogador de linha: (d_B − d_A) / (d_A + d_B), em [-1, 1].

        Positiva = mais perto da cor da equipe A. NaN para bola, árbitro, goleiro ou recorte inválido.
        """
        m = np.full(len(det), np.nan)
        if not self.fitted:
            return m
        for i, c in enumerate(det.class_id):
            if class_name(names, int(c)) == "player":
                f = jersey_feature(frame, det.xyxy[i])
                if f is not None:
                    d = np.linalg.norm(self.centers - f * LAB_WEIGHTS, axis=1)
                    m[i] = float((d[1] - d[0]) / (d[0] + d[1] + 1e-6))
        return m

    def predict(self, frame: np.ndarray, det: Detections, names: list[str]) -> np.ndarray:
        """Equipe (0/1) de cada detecção, só pelo quadro atual; -1 para bola, árbitro ou indefinido.

        No vídeo a equipe é decidida por track (`TeamVoter`); isto é o voto de um quadro.
        """
        m = self.margins(frame, det, names)
        teams = np.where(np.isfinite(m), np.where(m >= 0, 0, 1), -1).astype(int)
        return assign_goalkeepers(det, names, teams)


def assign_goalkeepers(det: Detections, names: list[str], teams: np.ndarray) -> np.ndarray:
    """Goleiro usa uniforme diferente: vai para a equipe cujos jogadores estão, em média,
    mais perto dele no eixo horizontal da imagem (ele fica no lado da sua equipe)."""
    teams = teams.copy()
    cx = (det.xyxy[:, 0] + det.xyxy[:, 2]) / 2
    means = [cx[teams == t].mean() if (teams == t).any() else None for t in (0, 1)]
    for i, c in enumerate(det.class_id):
        if class_name(names, int(c)) == "goalkeeper":
            opts = [(abs(cx[i] - mu), t) for t, mu in enumerate(means) if mu is not None]
            if opts:
                teams[i] = min(opts)[1]
    return teams


class PossessionTracker:
    """Posse de bola: o jogador mais próximo da bola define a equipe.

    Com a homografia, a distância é em metros, entre a bola e os pés do jogador no campo
    (`enter_m`); sem ela, em px até a caixa do jogador (`max_dist`), o que pesa diferente
    perto e longe da câmera. Histerese: quem já está com a bola só a perde quando se
    afasta mais que `exit_factor` × o limiar de entrada (evita alternar entre dois
    jogadores colados).

    A posse fica com a última equipe que teve a bola. Ela só troca quando o modelo
    vê a outra equipe com a bola por pelo menos `min_seconds` segundos seguidos
    (evita trocas por ruído). Enquanto a bola não é identificada (ou está longe de
    todos), a posse continua com a última equipe e a contagem da troca fica pausada.
    A contagem só zera quando a equipe com a posse volta a ser vista com a bola.
    Antes da primeira posse, o tempo não é contado para ninguém.
    """

    def __init__(self, max_dist: float, min_seconds: float, enter_m: float = 2.0, exit_factor: float = 1.5):
        self.max_dist = max_dist
        self.enter_m, self.exit_factor = enter_m, exit_factor
        self.min_seconds = max(0.0, min_seconds)
        self.team = -1
        self.candidate, self.streak = -1, 0.0  # equipe desafiante e segundos seguidos com a bola
        self.seconds = [0.0, 0.0]
        self.holder: int | None = None      # índice da detecção com a bola neste quadro
        self.holder_tid: int | None = None  # track_id de quem está com a bola (histerese)

    def update(self, det: Detections, teams: np.ndarray, names: list[str], dt: float,
               tids: np.ndarray | None = None, pitch: np.ndarray | None = None) -> int:
        """Atualiza com um quadro analisado; devolve a equipe junto à bola (-1 se ninguém).

        `tids` = track_id de cada detecção (-1 = sem); `pitch` = posição (m) de cada detecção.
        """
        self.holder = None
        near = -1
        is_ball = np.array([class_name(names, int(c)) == "ball" for c in det.class_id], bool)
        has_team = teams >= 0
        if is_ball.any() and has_team.any():
            b = np.flatnonzero(is_ball)[np.argmax(det.confidence[is_ball])]
            idx = np.flatnonzero(has_team)
            metric = pitch is not None and np.isfinite(pitch[b]).all()
            if metric:
                d = np.linalg.norm(pitch[idx] - pitch[b], axis=1)
                d[~np.isfinite(d)] = np.inf
                enter = self.enter_m
            else:
                bx, by = (det.xyxy[b, 0] + det.xyxy[b, 2]) / 2, (det.xyxy[b, 1] + det.xyxy[b, 3]) / 2
                boxes = det.xyxy[idx]
                # distância do centro da bola até a caixa do jogador (0 se estiver dentro)
                dx = np.maximum.reduce([boxes[:, 0] - bx, np.zeros(len(idx)), bx - boxes[:, 2]])
                dy = np.maximum.reduce([boxes[:, 1] - by, np.zeros(len(idx)), by - boxes[:, 3]])
                d = np.hypot(dx, dy)
                enter = self.max_dist
            j = None
            if self.holder_tid is not None and tids is not None:
                same = np.flatnonzero(tids[idx] == self.holder_tid)
                if len(same) and d[same[0]] <= enter * self.exit_factor:
                    j = int(same[0])  # quem tinha a bola continua com ela
            if j is None:
                k = int(np.argmin(d))
                j = k if d[k] <= enter else None
            if j is not None:
                self.holder = int(idx[j])
                near = int(teams[self.holder])
        self.holder_tid = (int(tids[self.holder]) if self.holder is not None and tids is not None
                           and tids[self.holder] >= 0 else None)
        if near >= 0:
            if self.team < 0:
                self.team = near  # primeira posse: assume na hora
            elif near == self.team:
                self.candidate, self.streak = -1, 0.0
            else:
                if near == self.candidate:
                    self.streak += dt
                else:
                    self.candidate, self.streak = near, dt
                if self.streak >= self.min_seconds - 1e-9:
                    self.team = near
                    self.candidate, self.streak = -1, 0.0
        if self.team >= 0:
            self.seconds[self.team] += dt
        return near

    def percentages(self) -> list[float]:
        total = sum(self.seconds)
        return [100 * s / total for s in self.seconds] if total > 0 else [0.0, 0.0]


def fmt_time(seconds: float) -> str:
    m, s = divmod(int(round(seconds)), 60)
    return f"{m:02d}:{s:02d}"


def draw_possession_panel(img: np.ndarray, tracker: PossessionTracker, colors: list) -> None:
    """Painel no canto inferior esquerdo: tempo e % de posse de cada equipe."""
    H = img.shape[0]
    s = H / 1080
    font = cv2.FONT_HERSHEY_SIMPLEX
    m, pw, ph = int(20 * s), int(430 * s), int(165 * s)
    x0, y0 = m, H - m - ph
    roi = img[y0:y0 + ph, x0:x0 + pw]
    roi[:] = cv2.addWeighted(roi, 0.35, np.full_like(roi, 20), 0.65, 0)
    t1, t2 = max(1, int(2 * s)), max(1, int(1.5 * s))
    cv2.putText(img, "POSSE DE BOLA", (x0 + int(14 * s), y0 + int(32 * s)), font, 0.75 * s,
                (255, 255, 255), t1, cv2.LINE_AA)
    pct = tracker.percentages()
    has_data = sum(tracker.seconds) > 0
    for t in (0, 1):
        ry = y0 + int((68 + 38 * t) * s)
        sw = int(22 * s)
        cv2.rectangle(img, (x0 + int(14 * s), ry - sw), (x0 + int(14 * s) + sw, ry), colors[t], -1)
        cv2.rectangle(img, (x0 + int(14 * s), ry - sw), (x0 + int(14 * s) + sw, ry), (255, 255, 255), 1)
        label = TEAM_NAMES[t] + ("  <" if tracker.team == t else "")
        cv2.putText(img, label, (x0 + int(46 * s), ry - int(3 * s)), font, 0.7 * s,
                    (255, 255, 255), t2, cv2.LINE_AA)
        cv2.putText(img, fmt_time(tracker.seconds[t]), (x0 + int(225 * s), ry - int(3 * s)), font,
                    0.7 * s, (255, 255, 255), t2, cv2.LINE_AA)
        p = f"{pct[t]:.0f}%" if has_data else "--"
        (tw, _), _ = cv2.getTextSize(p, font, 0.8 * s, t1)
        cv2.putText(img, p, (x0 + pw - int(14 * s) - tw, ry - int(2 * s)), font, 0.8 * s,
                    (255, 255, 255), t1, cv2.LINE_AA)
    # barra dividida pela porcentagem
    bx1, bx2 = x0 + int(14 * s), x0 + pw - int(14 * s)
    by1, by2 = y0 + ph - int(36 * s), y0 + ph - int(18 * s)
    if has_data:
        split = bx1 + int((bx2 - bx1) * pct[0] / 100)
        cv2.rectangle(img, (bx1, by1), (split, by2), colors[0], -1)
        cv2.rectangle(img, (split, by1), (bx2, by2), colors[1], -1)
    else:
        cv2.rectangle(img, (bx1, by1), (bx2, by2), (90, 90, 90), -1)
    cv2.rectangle(img, (bx1, by1), (bx2, by2), (255, 255, 255), 1)


def calibrate_teams(cap, detect, start: int, end: int, n_frames: int, names: list[str]) -> TeamClassifier:
    """Amostra quadros espalhados no trecho, coleta cores de camisa e ajusta o k-means."""
    feats = []
    for i in np.unique(np.linspace(start, end - 1, max(1, n_frames)).astype(int)):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, frame = cap.read()
        if not ok:
            continue
        det = detect(frame)
        for box, cid in zip(det.xyxy, det.class_id):
            if class_name(names, int(cid)) == "player":
                f = jersey_feature(frame, box)
                if f is not None:
                    feats.append(f)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    clf = TeamClassifier()
    if len(feats) >= 6:
        clf.fit(feats)
    return clf


# --------------------------------------------------------------------------- #
# Campo e homografia
# --------------------------------------------------------------------------- #
# Modelo de pontos-chave do campo Soccana (YOLO11n-pose, 29 pontos, treinado no
# SoccerNet-Calibration): https://huggingface.co/Adit-jain/Soccana_Keypoint
PITCH_HF_REPO = "Adit-jain/Soccana_Keypoint"
PITCH_HF_FILE = "Model/weights/best.pt"

# Campo FIFA padrão em metros. x = comprimento (0 = linha de fundo da esquerda da
# imagem), y = largura (0 = linha lateral do fundo da imagem, "top" no modelo).
# Campos reais variam de tamanho; as coordenadas saem nesse campo de referência.
PITCH_LENGTH, PITCH_WIDTH = 105.0, 68.0
PENALTY_BOX_W, PENALTY_BOX_L = 40.32, 16.5
GOAL_BOX_W, GOAL_BOX_L = 18.32, 5.5
CENTRE_CIRCLE_R, PENALTY_SPOT = 9.15, 11.0


def pitch_vertices() -> np.ndarray:
    """Posição no campo (m) de cada um dos 29 pontos-chave, na ordem de saída do modelo Soccana.

    "pt1" é o ponto na linha de fundo e "pt2" o ponto na linha da área. Os pontos
    10 e 26 são o vértice da meia-lua (marca do pênalti + raio de 9,15 m).
    """
    L, W = PITCH_LENGTH, PITCH_WIDTH
    pb1, pb2 = (W - PENALTY_BOX_W) / 2, (W + PENALTY_BOX_W) / 2
    gb1, gb2 = (W - GOAL_BOX_W) / 2, (W + GOAL_BOX_W) / 2
    arc = PENALTY_SPOT + CENTRE_CIRCLE_R
    r = CENTRE_CIRCLE_R
    return np.array([
        (0, 0),                                   # 0  sideline_top_left
        (0, pb1), (PENALTY_BOX_L, pb1),           # 1  big_rect_left_top_pt1, 2 pt2
        (0, pb2), (PENALTY_BOX_L, pb2),           # 3  big_rect_left_bottom_pt1, 4 pt2
        (0, gb1), (GOAL_BOX_L, gb1),              # 5  small_rect_left_top_pt1, 6 pt2
        (0, gb2), (GOAL_BOX_L, gb2),              # 7  small_rect_left_bottom_pt1, 8 pt2
        (0, W),                                   # 9  sideline_bottom_left
        (arc, W / 2),                             # 10 left_semicircle_right
        (L / 2, 0), (L / 2, W),                   # 11 center_line_top, 12 center_line_bottom
        (L / 2, W / 2 - r), (L / 2, W / 2 + r),   # 13 center_circle_top, 14 center_circle_bottom
        (L / 2, W / 2),                           # 15 field_center
        (L, 0),                                   # 16 sideline_top_right
        (L, pb1), (L - PENALTY_BOX_L, pb1),       # 17 big_rect_right_top_pt1, 18 pt2
        (L, pb2), (L - PENALTY_BOX_L, pb2),       # 19 big_rect_right_bottom_pt1, 20 pt2
        (L, gb1), (L - GOAL_BOX_L, gb1),          # 21 small_rect_right_top_pt1, 22 pt2
        (L, gb2), (L - GOAL_BOX_L, gb2),          # 23 small_rect_right_bottom_pt1, 24 pt2
        (L, W),                                   # 25 sideline_bottom_right
        (L - arc, W / 2),                         # 26 right_semicircle_left
        (L / 2 - r, W / 2), (L / 2 + r, W / 2),   # 27 center_circle_left, 28 center_circle_right
    ], np.float32)


PITCH_VERTICES = pitch_vertices()
N_PITCH_KEYPOINTS = len(PITCH_VERTICES)


def download_pitch_weights() -> str:
    """Baixa o best.pt do Soccana do Hugging Face (fica em cache após a 1ª vez)."""
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        sys.exit("Instale huggingface_hub ou informe --pitch-weights com o caminho do .pt")
    print(f"[campo] baixando {PITCH_HF_FILE} de {PITCH_HF_REPO}")
    return hf_hub_download(PITCH_HF_REPO, PITCH_HF_FILE)


class PitchKeypointModel:
    """Detecta os 29 pontos-chave do campo com o modelo Soccana (YOLO11-pose, ultralytics)."""

    def __init__(self, weights: str | None, device: str | None, imgsz: int = 640):
        try:
            from ultralytics import YOLO
        except ImportError:
            sys.exit("--pitch requer o pacote 'ultralytics': pip install ultralytics")
        path = weights or download_pitch_weights()
        print(f"[campo] carregando {path}")
        self.model = YOLO(path)
        self.device = device
        self.imgsz = imgsz

    def __call__(self, frame_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Devolve (29, 2) posições em px e (29,) confianças; confiança 0 = ponto não encontrado."""
        xy = np.zeros((N_PITCH_KEYPOINTS, 2), np.float32)
        conf = np.zeros(N_PITCH_KEYPOINTS, np.float32)
        kw = {"device": self.device} if self.device else {}
        r = self.model(frame_bgr, imgsz=self.imgsz, verbose=False, **kw)[0]
        if r.keypoints is None or len(r.keypoints) == 0:
            return xy, conf
        # o modelo detecta o campo como um único objeto; fica com a detecção mais confiável
        k = int(np.argmax(r.boxes.conf.cpu().numpy())) if r.boxes is not None and len(r.boxes) else 0
        pts = r.keypoints.xy[k].cpu().numpy()
        c = r.keypoints.conf[k].cpu().numpy() if r.keypoints.conf is not None else np.ones(len(pts))
        n = min(N_PITCH_KEYPOINTS, len(pts))
        xy[:n], conf[:n] = pts[:n], c[:n]
        return xy, drop_border_keypoints(xy, conf, frame_bgr.shape[1], frame_bgr.shape[0])


def drop_border_keypoints(xy: np.ndarray, conf: np.ndarray, w: int, h: int, margin: float = 3.0) -> np.ndarray:
    """Zera a confiança de pontos colados na borda da imagem.

    O modelo prende na borda os pontos que caem fora do quadro, muitas vezes com
    confiança alta; usá-los distorce a homografia.
    """
    edge = (xy[:, 0] <= margin) | (xy[:, 1] <= margin) | (xy[:, 0] >= w - 1 - margin) | (xy[:, 1] >= h - 1 - margin)
    return np.where(edge, 0.0, conf).astype(np.float32)


# Pontos mal definidos pelo modelo (vértice da meia-lua e tangentes do círculo central)
# pesam menos no ajuste da homografia.
PITCH_KP_WEIGHT = np.ones(N_PITCH_KEYPOINTS, np.float64)
PITCH_KP_WEIGHT[[10, 13, 14, 26, 27, 28]] = 0.5


def project_h(H: np.ndarray, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Aplica H a pontos (N, 2); devolve (N, 2) projetados e (N,) componente w (w <= 0 = além do horizonte)."""
    p = np.c_[pts, np.ones(len(pts))] @ H.T
    w = p[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        return p[:, :2] / w[:, None], w


def weighted_homography(src: np.ndarray, dst: np.ndarray, weights: np.ndarray) -> np.ndarray | None:
    """Homografia src -> dst por DLT ponderado, com normalização de Hartley."""
    def normalizer(p: np.ndarray) -> np.ndarray:
        c = p.mean(0)
        s = np.sqrt(2) / max(np.linalg.norm(p - c, axis=1).mean(), 1e-9)
        return np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1]])

    Ts, Td = normalizer(src), normalizer(dst)
    a = (np.c_[src, np.ones(len(src))] @ Ts.T)[:, :2]
    b = (np.c_[dst, np.ones(len(dst))] @ Td.T)[:, :2]
    x, y, u, v = a[:, 0], a[:, 1], b[:, 0], b[:, 1]
    z, o = np.zeros_like(x), np.ones_like(x)
    A = np.concatenate([np.stack([-x, -y, -o, z, z, z, u * x, u * y, u], 1),
                        np.stack([z, z, z, -x, -y, -o, v * x, v * y, v], 1)])
    A *= np.sqrt(np.tile(weights, 2))[:, None]
    H = np.linalg.inv(Td) @ np.linalg.svd(A)[2][-1].reshape(3, 3) @ Ts
    if not np.isfinite(H).all() or abs(np.linalg.det(H)) < 1e-15:
        return None
    return H


class CameraMotion:
    """Movimento da câmera entre quadros analisados seguidos, como homografia px -> px.

    A câmera de transmissão gira e dá zoom em torno de um ponto fixo, então o
    movimento de toda a imagem (gramado e arquibancada) é uma homografia. Usa
    fluxo óptico (Lucas-Kanade, ida e volta) fora das caixas dos atletas, que se
    movem por conta própria, e RANSAC para descartar o placar e outros elementos fixos.
    """

    def __init__(self, width: int = 960):
        self.width = width
        self.prev: np.ndarray | None = None
        self.prev_mask: np.ndarray | None = None

    def __call__(self, frame: np.ndarray, boxes: np.ndarray) -> np.ndarray | None:
        s = min(1.0, self.width / frame.shape[1])
        small = cv2.resize(frame, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else frame
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        mask = np.full(gray.shape, 255, np.uint8)
        for x1, y1, x2, y2 in np.asarray(boxes, np.float64).reshape(-1, 4) * s:
            pad = 0.15 * (y2 - y1)
            mask[max(0, int(y1 - pad)):int(y2 + pad) + 1, max(0, int(x1 - pad)):int(x2 + pad) + 1] = 0
        M = None
        if self.prev is not None and self.prev.shape == gray.shape:
            M = self._estimate(self.prev, gray, self.prev_mask, s)
        self.prev, self.prev_mask = gray, mask
        return M

    @staticmethod
    def _estimate(prev: np.ndarray, cur: np.ndarray, mask: np.ndarray, s: float) -> np.ndarray | None:
        p0 = cv2.goodFeaturesToTrack(prev, 800, 0.01, 8, mask=mask, blockSize=7)
        if p0 is None or len(p0) < 30:
            return None
        lk = dict(winSize=(21, 21), maxLevel=3,
                  criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
        p1, st, _ = cv2.calcOpticalFlowPyrLK(prev, cur, p0, None, **lk)
        p0b, stb, _ = cv2.calcOpticalFlowPyrLK(cur, prev, p1, None, **lk)
        ok = (st.ravel() == 1) & (stb.ravel() == 1) & (np.linalg.norm((p0 - p0b).reshape(-1, 2), axis=1) < 0.7)
        if ok.sum() < 30:
            return None
        Ms, inl = cv2.findHomography(p0[ok], p1[ok], cv2.RANSAC, 1.0)
        if Ms is None or inl.sum() < max(25, 0.5 * ok.sum()):
            return None
        S = np.diag([s, s, 1.0])
        return np.linalg.inv(S) @ Ms @ S


class PitchMapper:
    """Homografia quadro -> campo (metros), estável entre quadros.

    A cada quadro analisado:
      1. prevê a homografia pelo movimento da câmera (fluxo óptico): H_pred = H_ant · M⁻¹;
      2. ajusta H_obs nos pontos-chave do modelo (RANSAC + DLT ponderado pela confiança);
      3. valida H_obs: erro de reprojeção, horizonte, orientação, área visível e
         coerência com H_pred (salto máximo em metros);
      4. funde H_obs com H_pred (`smooth` = peso da previsão). Sem observação completa,
         corrige a previsão com os pontos visíveis (translação/similaridade na imagem)
         ou segue só com H_pred, por até `flow_max_age` s desde a última observação;
         sem fluxo nem pontos, mantém a última H por até `max_age` s.
    Se a observação for rejeitada por salto `reset_after` vezes seguidas, a previsão
    é considerada perdida e a observação é aceita direto (ressincroniza).
    """

    def __init__(self, model: PitchKeypointModel, kp_conf: float, max_age: float, *,
                 ransac_thr: float = 2.0, max_reproj: float = 2.0, max_jump: float = 3.0,
                 smooth: float = 0.5, flow: bool = True, flow_max_age: float = 10.0,
                 reset_after: int = 3):
        self.model = model
        self.kp_conf = kp_conf
        self.max_age = max_age
        self.ransac_thr = ransac_thr
        self.max_reproj = max_reproj
        self.max_jump = max_jump
        self.smooth = smooth
        self.flow_max_age = flow_max_age
        self.reset_after = reset_after
        self.motion = CameraMotion() if flow else None
        self.H: np.ndarray | None = None
        self.age = float("inf")   # s desde a última observação aceita
        self.hold = 0.0           # s sem nenhuma atualização (nem fluxo)
        self.n_jump_rejects = 0   # observações seguidas rejeitadas por salto
        self.img_size = (1, 1)
        self._ref = np.zeros((0, 2))
        self.fresh = False        # observação aceita neste quadro
        self.source = "none"      # none | obs | fused | partial | flow | hold
        self.rejected = ""        # motivo da rejeição da observação deste quadro
        self.n_inliers = 0
        self.reproj = float("nan")
        self.jump = float("nan")  # distância (m) entre H_obs e a previsão
        self.kp_xy = np.zeros((N_PITCH_KEYPOINTS, 2), np.float32)
        self.kp_mask = np.zeros(N_PITCH_KEYPOINTS, bool)

    @property
    def valid(self) -> bool:
        return self.H is not None

    @property
    def n_points(self) -> int:
        return int(self.kp_mask.sum())

    def update(self, frame: np.ndarray, dt: float, boxes: np.ndarray | None = None,
               kp: tuple[np.ndarray, np.ndarray] | None = None, skip_kp: bool = False) -> None:
        """`kp` = pontos-chave já calculados (ex.: em outra thread); `skip_kp` = não roda o modelo
        de pontos neste quadro (a homografia segue pelo fluxo óptico)."""
        h, w = frame.shape[:2]
        if self.img_size != (w, h):
            self.img_size = (w, h)
            gx, gy = np.meshgrid(np.linspace(0.05, 0.95, 6) * w, np.linspace(0.45, 1.0, 4) * h)
            self._ref = np.stack([gx.ravel(), gy.ravel()], 1)
        M = self.motion(frame, np.zeros((0, 4)) if boxes is None else boxes) if self.motion else None
        H_pred = None
        if self.H is not None and M is not None:
            H_pred = self._normalize(self.H @ np.linalg.inv(M))
            if self._implausible(H_pred):
                H_pred = None

        if skip_kp:
            xy, conf = np.zeros((N_PITCH_KEYPOINTS, 2), np.float32), np.zeros(N_PITCH_KEYPOINTS, np.float32)
        else:
            xy, conf = kp if kp is not None else self.model(frame)
        self.kp_xy, self.kp_mask = xy, conf >= self.kp_conf
        H_obs = self._observe(xy, conf)
        self.jump = float("nan")
        if H_obs is not None and H_pred is not None:
            self.jump = self._distance(H_obs, H_pred)
            if not self.jump <= self.max_jump:
                self.n_jump_rejects += 1
                if self.n_jump_rejects < self.reset_after:
                    H_obs, self.rejected = None, "salto"
                else:
                    H_pred = None  # previsão perdida: ressincroniza na observação

        self.fresh = H_obs is not None
        if H_obs is not None:
            if H_pred is not None and self.smooth > 0:
                self.H, self.source = self._blend(H_pred, H_obs, self.smooth), "fused"
            else:
                self.H, self.source = H_obs, "obs"
            self.age = self.hold = 0.0
            self.n_jump_rejects = 0
        else:
            alive = self.age + dt <= self.flow_max_age
            # previsão pelo fluxo; se o fluxo falhou (movimento brusco), a última H
            base = H_pred if H_pred is not None else self.H
            H_corr = self._correct(base, xy) if base is not None and alive else None
            self.age += dt
            if H_corr is not None:
                if H_pred is not None and self.smooth > 0:
                    H_corr = self._blend(H_pred, H_corr, self.smooth)
                self.H, self.source = H_corr, "partial"
                self.hold = 0.0
            elif H_pred is not None and alive:
                self.H, self.source = H_pred, "flow"
                self.hold = 0.0
            else:
                self.hold += dt
                # com fluxo funcionando mas vencido, a H congelada estaria errada: descarta
                if self.H is not None and H_pred is None and self.hold <= self.max_age:
                    self.source = "hold"
                else:
                    self.H, self.source = None, "none"

    def _correct(self, H_base: np.ndarray, xy: np.ndarray) -> np.ndarray | None:
        """Corrige H_base com os poucos pontos-chave visíveis (menos de 4, ou alinhados).

        Projeta os pontos do campo na imagem por H_base e ajusta uma transformação de
        baixa ordem na imagem até as posições detectadas: translação (1 ponto) ou
        similaridade (2+ pontos: translação, escala e rotação). Cobre a deriva do
        fluxo óptico e as falhas dele em movimentos bruscos da câmera.
        """
        m = self.kp_mask
        if not m.any():
            return None
        pred, _ = project_h(np.linalg.inv(H_base), PITCH_VERTICES[m].astype(np.float64))
        obs = xy[m].astype(np.float64)
        if not np.isfinite(pred).all():
            return None
        tol = 0.01 * self.img_size[0]
        if len(obs) == 1:
            S = np.c_[np.eye(2), obs[0] - pred[0]]
        else:
            method = cv2.RANSAC if len(obs) >= 3 else cv2.LMEDS
            S, _ = cv2.estimateAffinePartial2D(pred, obs, method=method, ransacReprojThreshold=tol)
            if S is None:
                return None
            fit = pred @ S[:, :2].T + S[:, 2]
            if np.median(np.linalg.norm(fit - obs, axis=1)) > tol:
                return None
            scale = np.sqrt(abs(np.linalg.det(S[:, :2])))
            if not 0.67 <= scale <= 1.5 or abs(np.arctan2(S[1, 0], S[0, 0])) > np.radians(10):
                return None
        H = self._normalize(H_base @ np.linalg.inv(np.vstack([S, [0, 0, 1]])))
        return None if self._implausible(H) else H

    def _observe(self, xy: np.ndarray, conf: np.ndarray) -> np.ndarray | None:
        """Ajusta e valida a homografia dos pontos-chave deste quadro; None se não servir."""
        self.rejected, self.n_inliers, self.reproj = "", 0, float("nan")
        m = self.kp_mask
        if m.sum() < 4:
            self.rejected = "poucos pontos" if m.any() else "sem pontos"
            return None
        src = xy[m].astype(np.float64)
        dst = PITCH_VERTICES[m].astype(np.float64)
        wts = conf[m].astype(np.float64) * PITCH_KP_WEIGHT[m]
        # pontos quase alinhados (ex.: só a linha do meio) dão homografia degenerada
        if cv2.contourArea(cv2.convexHull(dst.astype(np.float32))) < 20.0:
            self.rejected = "pontos alinhados"
            return None
        inl = np.ones(len(src), bool)
        if len(src) >= 5:
            H0, mask = cv2.findHomography(src, dst, cv2.RANSAC, self.ransac_thr)
            if H0 is None:
                self.rejected = "ransac"
                return None
            inl = mask.ravel().astype(bool)
            if inl.sum() < 4:
                self.rejected = "ransac"
                return None
            if cv2.contourArea(cv2.convexHull(dst[inl].astype(np.float32))) < 20.0:
                self.rejected = "pontos alinhados"  # ex.: só a linha do meio sobrou como consenso
                return None
        H = weighted_homography(src[inl], dst[inl], wts[inl])
        if H is None:
            self.rejected = "degenerada"
            return None
        H = self._normalize(H)
        err = np.linalg.norm(project_h(H, src[inl])[0] - dst[inl], axis=1)
        self.n_inliers, self.reproj = int(inl.sum()), float(err.mean())
        if not self.reproj <= self.max_reproj:
            self.rejected = "reprojeção"
            return None
        why = self._implausible(H)
        if why:
            self.rejected = why
            return None
        return H

    def _normalize(self, H: np.ndarray) -> np.ndarray:
        """Escala H para w = 1 no centro da base da imagem (o gramado fica com w > 0)."""
        w, h = self.img_size
        return H / (H[2] @ [w / 2, h, 1.0])

    def _implausible(self, H: np.ndarray) -> str:
        """Motivo para descartar H como fisicamente impossível; '' se plausível."""
        w, h = self.img_size
        quad = np.array([[0, h], [w, h], [w, 0.5 * h], [0, 0.5 * h]], np.float64)
        p, z = project_h(H, quad)
        if not np.isfinite(p).all() or (z <= 0).any():
            return "horizonte"
        # sem espelhamento: imagem e campo têm x para a direita e y para baixo (câmera no lado y = W)
        c = np.array([[w / 2, 0.75 * h], [w / 2 + 1, 0.75 * h], [w / 2, 0.75 * h + 1]])
        q, _ = project_h(H, c)
        a, b = q[1] - q[0], q[2] - q[0]
        if a[0] * b[1] - a[1] * b[0] <= 0:
            return "espelhada"
        area = cv2.contourArea(p.astype(np.float32))
        if not 30.0 <= area <= 4 * PITCH_LENGTH * PITCH_WIDTH:
            return "área visível"
        m = 40.0
        if ((p[:, 0] < -m) | (p[:, 0] > PITCH_LENGTH + m) | (p[:, 1] < -m) | (p[:, 1] > PITCH_WIDTH + m)).any():
            return "fora do campo"
        return ""

    def _ref_pairs(self, Ha: np.ndarray, Hb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Pontos de referência do gramado projetados pelas duas homografias (só os válidos em ambas)."""
        pa, za = project_h(Ha, self._ref)
        pb, zb = project_h(Hb, self._ref)
        m = 30.0
        ok = (za > 0) & (zb > 0)
        for p in (pa, pb):
            ok &= (p[:, 0] > -m) & (p[:, 0] < PITCH_LENGTH + m) & (p[:, 1] > -m) & (p[:, 1] < PITCH_WIDTH + m)
        return self._ref[ok], pa[ok], pb[ok]

    def _distance(self, Ha: np.ndarray, Hb: np.ndarray) -> float:
        """Distância média (m) entre as projeções do gramado visível pelas duas homografias."""
        _, pa, pb = self._ref_pairs(Ha, Hb)
        return float(np.linalg.norm(pa - pb, axis=1).mean()) if len(pa) >= 4 else float("inf")

    def _blend(self, H_pred: np.ndarray, H_obs: np.ndarray, w_pred: float) -> np.ndarray:
        """Média ponderada das duas homografias, feita no espaço do campo sobre pontos de referência."""
        img, pa, pb = self._ref_pairs(H_pred, H_obs)
        if len(img) < 6:
            return H_obs
        H, _ = cv2.findHomography(img, w_pred * pa + (1 - w_pred) * pb, 0)
        if H is None or not np.isfinite(H).all():
            return H_obs
        return self._normalize(H)

    def to_pitch(self, pts: np.ndarray) -> np.ndarray | None:
        """Converte pontos (N, 2) em px para metros no campo; None sem homografia."""
        if self.H is None:
            return None
        if len(pts) == 0:
            return np.zeros((0, 2), np.float32)
        return cv2.perspectiveTransform(pts.reshape(-1, 1, 2).astype(np.float32), self.H).reshape(-1, 2)


def anchor_points(det: Detections, names: list[str]) -> np.ndarray:
    """Ponto de cada detecção que toca o gramado: a base da caixa (pés das pessoas, contato da bola).

    A bola no alto continua projetada no gramado atrás dela; `BallTracker` marca esses casos
    (`ball_aerial`) e, com a bola no pé de alguém, a posição passa a ser a dos pés dele.
    """
    x1, y1, x2, y2 = det.xyxy.T
    return np.stack([(x1 + x2) / 2, y2], axis=1).astype(np.float32)


def pitch_lines() -> list[np.ndarray]:
    """Linhas do campo de referência (m) como polilinhas densas, para desenhar na imagem."""
    L, W = PITCH_LENGTH, PITCH_WIDTH

    def seg(a, b, n=24):
        return np.linspace(a, b, n)

    def poly(*pts):
        return np.concatenate([seg(pts[i], pts[i + 1]) for i in range(len(pts) - 1)])

    def arc(c, r, t0, t1, n=48):
        t = np.linspace(t0, t1, n)
        return np.stack([c[0] + r * np.cos(t), c[1] + r * np.sin(t)], 1)

    pb1, pb2 = (W - PENALTY_BOX_W) / 2, (W + PENALTY_BOX_W) / 2
    gb1, gb2 = (W - GOAL_BOX_W) / 2, (W + GOAL_BOX_W) / 2
    t = np.arccos((PENALTY_BOX_L - PENALTY_SPOT) / CENTRE_CIRCLE_R)  # meia-lua fora da área
    return [
        poly((0, 0), (L, 0), (L, W), (0, W), (0, 0)),
        seg((L / 2, 0), (L / 2, W)),
        arc((L / 2, W / 2), CENTRE_CIRCLE_R, 0, 2 * np.pi, 96),
        poly((0, pb1), (PENALTY_BOX_L, pb1), (PENALTY_BOX_L, pb2), (0, pb2)),
        poly((L, pb1), (L - PENALTY_BOX_L, pb1), (L - PENALTY_BOX_L, pb2), (L, pb2)),
        poly((0, gb1), (GOAL_BOX_L, gb1), (GOAL_BOX_L, gb2), (0, gb2)),
        poly((L, gb1), (L - GOAL_BOX_L, gb1), (L - GOAL_BOX_L, gb2), (L, gb2)),
        arc((PENALTY_SPOT, W / 2), CENTRE_CIRCLE_R, -t, t),
        arc((L - PENALTY_SPOT, W / 2), CENTRE_CIRCLE_R, np.pi - t, np.pi + t),
    ]


PITCH_LINES = pitch_lines()
# Cor (BGR) das linhas projetadas conforme a origem da homografia no quadro
PITCH_SOURCE_COLORS = {"obs": (0, 255, 0), "fused": (0, 255, 0), "partial": (255, 255, 0),
                       "flow": (0, 220, 255), "hold": (0, 0, 255)}


def draw_pitch_keypoints(img: np.ndarray, mapper: PitchMapper) -> None:
    """Marca os pontos-chave do campo e desenha as linhas do campo projetadas pela homografia.

    Linhas verdes = homografia observada neste quadro, ciano = fluxo corrigido por
    poucos pontos, amarelas = só fluxo óptico, vermelhas = homografia antiga mantida. Se não coincidirem com as linhas do
    gramado, a homografia está errada.
    """
    if mapper.H is not None:
        Hi = np.linalg.inv(mapper.H)
        color = PITCH_SOURCE_COLORS.get(mapper.source, (255, 255, 255))
        th = max(1, img.shape[0] // 540)
        for line in PITCH_LINES:
            p, z = project_h(Hi, line)
            ok = (z > 0) & np.isfinite(p).all(1) & (np.abs(p) < 1e5).all(1)
            # quebra a polilinha onde há pontos inválidos (além do horizonte)
            for run in np.split(np.arange(len(p)), np.flatnonzero(~ok)):
                run = run[ok[run]]
                if len(run) >= 2:
                    cv2.polylines(img, [p[run].round().astype(np.int32)], False, color, th, cv2.LINE_AA)
        cv2.putText(img, f"homografia: {mapper.source}" + (f" ({mapper.rejected})" if mapper.rejected else ""),
                    (20, img.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, max(0.6, img.shape[0] / 1800),
                    color, max(1, th), cv2.LINE_AA)
    r = max(3, img.shape[0] // 270)
    for i in np.flatnonzero(mapper.kp_mask):
        x, y = map(int, mapper.kp_xy[i])
        cv2.circle(img, (x, y), r, (255, 0, 255), -1, cv2.LINE_AA)
        cv2.putText(img, str(i), (x + r + 2, y - r), cv2.FONT_HERSHEY_SIMPLEX,
                    max(0.4, img.shape[0] / 2700), (255, 0, 255), 1, cv2.LINE_AA)


RADAR_PAD = 3.0  # metros de gramado desenhados fora das linhas


def radar_box(H: int, W: int) -> tuple[int, int, int, int]:
    """Posição e tamanho (x0, y0, largura, altura) do minimapa no canto inferior direito."""
    s = H / 1080
    m, pw, inner = int(20 * s), int(480 * s), int(14 * s)
    title_h, legend_h = int(44 * s), int(34 * s)
    scale = (pw - 2 * inner) / (PITCH_LENGTH + 2 * RADAR_PAD)
    fh = int((PITCH_WIDTH + 2 * RADAR_PAD) * scale)
    ph = title_h + fh + legend_h + inner
    return W - m - pw, H - m - ph, pw, ph


def draw_radar(img: np.ndarray, pts: np.ndarray | None, det: Detections, names: list[str],
               teams: np.ndarray, team_colors: list | None, holder: int | None,
<<<<<<< Updated upstream
               shapes: dict | None = None) -> None:
=======
               flags: np.ndarray | None = None, metrics: dict | None = None) -> None:
>>>>>>> Stashed changes
    """Painel no canto inferior direito com a posição dos atletas no campo (vista de cima).

    `pts` são as posições em metros de cada detecção (None = campo não identificado;
    NaN = posição removida pelo filtro de velocidade). `flags` marca as posições corrigidas
    (interpoladas) pelo filtro, desenhadas com um halo branco.

    Jogadores: círculo na cor da equipe (contorno vermelho = jogador com a bola).
    Goleiros: quadrado na cor da equipe. Árbitros: círculo preto. Bola: círculo amarelo.
    Com `metrics` (indicadores coletivos): contorno do bloco (convex hull) e centroide (X)
    de cada equipe, e a linha de impedimento da equipe que defende.
    """
    H, W = img.shape[:2]
    s = H / 1080
    font = cv2.FONT_HERSHEY_SIMPLEX
    t1, t2 = max(1, int(2 * s)), max(1, int(1.5 * s))
    inner = int(14 * s)                      # margem interna do painel
    title_h = int(44 * s)
    pad = RADAR_PAD
    x0, y0, pw, ph = radar_box(H, W)
    fw = pw - 2 * inner                      # largura do desenho do campo
    scale = fw / (PITCH_LENGTH + 2 * pad)
    fh = int((PITCH_WIDTH + 2 * pad) * scale)
    if x0 < 0 or y0 < 0:
        return
    roi = img[y0:y0 + ph, x0:x0 + pw]
    roi[:] = cv2.addWeighted(roi, 0.35, np.full_like(roi, 20), 0.65, 0)
    cv2.putText(img, "POSICIONAMENTO", (x0 + inner, y0 + int(32 * s)), font, 0.75 * s,
                (255, 255, 255), t1, cv2.LINE_AA)

    fx0, fy0 = x0 + inner, y0 + title_h
    field = img[fy0:fy0 + fh, fx0:fx0 + fw]
    field[:] = cv2.addWeighted(field, 0.25, np.full_like(field, (45, 120, 45)), 0.75, 0)

    def px(p) -> tuple[int, int]:
        return int(fx0 + (p[0] + pad) * scale), int(fy0 + (p[1] + pad) * scale)

    line = (235, 235, 235)
    L, Wd = PITCH_LENGTH, PITCH_WIDTH

    def rect(xa, ya, xb, yb) -> None:
        cv2.rectangle(img, px((xa, ya)), px((xb, yb)), line, 1, cv2.LINE_AA)

    rect(0, 0, L, Wd)
    cv2.line(img, px((L / 2, 0)), px((L / 2, Wd)), line, 1, cv2.LINE_AA)
    for bw, bl in ((PENALTY_BOX_W, PENALTY_BOX_L), (GOAL_BOX_W, GOAL_BOX_L)):
        rect(0, (Wd - bw) / 2, bl, (Wd + bw) / 2)
        rect(L - bl, (Wd - bw) / 2, L, (Wd + bw) / 2)
    rr = int(round(CENTRE_CIRCLE_R * scale))
    cv2.circle(img, px((L / 2, Wd / 2)), rr, line, 1, cv2.LINE_AA)
    # meia-lua: parte do círculo da marca do pênalti que fica fora da área
    half = float(np.degrees(np.arccos((PENALTY_BOX_L - PENALTY_SPOT) / CENTRE_CIRCLE_R)))
    for spot, mid in ((PENALTY_SPOT, 0.0), (L - PENALTY_SPOT, 180.0)):
        c = px((spot, Wd / 2))
        cv2.ellipse(img, c, (rr, rr), 0, mid - half, mid + half, line, 1, cv2.LINE_AA)
        cv2.circle(img, c, max(1, int(1.5 * s)), line, -1, cv2.LINE_AA)

    r = max(3, int(6 * s))
    ref_color = CLASS_COLORS["referee"]
    ball_color = CLASS_COLORS["ball"]

    def marker(c, kind: str, color, ring=(0, 0, 0), ring_w=1) -> None:
        if kind == "goalkeeper":
            cv2.rectangle(img, (c[0] - r, c[1] - r), (c[0] + r, c[1] + r), color, -1)
            cv2.rectangle(img, (c[0] - r, c[1] - r), (c[0] + r, c[1] + r), ring, ring_w)
        elif kind == "ball":
            cv2.circle(img, c, max(2, r - 2), color, -1, cv2.LINE_AA)
            cv2.circle(img, c, max(2, r - 2), (0, 0, 0), 1, cv2.LINE_AA)
        else:
            cv2.circle(img, c, r, color, -1, cv2.LINE_AA)
            cv2.circle(img, c, r, ring, ring_w, cv2.LINE_AA)

    halo_r, halo_w = r + max(2, int(4 * s)), max(1, int(1.5 * s))

    def halo(c) -> None:
        """Anel branco em volta de uma posição corrigida pelo filtro de velocidade."""
        cv2.circle(img, c, halo_r, (255, 255, 255), halo_w, cv2.LINE_AA)

    # legenda da posição corrigida, alinhada à direita na linha do título
    if flags is not None:
        label = "Corrigido"
        (tw, _), _ = cv2.getTextSize(label, font, 0.5 * s, t2)
        tx = x0 + pw - inner - tw
        c = (tx - int(8 * s) - halo_r, y0 + int(26 * s))
        cv2.circle(img, c, r, (150, 150, 150), -1, cv2.LINE_AA)
        halo(c)
        cv2.putText(img, label, (tx, y0 + int(32 * s)), font, 0.5 * s, (255, 255, 255), t2, cv2.LINE_AA)

    # legenda
    ly = y0 + title_h + fh + int(24 * s)
    items = []
    if team_colors:
        items += [("player", team_colors[0], TEAM_NAMES[0]), ("player", team_colors[1], TEAM_NAMES[1])]
    else:
        items += [("player", CLASS_COLORS["player"], "Jogador")]
    items += [("referee", ref_color, "Arbitro"), ("ball", ball_color, "Bola")]
    lx = x0 + inner + r
    for kind, color, label in items:
        marker((lx, ly - int(6 * s)), kind, color, (255, 255, 255) if kind == "referee" else (0, 0, 0))
        cv2.putText(img, label, (lx + r + int(6 * s), ly), font, 0.5 * s, (255, 255, 255), t2, cv2.LINE_AA)
        (tw, _), _ = cv2.getTextSize(label, font, 0.5 * s, t2)
        lx += r + int(6 * s) + tw + int(22 * s) + r

    if pts is None:
        cv2.putText(img, "campo nao identificado", (fx0 + int(10 * s), fy0 + int(26 * s)), font,
                    0.6 * s, (255, 255, 255), t2, cv2.LINE_AA)
        return
<<<<<<< Updated upstream
    # métricas coletivas: área ocupada (hull) e linha de impedimento de cada equipe
    if shapes and team_colors:
        for t, hull in shapes.get("hull", {}).items():
            poly = np.array([px(p) for p in hull], np.int32)
            cv2.polylines(img, [poly], True, team_colors[TEAM_KEYS.index(t)], max(1, int(2 * s)), cv2.LINE_AA)
        for t, x in shapes.get("offside", {}).items():
            a, b = px((x, 0)), px((x, PITCH_WIDTH))
            color = team_colors[TEAM_KEYS.index(t)]
            for k in range(0, 12, 2):  # tracejada
                p1 = (a[0], a[1] + (b[1] - a[1]) * k // 12)
                p2 = (a[0], a[1] + (b[1] - a[1]) * (k + 1) // 12)
                cv2.line(img, p1, p2, color, max(1, int(2 * s)), cv2.LINE_AA)
=======
    if metrics and team_colors:
        for t in (0, 1):
            hull = metrics["_hull"][t]
            if hull is not None:
                poly = np.array([px(p) for p in hull], np.int32).reshape(-1, 1, 2)
                cv2.polylines(img, [poly], True, team_colors[t], max(1, int(2 * s)), cv2.LINE_AA)
            c = metrics["_centroid"][t]
            if c is not None:
                cx, cy = px(c)
                k = max(3, int(6 * s))
                for d in ((k, k), (k, -k)):
                    cv2.line(img, (cx - d[0], cy - d[1]), (cx + d[0], cy + d[1]), team_colors[t],
                             max(1, int(2 * s)), cv2.LINE_AA)
        dfd = metrics["_defending"]
        if dfd >= 0 and np.isfinite(metrics["_offside"][dfd]):
            xo = float(metrics["_offside"][dfd])
            ya, yb = px((xo, 0))[1], px((xo, PITCH_WIDTH))[1]
            xp = px((xo, 0))[0]
            for yy in range(ya, yb, max(4, int(10 * s))):  # tracejada
                cv2.line(img, (xp, yy), (xp, min(yb, yy + max(2, int(5 * s)))), team_colors[dfd],
                         max(1, int(2 * s)), cv2.LINE_AA)
>>>>>>> Stashed changes
    order = sorted(range(len(det)), key=lambda i: class_name(names, int(det.class_id[i])) == "ball")
    for i in order:  # bola por último, por cima dos atletas
        x, y = pts[i]
        if not (-pad <= x <= PITCH_LENGTH + pad and -pad <= y <= PITCH_WIDTH + pad):
            continue
        name = class_name(names, int(det.class_id[i]))
        team = int(teams[i]) if i < len(teams) else -1
        color = team_colors[team] if team >= 0 and team_colors else CLASS_COLORS.get(name, FALLBACK_COLOR)
        ring, ring_w = ((0, 0, 255), 2) if i == holder else \
            (((255, 255, 255), 1) if name == "referee" else ((0, 0, 0), 1))
        c = px((x, y))
        if flags is not None and flags[i] == POS_INTERP:
            halo(c)
        marker(c, name, color, ring, ring_w)


# --------------------------------------------------------------------------- #
# Filtro de velocidade das posições no campo
# --------------------------------------------------------------------------- #
PERSON_CLASSES = ("player", "goalkeeper", "referee")
POS_OK, POS_PENDING, POS_INTERP, POS_REMOVED = 0, 1, 2, 3
POS_FLAG_LABELS = {POS_OK: "", POS_PENDING: "", POS_INTERP: "interpolado", POS_REMOVED: "removido"}


class FrameRecord:
    """Dados de um quadro analisado, guardados até as posições no campo ficarem definitivas."""

    def __init__(self, idx: int, ts: float, det: Detections, teams: np.ndarray,
                 holder: int | None, raw: np.ndarray | None,
                 H: np.ndarray | None = None, poss: int | None = None, pitch_src: str = ""):
        self.idx, self.ts, self.det, self.teams, self.holder = idx, ts, det, teams, holder
        self.H = H        # homografia px -> m deste quadro (campo visível)
        self.poss = poss  # equipe com a posse neste quadro (-1/None = desconhecida)
        self.pitch_src = pitch_src  # origem da homografia (obs, fused, partial, flow, hold, none)
        self.metrics: dict = {}  # métricas coletivas (valores numéricos), para o painel
        self.shapes: dict = {}   # hull de cada equipe e linhas de impedimento, para o minimapa
        self.raw = raw                                   # (N, 2) metros, como saiu da homografia
        self.pts = None if raw is None else raw.copy()   # (N, 2) após o filtro; NaN = removida
        self.flag = np.zeros(len(det), int)
        self.track = np.full(len(det), -1, int)
        self.pending = 0                                 # posições ainda sem decisão
        self.imgs: list[np.ndarray] = []                 # quadros de vídeo à espera deste registro
        self.released = False
<<<<<<< Updated upstream
        self.ball_state = ""      # detectada | prevista (BallTracker) | "" sem bola
        self.ball_aerial = False  # bola provavelmente no alto: projeção no gramado não vale


class ImageTracker:
    """Liga as pessoas de um quadro analisado ao seguinte pela caixa na imagem (track_id).

    Distância entre os pés, em alturas de caixa (`match_dist`), com atribuição gulosa do par mais
    próximo; um track some depois de `max_age` s sem ser visto. Não usa a posição em metros, que é
    justamente o que pode estar errado. O id existe já na detecção, antes da homografia e do filtro
    de velocidade: a equipe é votada por track e a posse usa histerese por jogador.
    """

    def __init__(self, names: list[str], match_dist: float = 1.0, max_age: float = 1.0):
        self.names, self.match_dist, self.max_age = names, match_dist, max_age
        self.tracks: dict[int, tuple[np.ndarray, float]] = {}  # tid -> (caixa, último ts)
        self.next_id = 0

    def update(self, ts: float, det: Detections) -> np.ndarray:
        tids = np.full(len(det), -1, int)
        people = [k for k, c in enumerate(det.class_id) if class_name(self.names, int(c)) in PERSON_CLASSES]
        self.tracks = {t: v for t, v in self.tracks.items() if ts - v[1] <= self.max_age}
        cands = []
        for tid, (tb, _) in self.tracks.items():
            for k in people:
                b = det.xyxy[k]
                h = ((tb[3] - tb[1]) + (b[3] - b[1])) / 2
                d = float(np.hypot((tb[0] + tb[2] - b[0] - b[2]) / 2, tb[3] - b[3]))
                if h > 0 and d <= self.match_dist * h:
                    cands.append((d / h, tid, k))
        cands.sort()
        used_t, used_d = set(), set()
        for _, tid, k in cands:
            if tid in used_t or k in used_d:
                continue
            used_t.add(tid)
            used_d.add(k)
            tids[k] = tid
        for k in people:
            if k not in used_d:
                tids[k] = self.next_id
                self.next_id += 1
        for k in people:
            self.tracks[int(tids[k])] = (det.xyxy[k].copy(), ts)
        return tids
=======
        self.H: np.ndarray | None = None                 # homografia usada neste quadro
        self.poss_team = -1                              # equipe com a posse neste quadro
        self.metrics: dict | None = None                 # indicadores coletivos (team_metrics)
>>>>>>> Stashed changes


class _Track:
    def __init__(self, tid: int, ts: float):
        self.id, self.seen = tid, ts
        self.anchor: np.ndarray | None = None  # última posição válida (metros)
        self.anchor_t = 0.0
        self.pending: list[tuple[FrameRecord, int]] = []


class PitchSpeedFilter:
    """Remove saltos impossíveis na posição de cada atleta no campo e interpola o buraco.

    Usa o track_id de `ImageTracker` (já em `rec.track`). Para cada atleta, se a distância
    até a última posição válida dividida pelo tempo passado passar de `max_speed` (m/s), a
    posição fica pendente; quando chega a próxima posição válida, as pendentes viram a
    interpolação linear entre as duas. Se nenhuma posição válida chegar em `max_gap`
    segundos, as pendentes são removidas; se as duas últimas pendentes forem coerentes entre
    si, a mais recente passa a ser a nova referência (a referência antiga é que estava errada).
    """

    def __init__(self, names: list[str], max_speed: float, max_gap: float):
        self.names = names
        self.max_speed, self.max_gap = max_speed, max_gap
        self.tracks: dict[int, _Track] = {}
        self.n_checked = self.n_interp = self.n_removed = 0

    def update(self, rec: FrameRecord) -> None:
        people = [k for k, c in enumerate(rec.det.class_id)
                  if class_name(self.names, int(c)) in PERSON_CLASSES and rec.track[k] >= 0]
        for k in people:
            tid = int(rec.track[k])
            tr = self.tracks.get(tid)
            if tr is None:
                tr = self.tracks[tid] = _Track(tid, rec.ts)
            tr.seen = rec.ts
            if rec.pts is not None:
                self._check(tr, rec, k)
        self._expire(rec.ts)

    def flush(self) -> None:
        """Fim do vídeo: pendentes sem próxima posição válida são removidas."""
        for tr in self.tracks.values():
            for r, j in tr.pending:
                self._finish(r, j, POS_REMOVED, np.nan)
            tr.pending = []

    def _fast(self, a: np.ndarray, ta: float, b: np.ndarray, tb: float) -> bool:
        return float(np.linalg.norm(b - a)) > self.max_speed * (tb - ta)

    def _check(self, tr: _Track, rec: FrameRecord, k: int) -> None:
        p, t = rec.raw[k], rec.ts
        self.n_checked += 1
        if not np.isfinite(p).all():
            rec.pending += 1
            self._finish(rec, k, POS_REMOVED, np.nan)
            return
        if tr.anchor is None or not self._fast(tr.anchor, tr.anchor_t, p, t):
            for r, j in tr.pending:  # buraco fechado: interpola entre as duas posições válidas
                a = (r.ts - tr.anchor_t) / (t - tr.anchor_t)
                self._finish(r, j, POS_INTERP, tr.anchor + a * (p - tr.anchor))
            tr.pending = []
            tr.anchor, tr.anchor_t = p.copy(), t
        else:
            rec.flag[k] = POS_PENDING
            rec.pending += 1
            tr.pending.append((rec, k))

    def _expire(self, now: float) -> None:
        keep = {}
        for tr in self.tracks.values():
            lost = now - tr.seen > self.max_gap
            if tr.pending and (lost or now - tr.pending[0][0].ts > self.max_gap):
                newest = None
                if not lost and len(tr.pending) >= 2:
                    (r1, j1), (r2, j2) = tr.pending[-2:]
                    if not self._fast(r1.raw[j1], r1.ts, r2.raw[j2], r2.ts):
                        newest = tr.pending.pop()
                for r, j in tr.pending:
                    self._finish(r, j, POS_REMOVED, np.nan)
                tr.pending = []
                if newest:
                    r, j = newest
                    self._finish(r, j, POS_OK, r.raw[j])
                    tr.anchor, tr.anchor_t = r.raw[j].copy(), r.ts
            if not lost:
                keep[tr.id] = tr
        self.tracks = keep

    def _finish(self, rec: FrameRecord, k: int, flag: int, value) -> None:
        rec.pts[k] = value
        rec.flag[k] = flag
        rec.pending -= 1
        if flag == POS_INTERP:
            self.n_interp += 1
        elif flag == POS_REMOVED:
            self.n_removed += 1


# --------------------------------------------------------------------------- #
# Métricas em tempo real: deslocamento (por jogador) e coletivas (por equipe)
# --------------------------------------------------------------------------- #
# Calculadas quadro a quadro quando as posições do quadro ficam definitivas (após o filtro de
# velocidade). Só usam o quadro atual e o passado (filtros causais e janelas deslizantes com somas
# incrementais), então valem em tempo real.
# Com a câmera de transmissão só parte dos atletas aparece: as métricas descrevem os jogadores
# VISÍVEIS (colunas A_n / B_n) e a parte visível do campo (campo_visivel_m2). As métricas por
# jogador são por track_id: um trecho contínuo em que o atleta foi seguido; quando ele sai do
# quadro e volta, vira outro track (falta reidentificação).
GOAL_WIDTH = 7.32
TEAM_KEYS = ("A", "B")
G_ACC = 9.81
SPEED_ZONES_KMH = (7.0, 14.0, 20.0, 25.0)  # limites das faixas abaixo
ZONE_NAMES = ("andando", "trote", "corrida", "alta_int", "sprint")
HI_SPEED, SPRINT_SPEED = 20 / 3.6, 25 / 3.6  # m/s
SPRINT_MIN_DUR = 1.0       # s acima de SPRINT_SPEED para contar um sprint
ACC_MIN_DUR = 0.5          # s acima do limiar para contar uma aceleração/desaceleração
ACC_KEYS = (("acel", 2.0), ("acel", 3.0), ("desacel", 2.0), ("desacel", 3.0))
DEAD_ZONE = 0.2            # m/s: abaixo disso o deslocamento é tremor da homografia, não conta
TERRAIN_K = 1.29           # custo energético da grama natural (Osgnach et al., 2010)
FATIGUE_WINDOW = 300.0     # s (5 min)
ZONE_COLS, ZONE_ROWS = 6, 3  # grade de posse por zona (x, y)
MAX_PLAYER_SPEED = 10.5    # m/s (~38 km/h): acima disso a velocidade é erro de posição
MAX_PLAYER_ACC = 9.0       # m/s²: acima disso a aceleração é erro de posição
KALMAN_GATE = 9.0          # distância de Mahalanobis² (3σ) a partir da qual a medida pesa menos
# Salto (m) que encerra o track como troca de identidade (com > max_jump_speed). Degraus menores são
# erro da homografia em parte dos atletas e ficam com o gate suave do Kalman (o track continua).
KIN_RESTART_JUMP = 5.0
KIN_GATED_RESTART = 0.3    # s seguidos com a medida fora do gate do Kalman para recomeçar o track
# Ruído de medida relativo por origem da homografia (PitchMapper.source)
HOMOGRAPHY_QUALITY = {"obs": 1.0, "fused": 1.0, "partial": 2.0, "flow": 2.0, "hold": 3.0}

_PER_TEAM = ["n", "goleiro_visivel", "centroide_x", "centroide_y", "comprimento", "largura",
             "area_hull", "stretch_index", "altura_linha_def", "desalinhamento_def", "dist_def_meio",
             "dist_meio_ata", "linhas", "formacao_janela", "vel_progressao", "vel_lateral", "vel_media",
             "polarizacao", "sinc_jogadores", "voronoi_pct", "pitch_control_pct", "controle_ponderado_ameaca",
             "voronoi_regiao_bola_pct", "pitch_control_regiao_bola_pct",
             "dist_adv_mais_prox", "jog_rumo_bola", "pressing_pos_perda", "sinc_vx_bola",
             # deslocamento da equipe
             "dist_m_min", "potencia_met_media", "pct_alta_int_60s", "indice_fadiga", "dist_acum",
             "dist_com_posse", "dist_sem_posse", "dist_conducao", "sprints_acum", "acel_intensas_acum",
             "corridas_profundidade",
             # bola
             "passes", "passes_certos_pct", "passes_progressivos", "perdas", "recuperacoes", "ppda"]
TEAM_METRIC_FIELDS = (
    ["frame", "timestamp", "posse", "lado_esquerdo", "lado_confirmado"]
    + [f"{t}_{k}" for t in TEAM_KEYS for k in _PER_TEAM]
    + ["correcao_comum_m", "dist_centroides", "campo_visivel_m2", "pitch_control_bola_posse", "sinc_vx_A_B", "zona_bola",
       "sup_terco_esq_A_menos_B", "sup_terco_meio_A_menos_B", "sup_terco_dir_A_menos_B",
       "sup_corredor1_A_menos_B", "sup_corredor2_A_menos_B", "sup_corredor3_A_menos_B",
       "sup_local_bola", "pressao_adv_5m", "pressao_dist_adv", "pressao_vel_aproximacao", "linhas_passe",
       "linhas_passe_progressivas", "ameaca_bola",
       "linha_impedimento_def_A_x", "impedidos_contra_A", "linha_impedimento_def_B_x", "impedidos_contra_B"])
TEAM_EVENT_FIELDS = ["frame", "timestamp", "evento", "equipe", "valor", "detalhe"]
# Dependem de saber qual gol cada equipe defende; ficam vazias até o lado ser confirmado.
DIRECTIONAL_FIELDS = (
    [f"{t}_{k}" for t in TEAM_KEYS for k in (
        "altura_linha_def", "desalinhamento_def", "dist_def_meio", "dist_meio_ata", "linhas", "formacao_janela",
        "vel_progressao", "controle_ponderado_ameaca", "passes_progressivos", "ppda", "corridas_profundidade")]
    + ["linhas_passe_progressivas", "ameaca_bola", "linha_impedimento_def_A_x", "impedidos_contra_A",
       "linha_impedimento_def_B_x", "impedidos_contra_B"])
PLAYER_METRIC_FIELDS = [
    "frame", "timestamp", "track_id", "segmento", "equipe", "goleiro", "x", "y", "vx", "vy", "vel_kmh", "acel",
    "faixa", "dist", *[f"dist_{z}" for z in ZONE_NAMES], "vel_max_kmh", "sprints",
    *[f"{n}_{t:g}" for n, t in ACC_KEYS], "mud_direcao", "carga", "pot_met", "energia", "dist_m_min",
    "alta_int_m_min_5min", "indice_fadiga", "vel_rumo_bola", "dist_bola", "espaco_livre", "sinc_equipe",
    "com_bola", "dist_conducao", "tempo_visivel"]
PLAYER_SUMMARY_FIELDS = [
    "track_id", "segmento", "equipe", "goleiro", "inicio", "fim", "tempo_visivel", "dist", "dist_m_min",
    *[f"dist_{z}" for z in ZONE_NAMES], "vel_max_kmh", "sprints", *[f"{n}_{t:g}" for n, t in ACC_KEYS],
    "mud_direcao", "carga", "energia", "pot_met_media", "indice_fadiga", "dist_conducao"]


def other_team(t: str) -> str:
    return "B" if t == "A" else "A"


def fmt_value(v):
    """Valor para o CSV: float arredondado, NaN vira vazio."""
    if isinstance(v, (float, np.floating)):
        return round(float(v), 3) if np.isfinite(v) else ""
    if isinstance(v, np.integer):
        return int(v)
    return v


@dataclass
class TMPerson:
    team: str          # "A" ou "B"
    gk: bool
    tid: int           # track_id (-1 = sem id: sem cinemática)
    pos: np.ndarray    # (2,) metros
    interp: bool = False  # posição interpolada pelo filtro de velocidade
    ghost: bool = False   # saiu do quadro há pouco: posição prevista pelo Kalman (só nas métricas de forma)
    w: float = 1.0        # peso no centroide (decai para quem saiu do quadro)


class RollingCorr:
    """Correlação de Pearson entre duas séries nos últimos `window` s (somas incrementais)."""

    def __init__(self, window: float, min_samples: int = 15):
        self.window, self.min_samples = window, min_samples
        self.buf: deque = deque()
        self.s = np.zeros(5)  # Σa, Σb, Σa², Σb², Σab

    def update(self, ts: float, a: float, b: float) -> float:
        if np.isfinite(a) and np.isfinite(b):
            row = np.array([a, b, a * a, b * b, a * b])
            self.buf.append((ts, row))
            self.s += row
        while self.buf and ts - self.buf[0][0] > self.window:
            self.s -= self.buf.popleft()[1]
        n = len(self.buf)
        if n < self.min_samples:
            return np.nan
        sa, sb, saa, sbb, sab = self.s
        va, vb = saa - sa * sa / n, sbb - sb * sb / n
        if va < 1e-6 * n or vb < 1e-6 * n:
            return np.nan
        return float(np.clip((sab - sa * sb / n) / np.sqrt(va * vb), -1, 1))


class RollingSum:
    """Somas de vários valores nos últimos `window` s."""

    def __init__(self, window: float, size: int):
        self.window = window
        self.buf: deque = deque()
        self.s = np.zeros(size)

    def add(self, ts: float, values) -> np.ndarray:
        row = np.asarray(values, float)
        self.buf.append((ts, row))
        self.s += row
        while self.buf and ts - self.buf[0][0] > self.window:
            self.s -= self.buf.popleft()[1]
        return self.s


class RollingMode:
    """Valor mais frequente nos últimos `window` s (formação)."""

    def __init__(self, window: float):
        self.window = window
        self.buf: deque = deque()
        self.counts: Counter = Counter()

    def update(self, ts: float, value: str) -> str:
        if value:
            self.buf.append((ts, value))
            self.counts[value] += 1
        while self.buf and ts - self.buf[0][0] > self.window:
            self.counts[self.buf.popleft()[1]] -= 1
        best = max(self.counts.items(), key=lambda kv: kv[1], default=("", 0))
        return best[0] if best[1] > 0 else ""


class Debounce:
    """Valor discreto que só muda depois de o novo valor se repetir por `min_dur` s seguidos."""

    def __init__(self, min_dur: float):
        self.min_dur = min_dur
        self.value = None
        self.cand, self.t0 = None, 0.0

    def update(self, ts: float, v):
        if self.value is None or v == self.value:
            self.value, self.cand = (v if self.value is None else self.value), None
            return self.value
        if v != self.cand:
            self.cand, self.t0 = v, ts
        if ts - self.t0 >= self.min_dur - 1e-9:
            self.value, self.cand = v, None
        return self.value


def band_hyst(v: float, edges: tuple, prev: int | None, margin: float) -> int:
    """Faixa de `v` entre `edges` (0..len(edges)); continua na faixa anterior até passar `margin` dela."""
    idx = int(np.searchsorted(edges, v, side="right"))
    if prev is not None and idx != prev:
        lo = edges[prev - 1] if prev > 0 else -np.inf
        hi = edges[prev] if prev < len(edges) else np.inf
        if lo - margin <= v < hi + margin:
            return prev
    return idx


ZONE_X_EDGES = tuple(PITCH_LENGTH * k / ZONE_COLS for k in range(1, ZONE_COLS))
ZONE_Y_EDGES = tuple(PITCH_WIDTH * k / ZONE_ROWS for k in range(1, ZONE_ROWS))


def pitch_zone_hyst(p: np.ndarray, prev: str | None, margin: float = 1.0) -> str:
    """`pitch_zone` com histerese: a bola só muda de zona depois de entrar `margin` m na nova."""
    pc = pr = None
    if prev:
        pc, pr = int(prev[1:prev.index("y")]) - 1, int(prev[prev.index("y") + 1:]) - 1
    c = band_hyst(float(p[0]), ZONE_X_EDGES, pc, margin)
    r = band_hyst(float(p[1]), ZONE_Y_EDGES, pr, margin)
    return f"x{c + 1}y{r + 1}"


# Constante de tempo (s) da suavização exibida/gravada de cada métrica (sem o prefixo A_/B_).
# Lentas = forma e bloco; médias = espaço e ritmo; rápidas = velocidades e pressão.
SMOOTH_TAU = {
    **dict.fromkeys(("centroide_x", "centroide_y", "comprimento", "largura", "area_hull", "stretch_index",
                     "altura_linha_def", "desalinhamento_def", "dist_def_meio", "dist_meio_ata",
                     "dist_centroides", "dist_adv_mais_prox", "linha_impedimento_def_A_x",
                     "linha_impedimento_def_B_x", "campo_visivel_m2"), 1.5),
    **dict.fromkeys(("voronoi_pct", "pitch_control_pct", "controle_ponderado_ameaca", "pitch_control_bola_posse",
                     "voronoi_regiao_bola_pct", "pitch_control_regiao_bola_pct", "polarizacao", "ameaca_bola",
                     "dist_m_min", "potencia_met_media"), 1.0),
    **dict.fromkeys(("vel_progressao", "vel_lateral", "vel_media", "pressao_dist_adv",
                     "pressao_vel_aproximacao"), 0.4),
}
# Dependem da área visível projetada: congeladas enquanto a homografia é só a antiga mantida.
AREA_METRICS = {"campo_visivel_m2", "voronoi_pct", "pitch_control_pct", "controle_ponderado_ameaca",
                "voronoi_regiao_bola_pct", "pitch_control_regiao_bola_pct"}
# Contagens e rótulos: em vez de média, só mudam quando o novo valor se mantém (Debounce).
DEBOUNCED_METRICS = {"linhas", "pressao_adv_5m", "sup_local_bola", "linhas_passe", "linhas_passe_progressivas",
                     "jog_rumo_bola", "impedidos_contra_A", "impedidos_contra_B",
                     "sup_terco_esq_A_menos_B", "sup_terco_meio_A_menos_B", "sup_terco_dir_A_menos_B",
                     "sup_corredor1_A_menos_B", "sup_corredor2_A_menos_B", "sup_corredor3_A_menos_B"}


def _metric_base(k: str) -> str:
    return k[2:] if k[:2] in ("A_", "B_") and not k.startswith("linha_imp") else k


class MetricSmoother:
    """Suavização causal das métricas coletivas para o painel e o CSV principal.

    Contínuas: média exponencial com constante de tempo `SMOOTH_TAU` × `scale` × √qualidade da
    homografia (`HOMOGRAPHY_QUALITY`: 2 com só fluxo/pontos parciais → τ 1,4× maior). Uma lacuna
    (NaN) mantém o último valor por até `hold` s. Com a homografia só mantida (`hold`/`none`), as
    métricas de área ficam congeladas. Contagens e rótulos: `Debounce` de `debounce` s.
    (A qualidade entra pela raiz: o Kalman dos jogadores já desconta parte desse erro.)
    `scale = 0` desliga tudo (valores brutos).
    """

    def __init__(self, scale: float = 1.0, hold: float = 1.0, debounce: float = 0.3):
        self.scale, self.hold, self.debounce = scale, hold, debounce
        self.keys = [(k, SMOOTH_TAU[_metric_base(k)]) for k in TEAM_METRIC_FIELDS if _metric_base(k) in SMOOTH_TAU]
        self.deb_keys = [k for k in TEAM_METRIC_FIELDS if _metric_base(k) in DEBOUNCED_METRICS]
        self.state: dict[str, list] = {}
        self.deb: dict[str, Debounce] = {}
        self.last_ts: float | None = None

    def __call__(self, ts: float, out: dict, quality: float = 1.0, frozen: bool = False) -> dict:
        if self.scale <= 0:
            return dict(out)
        dt = 0.0 if self.last_ts is None else max(0.0, ts - self.last_ts)
        self.last_ts = ts
        res = dict(out)
        for k, tau in self.keys:
            v = out.get(k, np.nan)
            st = self.state.get(k)
            ok = isinstance(v, (int, float, np.integer, np.floating)) and np.isfinite(v)
            if frozen and st is not None and _metric_base(k) in AREA_METRICS and ts - st[1] <= 3 * self.hold:
                res[k] = st[0]
                continue
            if ok:
                if st is None:
                    self.state[k] = st = [float(v), ts]
                else:
                    tau_q = tau * self.scale * np.sqrt(max(quality, 1.0))
                    st[0] += (1 - np.exp(-dt / tau_q)) * (float(v) - st[0])
                    st[1] = ts
                res[k] = st[0]
            elif st is not None and ts - st[1] <= self.hold:
                res[k] = st[0]
            else:
                self.state.pop(k, None)
                res[k] = np.nan
        for k in self.deb_keys:
            res[k] = self.deb.setdefault(k, Debounce(self.debounce)).update(ts, out.get(k, ""))
        return res


def hull_area(pts: np.ndarray) -> float:
    if len(pts) < 3:
        return np.nan
    return float(cv2.contourArea(cv2.convexHull(pts.astype(np.float32))))


def split_lines(v: np.ndarray) -> list[np.ndarray]:
    """Divide valores 1D em 3 grupos contíguos com a menor soma de variâncias (k-means 1D exato)."""
    order = np.argsort(v)
    s = v[order]
    n = len(s)

    def sse(a: int, b: int) -> float:
        seg = s[a:b]
        return float(((seg - seg.mean()) ** 2).sum())

    best, cut = np.inf, (1, 2)
    for i in range(1, n - 1):
        for j in range(i + 1, n):
            c = sse(0, i) + sse(i, j) + sse(j, n)
            if c < best:
                best, cut = c, (i, j)
    i, j = cut
    return [order[:i], order[i:j], order[j:]]


def seg_point_dist(a: np.ndarray, b: np.ndarray, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Distância de cada ponto p (N, 2) ao segmento ab e posição relativa u (0 = a, 1 = b)."""
    ab = b - a
    L2 = float(ab @ ab)
    if L2 < 1e-9:
        return np.linalg.norm(p - a, axis=1), np.zeros(len(p))
    u = np.clip(((p - a) @ ab) / L2, 0, 1)
    return np.linalg.norm(p - (a + u[:, None] * ab), axis=1), u


def nearest_index(grid: np.ndarray, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Índice e distância do ponto de `pts` mais próximo de cada ponto de `grid`."""
    d = np.linalg.norm(grid[:, None, :] - pts[None, :, :], axis=2)
    k = d.argmin(1)
    return k, d[np.arange(len(grid)), k]


def pitch_zone(p: np.ndarray) -> str:
    """Zona da grade de posse (x1..x6 da esquerda para a direita, y1..y3 a partir de y = 0)."""
    c = int(np.clip(p[0] / PITCH_LENGTH * ZONE_COLS, 0, ZONE_COLS - 1)) + 1
    r = int(np.clip(p[1] / PITCH_WIDTH * ZONE_ROWS, 0, ZONE_ROWS - 1)) + 1
    return f"x{c}y{r}"


def metabolic_power(speed: float, acc: float) -> float:
    """Potência metabólica (W/kg) pelo modelo de di Prampero/Osgnach (2010).

    A corrida acelerada equivale a subir uma rampa de inclinação ES = a/g; o custo energético
    (J/kg/m) vem do polinômio da corrida em aclive, vezes EM (massa equivalente) e o custo da grama.
    """
    es = float(np.clip(acc / G_ACC, -0.5, 0.5))
    em = np.sqrt(es * es + 1)
    ec = (155.4 * es ** 5 - 30.4 * es ** 4 - 43.3 * es ** 3 + 46.3 * es ** 2 + 19.5 * es + 3.6) * em * TERRAIN_K
    return float(ec * speed)


class PlayerTrack:
    """Trecho contínuo de um atleta (um track_id): filtro de Kalman e acumuladores de deslocamento.

    Kalman de velocidade constante (estado x, y, vx, vy): o ruído de processo é uma aceleração
    aleatória de desvio `sigma_a` m/s² e o de medida, `sigma_m` m (3x maior em posições interpoladas).
    Ele suaviza o tremor da homografia antes de derivar e preenche quadros sem detecção. A aceleração
    é a inclinação da velocidade escalar nos últimos 0,5 s (positiva = acelerando).
    """

    def __init__(self, p: TMPerson, ts: float, seg: int, sigma_m: float, sigma_a: float):
        self.tid, self.team, self.gk, self.seg = p.tid, p.team, p.gk, seg
        self.sigma_m, self.sigma_a = sigma_m, sigma_a
        self.s = np.array([p.pos[0], p.pos[1], 0.0, 0.0])
        self.P = np.diag([sigma_m ** 2, sigma_m ** 2, 25.0, 25.0])
        self.t0 = self.t = ts
        self.n = 1
        self.v, self.speed, self.acc, self.power = np.full(2, np.nan), np.nan, np.nan, np.nan
        self.last_d = self.last_hi = self.last_dt = 0.0   # incrementos do último quadro
        self.speed_hist: deque = deque()                  # (t, velocidade)
        self.head_hist: deque = deque()                   # (t, direção)
        self.pos_hist: deque = deque([(ts, float(p.pos[0]), float(p.pos[1]))])  # 3 s
        self.hi_win = RollingSum(FATIGUE_WINDOW, 1)
        self.dist = self.hi_total = self.moving_time = 0.0
        self.zone_dist = [0.0] * len(ZONE_NAMES)
        self.zone = ""
        self.vmax = 0.0
        self.sprints = 0
        self.sprint: list | None = None                   # [t_ini, pos_ini, dist, vmax]
        self.acc_open: dict[str, list | None] = {f"{n}_{t:g}": None for n, t in ACC_KEYS}
        self.acc_count: Counter = Counter()
        self.cod, self.last_cod = 0, -np.inf
        self.load = self.energy = self.power_sum = 0.0
        self.power_n = 0
        self.carry = 0.0
        self.sync = RollingCorr(10.0)
        self.sync_val = np.nan
        self.fatigue_val = np.nan
        self.gated_t: float | None = None                 # início das medidas seguidas fora do gate

    def warm(self, ts: float) -> bool:
        return self.n >= 3 and ts - self.t0 >= 0.3

    def kalman(self, ts: float, z: np.ndarray, interp: bool, quality: float = 1.0) -> None:
        dt = ts - self.t
        F = np.eye(4)
        F[0, 2] = F[1, 3] = dt
        a, b, c = dt ** 4 / 4, dt ** 3 / 2, dt ** 2
        Q = self.sigma_a ** 2 * np.array([[a, 0, b, 0], [0, a, 0, b], [b, 0, c, 0], [0, b, 0, c]])
        s, P = F @ self.s, F @ self.P @ F.T + Q
        r = (self.sigma_m * quality * (3 if interp else 1)) ** 2
        y = z - s[:2]
        S = P[:2, :2] + r * np.eye(2)
        d2 = float(y @ np.linalg.solve(S, y))  # distância de Mahalanobis² da medida
        if d2 > KALMAN_GATE:
            # medida improvável (degrau da homografia, troca de caixa): pesa menos em vez de puxar o
            # estado de uma vez; o salto vira várias correções pequenas, sem pico de velocidade
            S = P[:2, :2] + r * (d2 / KALMAN_GATE) * np.eye(2)
            self.gated_t = ts if self.gated_t is None else self.gated_t
        else:
            self.gated_t = None
        K = P[:, :2] @ np.linalg.inv(S)
        self.s = s + K @ y
        self.P = P - K @ P[:2, :]
        self.t = ts
        self.n += 1

    def kinematics(self, ts: float, dt: float) -> list[dict]:
        """Atualiza velocidade, aceleração e acumuladores após o Kalman; devolve eventos."""
        ev: list[dict] = []
        self.last_d = self.last_hi = self.last_dt = 0.0
        pos = self.s[:2].copy()
        self.pos_hist.append((ts, float(pos[0]), float(pos[1])))
        while ts - self.pos_hist[0][0] > 3.0:
            self.pos_hist.popleft()
        if not self.warm(ts):
            return ev
        v = self.s[2:].copy()
        sp = float(np.hypot(*v))
        if sp > MAX_PLAYER_SPEED:  # fisicamente impossível: erro de posição, não conta nada
            self.v, self.speed, self.acc, self.power = np.full(2, np.nan), np.nan, np.nan, np.nan
            self.speed_hist.clear()
            self.head_hist.clear()
            return ev
        self.v, self.speed = v, sp
        self.speed_hist.append((ts, sp))
        while ts - self.speed_hist[0][0] > 0.5:
            self.speed_hist.popleft()
        self.acc = np.nan
        if len(self.speed_hist) >= 3 and self.speed_hist[-1][0] - self.speed_hist[0][0] >= 0.2:
            h = np.asarray(self.speed_hist)
            t = h[:, 0] - h[:, 0].mean()
            acc = float(t @ (h[:, 1] - h[:, 1].mean()) / (t @ t))
            self.acc = acc if abs(acc) <= MAX_PLAYER_ACC else np.nan

        d = sp * dt if sp >= DEAD_ZONE else 0.0
        z = int(np.searchsorted(SPEED_ZONES_KMH, sp * 3.6, side="right"))
        self.zone = ZONE_NAMES[z]
        self.dist += d
        self.zone_dist[z] += d
        self.vmax = max(self.vmax, sp)
        hi = d if sp >= HI_SPEED else 0.0
        self.hi_total += hi
        self.moving_time += dt
        self.last_d, self.last_hi, self.last_dt = d, hi, dt
        hi5 = float(self.hi_win.add(ts, [hi])[0])
        if ts - self.t0 > FATIGUE_WINDOW and self.hi_total > 0:
            # alta intensidade (m/min) nos últimos 5 min / média do trecho; < 1 = caindo
            self.fatigue_val = (hi5 / FATIGUE_WINDOW) / (self.hi_total / self.moving_time)

        # sprint: acima de 25 km/h por ≥ 1 s (histerese: termina abaixo de 90% do limiar)
        if sp >= SPRINT_SPEED:
            if self.sprint is None:
                self.sprint = [ts, pos, 0.0, sp]
            self.sprint[2] += d
            self.sprint[3] = max(self.sprint[3], sp)
        elif self.sprint is not None and sp < 0.9 * SPRINT_SPEED:
            ev += self.end_sprint(ts)

        # acelerações / desacelerações acima de 2 e 3 m/s² por ≥ 0,5 s
        if np.isfinite(self.acc):
            for name, thr in ACC_KEYS:
                key = f"{name}_{thr:g}"
                val = self.acc if name == "acel" else -self.acc
                st = self.acc_open[key]
                if val >= thr:
                    if st is None:
                        self.acc_open[key] = [ts, val]
                    else:
                        st[1] = max(st[1], val)
                elif st is not None:
                    self.acc_open[key] = None
                    if ts - st[0] >= ACC_MIN_DUR:
                        self.acc_count[key] += 1
                        if thr >= 3:
                            ev.append({"evento": "aceleracao" if name == "acel" else "desaceleracao",
                                       "valor": round(st[1], 2), "detalhe": f"duracao={ts - st[0]:.1f}s"})
            self.load += abs(self.acc) * dt
            self.power = metabolic_power(sp, self.acc)
            self.energy += self.power * dt
            self.power_sum += self.power
            self.power_n += 1

        # mudança de direção: > 45° em até 0,5 s correndo a > 2 m/s (no máx. 1 por segundo)
        if sp > 2.0:
            ang = float(np.arctan2(v[1], v[0]))
            self.head_hist.append((ts, ang))
            while ts - self.head_hist[0][0] > 0.5:
                self.head_hist.popleft()
            t_old, a_old = self.head_hist[0]
            diff = abs((ang - a_old + np.pi) % (2 * np.pi) - np.pi)
            if diff > np.radians(45) and ts - t_old >= 0.2 and ts - self.last_cod > 1.0:
                self.cod += 1
                self.last_cod = ts
                self.head_hist.clear()
        else:
            self.head_hist.clear()
        return ev

    def end_sprint(self, ts: float) -> list[dict]:
        st, self.sprint = self.sprint, None
        if st is None or ts - st[0] < SPRINT_MIN_DUR:
            return []
        self.sprints += 1
        return [{"evento": "sprint", "valor": round(st[2], 1), "desloc": self.s[:2] - st[1],
                 "detalhe": f"duracao={ts - st[0]:.1f}s; vmax={st[3] * 3.6:.1f}km/h"}]

    def displacement(self, seconds: float) -> float:
        """Quanto o atleta se deslocou nos últimos `seconds` s (posição filtrada)."""
        if len(self.pos_hist) < 2:
            return np.nan
        t_end, x1, y1 = self.pos_hist[-1]
        for t, x0, y0 in self.pos_hist:
            if t_end - t <= seconds:
                return float(np.hypot(x1 - x0, y1 - y0))
        return np.nan

    def summary(self) -> dict:
        el = self.t - self.t0
        row = {"track_id": self.tid, "segmento": self.seg, "equipe": self.team, "goleiro": int(self.gk),
               "inicio": self.t0, "fim": self.t, "tempo_visivel": el, "dist": self.dist,
               "dist_m_min": self.dist / el * 60 if el > 0 else np.nan,
               "vel_max_kmh": self.vmax * 3.6, "sprints": self.sprints, "mud_direcao": self.cod,
               "carga": self.load, "energia": self.energy,
               "pot_met_media": self.power_sum / self.power_n if self.power_n else np.nan,
               "indice_fadiga": self.fatigue_val, "dist_conducao": self.carry}
        row.update({f"dist_{z}": d for z, d in zip(ZONE_NAMES, self.zone_dist)})
        row.update({k: self.acc_count[k] for k in self.acc_open})
        return row


class Kinematics:
    """Mantém um `PlayerTrack` por track_id visível.

    Um track é encerrado (e vira outro segmento) se some por mais de `max_age` s, troca de equipe
    ou salta mais de `KIN_RESTART_JUMP` m mais rápido que `max_jump_speed` m/s (troca de
    identidade): assim a distância e os sprints não somam o salto.

    Erro de modo comum: quando a homografia desliza (poucos pontos do campo, só fluxo óptico),
    todos os atletas "andam" juntos. Num intervalo de um quadro, atletas reais não se desviam todos
    igualmente do movimento previsto; se a mediana das inovações (medida − previsão) de pelo menos
    `common_min` tracks passar de `common_thr` m, ela entra num deslocamento comum acumulado que é
    subtraído das medidas antes do Kalman. Esse deslocamento decai com constante `common_tau` s:
    remove degraus rápidos da homografia e deixa passar o movimento coletivo lento (que é real ou
    indistinguível dele). `quality` (> 1) aumenta o ruído de medida em quadros com homografia menos
    confiável.
    """

    def __init__(self, sigma_m: float = 0.5, sigma_a: float = 3.0, max_jump_speed: float = 12.0,
                 max_age: float = 1.0, common_thr: float = 1.0, common_min: int = 4, common_tau: float = 5.0):
        self.sigma_m, self.sigma_a = sigma_m, sigma_a
        self.max_jump_speed, self.max_age = max_jump_speed, max_age
        self.common_thr, self.common_min, self.common_tau = common_thr, common_min, common_tau
        self.common = np.zeros(2)  # deslocamento comum (erro da homografia) subtraído das medidas (m)
        self.last_ts: float | None = None
        self.tracks: dict[int, PlayerTrack] = {}
        self.done: list[PlayerTrack] = []
        self.seg: Counter = Counter()

    def update(self, ts: float, people: list[TMPerson],
               quality: float = 1.0) -> tuple[dict[int, PlayerTrack], list]:
        events: list[tuple[PlayerTrack, dict]] = []
        seen: dict[int, PlayerTrack] = {}
        if self.last_ts is not None:
            self.common *= np.exp(-max(0.0, ts - self.last_ts) / self.common_tau)
        self.last_ts = ts
        innov = []
        for p in people:
            tr = self.tracks.get(p.tid) if p.tid >= 0 else None
            if tr is not None and 0 < ts - tr.t <= self.max_age and tr.warm(tr.t) and not p.interp:
                innov.append(p.pos - self.common - (tr.s[:2] + tr.s[2:] * (ts - tr.t)))
        if len(innov) >= self.common_min:
            med = np.median(np.array(innov), axis=0)
            if np.linalg.norm(med) > self.common_thr:
                self.common = self.common + med
        for p in people:
            if p.tid < 0:
                continue
            z = p.pos - self.common
            p = TMPerson(p.team, p.gk, p.tid, z, p.interp)  # novo track nasce no mesmo referencial
            tr = self.tracks.get(p.tid)
            if tr is not None:
                dt = ts - tr.t
                if dt <= 0:
                    seen[p.tid] = tr
                    continue
                jump = float(np.linalg.norm(z - tr.s[:2]))
                # desvio grande e persistente (medidas fora do gate por KIN_GATED_RESTART s): a posição
                # mudou de verdade (troca de identidade, correção da homografia); o filtro recomeça nela
                stuck = tr.gated_t is not None and ts - tr.gated_t >= KIN_GATED_RESTART
                if dt > self.max_age or tr.team != p.team or stuck or (jump > KIN_RESTART_JUMP
                                                                        and jump / dt > self.max_jump_speed):
                    events += self._close(tr)
                    tr = None
            if tr is None:
                self.seg[p.tid] += 1
                tr = PlayerTrack(p, ts, self.seg[p.tid], self.sigma_m, self.sigma_a)
                self.tracks[p.tid] = tr
            else:
                tr.kalman(ts, z, p.interp, quality)
                events += [(tr, e) for e in tr.kinematics(ts, dt)]
            tr.gk = tr.gk or p.gk
            seen[p.tid] = tr
        for tid, tr in list(self.tracks.items()):
            if ts - tr.t > self.max_age:
                events += self._close(tr)
                del self.tracks[tid]
        return seen, events

    def _close(self, tr: PlayerTrack) -> list:
        self.done.append(tr)
        return [(tr, e) for e in tr.end_sprint(tr.t)]

    def flush(self) -> list:
        events = []
        for tr in self.tracks.values():
            events += self._close(tr)
        self.tracks = {}
        return events


class ThreatMap:
    """Ameaça de cada ponto do campo para a equipe que ataca o gol à direita ou à esquerda.

    Com --xt-grid usa uma grade xT (linhas = faixas de y, colunas = faixas de x do próprio gol
    ao gol adversário). Sem a grade usa um proxy geométrico: o ângulo de visão do gol / π (0..1).
    O proxy NÃO é xT/EPV treinado; serve para comparar momentos do mesmo jogo.
    """

    def __init__(self, grid: np.ndarray | None):
        self.grid = grid

    def __call__(self, pts: np.ndarray, attacks_right: bool) -> np.ndarray:
        if self.grid is None:
            gx = PITCH_LENGTH if attacks_right else 0.0
            a = np.array([gx, PITCH_WIDTH / 2 - GOAL_WIDTH / 2]) - pts
            b = np.array([gx, PITCH_WIDTH / 2 + GOAL_WIDTH / 2]) - pts
            cos = (a * b).sum(1) / np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1e-9)
            return np.arccos(np.clip(cos, -1, 1)) / np.pi
        ny, nx = self.grid.shape
        x = pts[:, 0] if attacks_right else PITCH_LENGTH - pts[:, 0]
        y = pts[:, 1] if attacks_right else PITCH_WIDTH - pts[:, 1]
        ix = np.clip((x / PITCH_LENGTH * nx).astype(int), 0, nx - 1)
        iy = np.clip((y / PITCH_WIDTH * ny).astype(int), 0, ny - 1)
        return self.grid[iy, ix]


class PitchGrid:
    """Centros das células do campo e máscara da parte visível na imagem."""

    def __init__(self, step: float):
        xs = np.arange(step / 2, PITCH_LENGTH, step)
        ys = np.arange(step / 2, PITCH_WIDTH, step)
        gx, gy = np.meshgrid(xs, ys)
        self.pts = np.stack([gx.ravel(), gy.ravel()], 1)
        self.cell_area = step * step

    def visible(self, H: np.ndarray | None, img_size: tuple[int, int]) -> np.ndarray:
        if H is None:
            return np.ones(len(self.pts), bool)
        try:
            Hi = np.linalg.inv(H)
        except np.linalg.LinAlgError:
            return np.ones(len(self.pts), bool)
        p = np.c_[self.pts, np.ones(len(self.pts))] @ Hi.T
        w = p[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            u, v = p[:, 0] / w, p[:, 1] / w
        W, Hh = img_size
        return (w > 0) & (u >= 0) & (u < W) & (v >= 0) & (v < Hh)


class SideEstimator:
    """Equipe que defende o gol da esquerda (x = 0), estimada em tempo real.

    Dois sinais, nesta ordem:
      1. goleiros: mediana do x dos goleiros de cada equipe, contando só os que estão a até
         `gk_dist` m de uma linha de fundo e dentro da largura da grande área (o detector chama
         de goleiro muita gente na linha lateral ou atrás do gol);
      2. avanço com a bola: a equipe com a posse anda, em média, rumo ao gol que ataca. Soma o
         deslocamento em x (velocidade média dos jogadores × dt) da equipe com a posse; o lado é
         confirmado quando o saldo passa de `min_shift` m.
    Até confirmar, `update` devolve ("A", False) e as métricas que dependem do sentido de ataque
    ficam vazias. Os lados se invertem no intervalo: processe cada tempo separadamente ou passe
    --defends-left.
    """

    def __init__(self, fixed: str | None, min_gk: int = 5, gk_dist: float = 25.0, min_shift: float = 10.0):
        self.fixed, self.min_gk, self.gk_dist, self.min_shift = fixed, min_gk, gk_dist, min_shift
        self.xs = {t: deque(maxlen=600) for t in TEAM_KEYS}
        self.shift = 0.0     # > 0: A avança para a direita com a bola (A defende a esquerda)
        self.last_ts: float | None = None

    def update(self, people: list[TMPerson], vel: dict, poss: str | None, ts: float) -> tuple[str, bool]:
        dt = 0.0 if self.last_ts is None else min(ts - self.last_ts, 1.0)
        self.last_ts = ts
        if self.fixed:
            return self.fixed, True
        for p in people:
            x, y = p.pos
            near_goal = x <= self.gk_dist or x >= PITCH_LENGTH - self.gk_dist
            if p.gk and near_goal and abs(y - PITCH_WIDTH / 2) <= PENALTY_BOX_W / 2:
                self.xs[p.team].append(float(x))
        med = {t: float(np.median(v)) for t, v in self.xs.items() if len(v) >= self.min_gk}
        if len(med) == 2 and abs(med["A"] - med["B"]) > PITCH_LENGTH / 2:
            return min(med, key=med.get), True
        if len(med) == 1:
            t, x = next(iter(med.items()))
            return (t if x < PITCH_LENGTH / 2 else other_team(t)), True
        if poss in TEAM_KEYS:
            vx = [vel[p.tid][0] for p in people
                  if p.team == poss and not p.gk and p.tid in vel and np.isfinite(vel[p.tid]).all()]
            if len(vx) >= 2:
                self.shift += (1 if poss == "A" else -1) * float(np.mean(vx)) * dt
        if abs(self.shift) >= self.min_shift:
            self.fixed = "A" if self.shift > 0 else "B"  # confirmado: não muda mais
            return self.fixed, True
        return "A", False


class BallOwnership:
    """Jogador com a bola = o mais próximo dela (até `control_dist` m) por `min_frames` quadros seguidos.

    Devolve a troca de dono: na mesma equipe a ≥ `pass_min_dist` m é passe; para a outra equipe,
    perda. A distância mínima evita contar como passe a troca de track_id do mesmo jogador.
    """

    def __init__(self, control_dist: float = 2.0, min_frames: int = 2, pass_min_dist: float = 5.0,
                 max_gap: float = 3.0):
        self.control_dist, self.min_frames = control_dist, min_frames
        self.pass_min_dist, self.max_gap = pass_min_dist, max_gap
        self.owner: dict | None = None
        self.cand: tuple[int, int] | None = None  # (tid, quadros seguidos)

    def update(self, ts: float, people: list[TMPerson], ball: np.ndarray | None) -> dict | None:
        cands = [p for p in people if p.tid >= 0]
        if ball is None or not cands:
            return None
        d = np.array([np.linalg.norm(p.pos - ball) for p in cands])
        k = int(np.argmin(d))
        if d[k] > self.control_dist:
            self.cand = None
            return None
        p = cands[k]
        self.cand = (p.tid, self.cand[1] + 1) if self.cand and self.cand[0] == p.tid else (p.tid, 1)
        if self.owner and self.owner["tid"] == p.tid:
            self.owner.update(pos=p.pos.copy(), t=ts)
            return None
        if self.cand[1] < self.min_frames:
            return None
        prev, self.owner = self.owner, {"tid": p.tid, "team": p.team, "pos": p.pos.copy(), "t": ts}
        if prev is None or ts - prev["t"] > self.max_gap:
            return None
        dist = float(np.linalg.norm(p.pos - prev["pos"]))
        if prev["team"] == p.team and dist < self.pass_min_dist:
            return None
        kind = "passe" if prev["team"] == p.team else "perda"
        return {"tipo": kind, "de": prev, "para": dict(self.owner), "dist": dist}

    def current(self, ts: float, max_age: float = 0.5) -> dict | None:
        return self.owner if self.owner and ts - self.owner["t"] <= max_age else None


@dataclass
class _LossWindow:
    t0: float
    frame: int
    lost: str
    won: str
    area0: float
    press_n: list = field(default_factory=list)
    close_v: list = field(default_factory=list)
    prog_v: list = field(default_factory=list)
    hi: dict = field(default_factory=lambda: {t: 0.0 for t in TEAM_KEYS})
    ball_d0: float | None = None
    ball_d5: float | None = None
    ball_d: float | None = None
    t_compact: float | None = None
    t_press: float | None = None
    recovered: float | None = None
    counter: bool = False


class TeamMetrics:
    """Métricas de deslocamento (por jogador) e coletivas (A e B), quadro a quadro.

    `update` devolve a linha do CSV de equipes; `self.player_rows` as linhas por jogador do quadro;
    `self.last` guarda os valores numéricos (painel do vídeo) e `self.shapes` o que o minimapa
    desenha (hull de cada equipe e linhas de impedimento). Eventos vão para `pop_events`.
    """

    def __init__(self, img_size: tuple[int, int], defends_left: str | None = None,
                 xt_grid: np.ndarray | None = None, window: float = 10.0, pc_every: float = 0.2,
                 pc_step: float = 2.0, voronoi_step: float = 1.0, press_radius: float = 10.0,
                 press_window: float = 5.0, recover_window: float = 10.0, pressure_radius: float = 5.0,
                 lane_width: float = 2.0, reaction_time: float = 0.7, max_speed: float = 5.0,
                 pc_sigma: float = 0.45, kin_sigma_pos: float = 0.5, kin_sigma_acc: float = 3.0,
                 persist: float = 1.0, shape_min: int = 4, smooth: float = 1.0, ball_region: float = 15.0):
        self.img_size = img_size
        self.persist, self.shape_min, self.ball_region = persist, shape_min, ball_region
        self.smoother = MetricSmoother(smooth)
        self.raw_row: dict = {}
        self.ball_kf = KalmanCV(sigma_a=40.0, sigma_m=0.7, v0_std=10.0)  # bola no campo (m)
        self.zone_prev: str | None = None
        self.in_pitch: set[int] = set()
        self.first_seen: dict[int, float] = {}           # primeiro ts de cada track_id nas métricas
        self.seen_hist: dict[int, deque] = {}             # ts em que cada track foi visto (0,5 s)
        self.frame_hist: deque = deque()                  # ts dos quadros analisados (0,5 s)
        self.stable_ids: set[int] = set()                  # tracks dentro do campo (histerese da margem)
        self.band_mem: dict[tuple[str, int], int] = {}   # faixa (terço/corredor) de cada track
        self.press_mem: set[int] = set()                 # adversários contados na pressão
        self.sup_mem: set[int] = set()                   # atletas contados na superioridade local
        self.pc_prev: dict = {}
        self.side = SideEstimator(defends_left)
        self.left, self.side_ok = "A", False
        self.threat = ThreatMap(xt_grid)
        self.vor_grid, self.pc_grid = PitchGrid(voronoi_step), PitchGrid(pc_step)
        self.pc_every = pc_every
        self.press_radius, self.press_window, self.recover_window = press_radius, press_window, recover_window
        self.pressure_radius, self.lane_width = pressure_radius, lane_width
        self.reaction_time, self.vmax, self.pc_sigma = reaction_time, max_speed, pc_sigma
        self.kin = Kinematics(kin_sigma_pos, kin_sigma_acc)
        self.corr_teams = RollingCorr(window)
        self.corr_ball = {t: RollingCorr(window) for t in TEAM_KEYS}
        self.formation = {t: RollingMode(window) for t in TEAM_KEYS}
        self.owner = BallOwnership()
        self.last_poss: str | None = None
        self.last_ts: float | None = None
        self.windows: list[_LossWindow] = []
        self.last_pc_t, self.last_pc = -np.inf, {}   # último cálculo do pitch control
        self.events: list[dict] = []
        self.last: dict = {}
        self.shapes: dict = {}
        self.player_rows: list[dict] = []
        self._vis = np.ones(len(self.vor_grid.pts), bool)
        self._tracks: dict[int, PlayerTrack] = {}
        self._sums: Counter = Counter()
        self._cnts: Counter = Counter()
        # acumuladores por equipe
        self.cum = {t: Counter() for t in TEAM_KEYS}
        self.hi60 = {t: RollingSum(60.0, 2) for t in TEAM_KEYS}              # m total, m alta int.
        self.hi5min = {t: RollingSum(FATIGUE_WINDOW, 2) for t in TEAM_KEYS}  # m alta int., jogador·s
        self.zone_time = {t: Counter() for t in TEAM_KEYS}
        self.frame_hi = {t: 0.0 for t in TEAM_KEYS}
        self.offside_hist: deque = deque()   # (t, tids em posição de impedimento)
        self.prev_rel: dict[str, dict[int, float]] = {t: {} for t in TEAM_KEYS}
        self.alert_state: dict[str, list] = {}
        self.t_first: float | None = None

    # --- referenciais -------------------------------------------------------- #
    def attacks_right(self, t: str) -> bool:
        return t == self.left

    def depth(self, t: str, x):
        """Distância (m) da linha do próprio gol da equipe `t` até x."""
        return x if t == self.left else PITCH_LENGTH - x

    def to_x(self, t: str, depth: float) -> float:
        return depth if t == self.left else PITCH_LENGTH - depth

    def behind_visible(self, t: str, depth: float, goal_zone: float = 5.0, min_frac: float = 0.7) -> bool:
        """True se o campo entre `depth` e o próprio gol de `t` aparece na imagem.

        Sem isso, o último jogador visível pode não ser o último da equipe (defensores fora do
        quadro) e a altura da linha defensiva e a linha de impedimento sairiam erradas. Os
        primeiros `goal_zone` m (pequena área, onde fica o goleiro) não precisam estar visíveis.
        """
        if depth <= goal_zone:
            return True
        d = self.depth(t, self.vor_grid.pts[:, 0])
        band = (d >= goal_zone) & (d < depth)
        return bool(band.any() and self._vis[band].mean() >= min_frac)

    # --- entrada a partir do FrameRecord ------------------------------------- #
    def update_record(self, rec: "FrameRecord", names: list[str], margin: float = 3.0,
                      enter_margin: float = 1.0) -> dict:
        """Atletas a até `enter_margin` m fora das linhas entram nas métricas e só saem além de
        `margin` m (histerese por track): quem fica na lateral (reservas, comissão técnica
        classificados como jogador) não entra e sai a cada quadro."""
        people, ball, ball_conf = [], None, -1.0
        in_pitch = set()
        if rec.pts is not None:
            for k, cid in enumerate(rec.det.class_id):
                x, y = rec.pts[k]
                if not (np.isfinite(x) and np.isfinite(y)):
                    continue
                out_m = max(-x, x - PITCH_LENGTH, -y, y - PITCH_WIDTH, 0.0)  # metros fora das linhas
                tid = int(rec.track[k])
                lim = margin if (tid < 0 or tid in self.in_pitch) else enter_margin
                if out_m > lim:
                    continue
                if tid >= 0:
                    in_pitch.add(tid)
                name = class_name(names, int(cid))
                if name in ("player", "goalkeeper") and rec.teams[k] >= 0:
                    people.append(TMPerson(TEAM_SHORT[rec.teams[k]], name == "goalkeeper",
                                           int(rec.track[k]), np.array([x, y], float),
                                           int(rec.flag[k]) == POS_INTERP))
                elif name == "ball" and rec.det.confidence[k] > ball_conf:
                    ball, ball_conf = np.array([x, y], float), float(rec.det.confidence[k])
        if rec.pts is not None:
            self.in_pitch = in_pitch | {t for t in self.in_pitch if t not in set(rec.track.tolist())
                                        and t in self.kin.tracks}
        poss = TEAM_SHORT[rec.poss] if rec.poss is not None and rec.poss >= 0 else None
        return self.update(rec.idx, rec.ts, people, ball, poss, rec.H, HOMOGRAPHY_QUALITY.get(rec.pitch_src, 1.0),
                           ball_aerial=rec.ball_aerial, src=rec.pitch_src)

    # --- quadro --------------------------------------------------------------- #
    def update(self, frame: int, ts: float, people: list[TMPerson], ball: np.ndarray | None,
               poss: str | None, H: np.ndarray | None, quality: float = 1.0, ball_aerial: bool = False,
               src: str = "") -> dict:
        dt = 0.0 if self.last_ts is None else max(0.0, min(ts - self.last_ts, 1.0))
        self.last_ts = ts
        self.t_first = ts if self.t_first is None else self.t_first
        self._vis = self.vor_grid.visible(H, self.img_size)
        tracks, kin_events = self.kin.update(ts, people, quality)
        self._tracks = tracks
        # todas as métricas usam a posição filtrada pelo Kalman (já sem o erro comum da homografia)
        people = [TMPerson(p.team, p.gk, p.tid,
                           tracks[p.tid].s[:2].copy() if p.tid in tracks else p.pos - self.kin.common, p.interp)
                  for p in people]
        self._track_presence(ts, people)
        ghosts = self._ghosts(ts, tracks)
        vel = {tid: tr.v for tid, tr in tracks.items() if tr.t == ts}
        ball, ball_v = self._ball(ts, ball, ball_aerial)

        transfer = self.owner.update(ts, people, ball)
        if poss is None and self.owner.owner:
            poss = self.owner.owner["team"]
        self.left, self.side_ok = self.side.update(people, vel, poss, ts)

        out: dict = {"frame": frame, "timestamp": ts, "posse": poss or "", "lado_esquerdo": self.left,
                     "lado_confirmado": int(self.side_ok),
                     "correcao_comum_m": float(np.linalg.norm(self.kin.common))}
        by_team = {t: [p for p in people if p.team == t] for t in TEAM_KEYS}
        self.shapes = {"hull": {}, "offside": {}}
        # forma e espaço: só track_ids estáveis (`_is_stable`) + quem saiu do quadro há pouco;
        # uma detecção que pisca (gandula na lateral, falso positivo) não mexe no bloco
        stable = {t: [p for p in by_team[t] if self._is_stable(p.tid, ts)] + ghosts[t] for t in TEAM_KEYS}
        team_v = {t: self._shape(t, by_team[t], stable[t], vel, out, ts) for t in TEAM_KEYS}
        self._interaction(frame, ts, by_team, stable, vel, ball, poss, H, out)
        out["sinc_vx_A_B"] = self.corr_teams.update(ts, team_v["A"][0], team_v["B"][0])
        for t in TEAM_KEYS:
            out[f"{t}_sinc_vx_bola"] = self.corr_ball[t].update(ts, team_v[t][0], ball_v[0])
        self._displacement(frame, ts, by_team, tracks, ball, poss, team_v, out)
        for tr, e in kin_events:
            self._kin_event(frame, ts, tr, e)
        if transfer:
            self._transfer(frame, ts, transfer, by_team)
        if ball is not None and poss in TEAM_KEYS:
            zone = self.zone_prev = pitch_zone_hyst(ball, self.zone_prev)
            self.zone_time[poss][zone] += dt
            out["zona_bola"] = zone
        self._transitions(frame, ts, by_team, vel, ball, poss, team_v, out)
        self._alerts(frame, ts, by_team, ball, poss, out)
        self._cumulative(out)
        if not self.side_ok:  # sentido de ataque desconhecido: não publica o que depende dele
            for k in DIRECTIONAL_FIELDS:
                out.pop(k, None)
            self.shapes["offside"] = {}

        self.raw_row = {}
        for k in TEAM_METRIC_FIELDS:  # as médias do resumo usam os valores brutos
            v = out.get(k, "")
            if isinstance(v, (float, np.floating, int, np.integer)) and k not in ("frame", "lado_confirmado"):
                if np.isfinite(v):
                    self._sums[k] += float(v)
                    self._cnts[k] += 1
            self.raw_row[k] = fmt_value(v)
        self.last = self.smoother(ts, out, quality, frozen=src in ("hold", "none"))
        return {k: fmt_value(self.last.get(k, "")) for k in TEAM_METRIC_FIELDS}

    def _track_presence(self, ts: float, people: list[TMPerson], window: float = 0.5) -> None:
        self.frame_hist.append(ts)
        while ts - self.frame_hist[0] > window:
            self.frame_hist.popleft()
        for p in people:
            if p.tid < 0:
                continue
            self.first_seen.setdefault(p.tid, ts)
            h = self.seen_hist.setdefault(p.tid, deque())
            h.append(ts)
        for tid in list(self.seen_hist):
            h = self.seen_hist[tid]
            while h and ts - h[0] > window:
                h.popleft()
            if not h and tid not in self.kin.tracks:
                del self.seen_hist[tid]
                self.first_seen.pop(tid, None)
                self.stable_ids.discard(tid)

    def _is_stable(self, tid: int, ts: float) -> bool:
        """Track visto há ≥ 0,3 s e em ≥ 60% dos quadros do último 0,5 s (sai abaixo de 30%).

        Detecções que piscam (reservas na lateral, falsos positivos) não mexem na forma da equipe.
        """
        if tid < 0 or tid not in self.first_seen or ts - self.first_seen[tid] < 0.3:
            return False
        frac = len(self.seen_hist.get(tid, ())) / max(1, len(self.frame_hist))
        ok = frac >= (0.3 if tid in self.stable_ids else 0.6)
        (self.stable_ids.add if ok else self.stable_ids.discard)(tid)
        return ok

    def _ghosts(self, ts: float, seen: dict) -> dict[str, list[TMPerson]]:
        """Atletas que saíram do quadro há até `persist` s, na posição prevista pelo Kalman.

        Entram só nas métricas de forma e espaço (centroide com peso que decai, extensão, hull,
        linhas, Voronoi, pitch control): sem eles, a forma salta sempre que alguém sai da imagem.
        """
        out: dict[str, list[TMPerson]] = {t: [] for t in TEAM_KEYS}
        if self.persist <= 0:
            return out
        for tid, tr in self.kin.tracks.items():
            age = ts - tr.t
            if tid in seen or not 0 < age <= self.persist or not tr.warm(tr.t) or ts - self.first_seen.get(tid, ts) < 0.5:
                continue
            v = tr.v if np.isfinite(tr.v).all() else np.zeros(2)
            pos = np.clip(tr.s[:2] + v * min(age, 0.5), [0, 0], [PITCH_LENGTH, PITCH_WIDTH])
            out[tr.team].append(TMPerson(tr.team, tr.gk, tid, pos, ghost=True, w=1 - age / self.persist))
        return out

    def _ball(self, ts: float, ball: np.ndarray | None, aerial: bool) -> tuple[np.ndarray | None, np.ndarray]:
        """Bola filtrada por um Kalman no campo e a velocidade dela (do estado do filtro).

        Bola no alto não entra (a projeção no gramado está errada). Reinicia o filtro depois de
        0,7 s sem bola ou num salto acima de 45 m/s (outra bola, corte de câmera).
        """
        nan2 = np.full(2, np.nan)
        if ball is None or aerial:
            return None, nan2
        kf = self.ball_kf
        if kf.active and ts <= kf.t:
            return kf.pos, nan2
        if kf.active:
            pred, _ = kf.predict(ts)
            dtb = ts - kf.t
            if dtb > 0.7 or np.linalg.norm(ball - pred) > max(3.0, 45.0 * dtb):
                kf.reset(ball, ts)
            else:
                kf.update(ball, ts)
        else:
            kf.reset(ball, ts)
        v = kf.vel if kf.n >= 3 else nan2
        return kf.pos, (v if np.hypot(*v) <= 40.0 else nan2)

    def _event(self, frame: int, ts: float, evento: str, equipe: str, valor, detalhe: str = "") -> None:
        self.events.append({"frame": frame, "timestamp": round(ts, 3), "evento": evento,
                            "equipe": equipe, "valor": valor, "detalhe": detalhe})

    def pop_events(self) -> list[dict]:
        ev, self.events = sorted(self.events, key=lambda e: e["timestamp"]), []
        return ev

    def _alert(self, key: str, cond: bool, ts: float, min_dur: float, cooldown: float) -> bool:
        """True quando `cond` vale há `min_dur` s, no máximo uma vez a cada `cooldown` s."""
        st = self.alert_state.setdefault(key, [None, -np.inf])
        if not cond:
            st[0] = None
            return False
        if st[0] is None:
            st[0] = ts
        if ts - st[0] >= min_dur and ts - st[1] >= cooldown:
            st[1] = ts
            return True
        return False

    # --- forma da equipe ------------------------------------------------------ #
    def _shape(self, t: str, ps: list[TMPerson], stable: list[TMPerson], vel: dict, out: dict,
               ts: float) -> np.ndarray:
        """`ps` = visíveis no quadro (contagem e velocidades); `stable` = geometria (ver `update`)."""
        field_ps = [p for p in ps if not p.gk]
        field_all = [p for p in stable if not p.gk]
        P = np.array([p.pos for p in field_all]).reshape(-1, 2)
        wts = np.array([p.w for p in field_all])
        n = len(P)
        # poucos jogadores: forma sem sentido
        ok = n >= max(2, self.shape_min) and sum(not p.ghost for p in field_all) >= 2
        pre = f"{t}_"
        out[pre + "n"] = len(ps)
        out[pre + "goleiro_visivel"] = int(any(p.gk for p in ps))
        c = (wts @ P) / wts.sum() if n else np.full(2, np.nan)
        out[pre + "centroide_x"], out[pre + "centroide_y"] = float(c[0]), float(c[1])
        out[pre + "comprimento"] = float(np.ptp(P[:, 0])) if ok else np.nan
        out[pre + "largura"] = float(np.ptp(P[:, 1])) if ok else np.nan
        out[pre + "area_hull"] = hull_area(P) if ok else np.nan
        if ok and n >= 3:
            self.shapes["hull"][t] = cv2.convexHull(P.astype(np.float32)).reshape(-1, 2)
        out[pre + "stretch_index"] = float(np.linalg.norm(P - c, axis=1).mean()) if ok else np.nan
        d = self.depth(t, P[:, 0]) if n else np.zeros(0)
        out[pre + "altura_linha_def"] = (float(d.min()) if n and self.behind_visible(t, float(d.min()))
                                         else np.nan)

        # linhas (defesa / meio / ataque): k-means 1D na profundidade dos jogadores de linha
        form, gap_dm, gap_ma = "", np.nan, np.nan
        if n >= 6:
            groups = split_lines(d)
            means = [float(d[g].mean()) for g in groups]
            gap_dm, gap_ma = means[1] - means[0], means[2] - means[1]
            form = "-".join(str(len(g)) for g in groups)
            if len(groups[0]) >= 2:
                # desalinhamento: desvio-padrão da profundidade da linha de defesa
                out[pre + "desalinhamento_def"] = float(d[groups[0]].std())
        out[pre + "dist_def_meio"], out[pre + "dist_meio_ata"] = gap_dm, gap_ma
        out[pre + "linhas"] = form
        out[pre + "formacao_janela"] = self.formation[t].update(ts, form if self.side_ok else "")

        # velocidade coletiva = média das velocidades dos jogadores (a derivada do centroide salta
        # quando alguém entra ou sai do quadro)
        V = np.array([vel[p.tid] for p in field_ps if p.tid in vel and np.isfinite(vel[p.tid]).all()]).reshape(-1, 2)
        tv = V.mean(0) if len(V) >= 2 else np.full(2, np.nan)
        out[pre + "vel_progressao"] = float((1 if self.attacks_right(t) else -1) * tv[0])
        out[pre + "vel_lateral"] = float(tv[1])
        out[pre + "vel_media"] = float(np.linalg.norm(V, axis=1).mean()) if len(V) >= 2 else np.nan
        mv = V[np.linalg.norm(V, axis=1) > 1.0]
        out[pre + "polarizacao"] = (float(np.linalg.norm((mv / np.linalg.norm(mv, axis=1)[:, None]).mean(0)))
                                    if len(mv) >= 3 else np.nan)
        return tv

    # --- interação entre equipes --------------------------------------------- #
    def _interaction(self, frame: int, ts: float, by_team: dict, stable: dict, vel: dict,
                     ball: np.ndarray | None, poss: str | None, H: np.ndarray | None, out: dict) -> None:
        cA = np.array([out["A_centroide_x"], out["A_centroide_y"]])
        cB = np.array([out["B_centroide_x"], out["B_centroide_y"]])
        out["dist_centroides"] = float(np.linalg.norm(cA - cB))
        both = bool(by_team["A"]) and bool(by_team["B"])

        # Voronoi na grade, só na parte visível do campo
        vis = self._vis
        out["campo_visivel_m2"] = float(vis.sum() * self.vor_grid.cell_area)
        with_ghosts = stable
        both = both and bool(stable["A"]) and bool(stable["B"])
        if both and vis.any():
            everyone = with_ghosts["A"] + with_ghosts["B"]
            G = self.vor_grid.pts[vis]
            k, _ = nearest_index(G, np.array([p.pos for p in everyone]))
            is_a = np.array([everyone[i].team == "A" for i in k])
            share = 100 * float(is_a.mean())
            out["A_voronoi_pct"], out["B_voronoi_pct"] = share, 100 - share
            if ball is not None:
                # janela fixa em volta da bola: varia menos com o enquadramento da câmera
                reg = (np.abs(G - ball) <= self.ball_region).all(1)
                if reg.sum() >= 50:
                    share = 100 * float(is_a[reg].mean())
                    out["A_voronoi_regiao_bola_pct"], out["B_voronoi_regiao_bola_pct"] = share, 100 - share

        # pitch control: recalculado a cada pc_every s; entre um cálculo e outro o valor exibido vai
        # em rampa do anterior ao novo (sem degraus; atraso de pc_every s). Velocidade só de tracks
        # com ≥ 5 medidas (a dos tracks novos ainda é ruído do Kalman).
        if ts - self.last_pc_t >= self.pc_every - 1e-6:
            vel_pc = {tid: v for tid, v in vel.items() if tid in self._tracks and self._tracks[tid].n >= 5}
            self.pc_prev = self._pc_now(ts)
            self.last_pc = self._pitch_control(with_ghosts, vel_pc, ball, poss, H) if both else {}
            self.last_pc_t = ts
        out.update(self._pc_now(ts))

        # espaço: distância média de cada jogador ao adversário mais próximo
        for t in TEAM_KEYS:
            mine = np.array([p.pos for p in by_team[t]]).reshape(-1, 2)
            opp = np.array([p.pos for p in by_team[other_team(t)]]).reshape(-1, 2)
            if len(mine) and len(opp):
                out[f"{t}_dist_adv_mais_prox"] = float(nearest_index(mine, opp)[1].mean())

        # superioridade numérica (A − B) por terço (eixo x) e corredor (eixo y); cada atleta só muda
        # de faixa depois de passar 1 m da fronteira (histerese por track)
        w3 = PITCH_WIDTH / 3
        cnt = {(ax, t): [0, 0, 0] for ax in "xy" for t in TEAM_KEYS}
        mem = {}
        for t in TEAM_KEYS:
            for p in by_team[t]:
                for ax, edges, v in (("x", (35.0, 70.0), p.pos[0]), ("y", (w3, 2 * w3), p.pos[1])):
                    i = band_hyst(float(v), edges, self.band_mem.get((ax, p.tid)) if p.tid >= 0 else None, 1.0)
                    if p.tid >= 0:
                        mem[(ax, p.tid)] = i
                    cnt[(ax, t)][i] += 1
        self.band_mem = mem
        for i, name in enumerate(("esq", "meio", "dir")):
            out[f"sup_terco_{name}_A_menos_B"] = cnt[("x", "A")][i] - cnt[("x", "B")][i]
        for i in range(3):
            out[f"sup_corredor{i + 1}_A_menos_B"] = cnt[("y", "A")][i] - cnt[("y", "B")][i]

        # bola: pressão (quantos, quão perto e quão rápido chegam), superioridade, passes, ameaça
        if ball is not None and poss in TEAM_KEYS:
            opp_ps = by_team[other_team(poss)]
            opp = np.array([p.pos for p in opp_ps]).reshape(-1, 2)
            mine = np.array([p.pos for p in by_team[poss]]).reshape(-1, 2)
            dopp = np.linalg.norm(opp - ball, axis=1)
            dmine = np.linalg.norm(mine - ball, axis=1)
            # histerese por atleta: entra no raio e só sai 1 m além dele
            def inside(ps, dd, r, memo):
                return np.array([d <= (r + 1.0 if p.tid >= 0 and p.tid in memo else r) for p, d in zip(ps, dd)], bool)
            in_press = inside(opp_ps, dopp, self.pressure_radius, self.press_mem)
            self.press_mem = {p.tid for p, i in zip(opp_ps, in_press) if i and p.tid >= 0}
            in_mine = inside(by_team[poss], dmine, 10.0, self.sup_mem)
            in_opp = inside(opp_ps, dopp, 10.0, self.sup_mem)
            self.sup_mem = {p.tid for p, i in zip(by_team[poss] + opp_ps, np.r_[in_mine, in_opp]) if i and p.tid >= 0}
            out["pressao_adv_5m"] = int(in_press.sum())
            out["pressao_dist_adv"] = float(dopp.min()) if len(dopp) else np.nan
            closing = [float(vel[p.tid] @ (ball - p.pos) / dd) for p, dd in zip(opp_ps, dopp)
                       if dd <= self.pressure_radius and dd > 0.3 and p.tid in vel and np.isfinite(vel[p.tid]).all()]
            out["pressao_vel_aproximacao"] = float(np.mean(closing)) if closing else np.nan
            out["sup_local_bola"] = int(in_mine.sum() - in_opp.sum())
            out["ameaca_bola"] = float(self.threat(ball[None], self.attacks_right(poss))[0])
            self._passing_lanes(ts, by_team, ball, poss, out)

        offside_now: set[int] = set()
        for d in TEAM_KEYS:
            offside_now |= self._offside(frame, ts, d, by_team, ball, out)
        self.offside_hist.append((ts, offside_now))
        while ts - self.offside_hist[0][0] > 3.0:
            self.offside_hist.popleft()

    def _pitch_control(self, by_team: dict, vel: dict, ball: np.ndarray | None, poss: str | None,
                       H: np.ndarray | None) -> dict:
        """Controle do campo por tempo de chegada + logística (na linha de Spearman 2017).

        Cada jogador chega a um ponto em: tempo de reação (seguindo na velocidade atual) +
        distância restante / velocidade máxima. P(A controla) = logística(T_B − T_A).
        """
        res: dict = {}
        vis = self.pc_grid.visible(H, self.img_size)
        if not vis.any():
            return res
        G = self.pc_grid.pts[vis]
        if ball is not None:
            G = np.vstack([G, ball])

        def arrival(ps: list[TMPerson]) -> np.ndarray:
            T = np.full(len(G), np.inf)
            for p in ps:
                v = vel.get(p.tid)
                start = p.pos + (v * self.reaction_time if v is not None and np.isfinite(v).all() else 0)
                T = np.minimum(T, self.reaction_time + np.linalg.norm(G - start, axis=1) / self.vmax)
            return T

        k = np.pi / np.sqrt(3) / self.pc_sigma
        pA = 1 / (1 + np.exp(-k * np.clip(arrival(by_team["B"]) - arrival(by_team["A"]), -50, 50)))
        if ball is not None:
            pa_ball, pA, G = float(pA[-1]), pA[:-1], G[:-1]
            if poss in TEAM_KEYS:
                res["pitch_control_bola_posse"] = 100 * (pa_ball if poss == "A" else 1 - pa_ball)
        res["A_pitch_control_pct"] = 100 * float(pA.mean())
        res["B_pitch_control_pct"] = 100 - res["A_pitch_control_pct"]
        if ball is not None:
            reg = (np.abs(G - ball) <= self.ball_region).all(1)
            if reg.sum() >= 12:
                res["A_pitch_control_regiao_bola_pct"] = 100 * float(pA[reg].mean())
                res["B_pitch_control_regiao_bola_pct"] = 100 - res["A_pitch_control_regiao_bola_pct"]
        for t, pc in (("A", pA), ("B", 1 - pA)):
            w = self.threat(G, self.attacks_right(t))
            if w.sum() > 1e-9:
                res[f"{t}_controle_ponderado_ameaca"] = 100 * float((pc * w).sum() / w.sum())
        return res

    def _pc_now(self, ts: float) -> dict:
        """Pitch control exibido em `ts`: rampa linear do cálculo anterior ao último."""
        a = min(1.0, (ts - self.last_pc_t) / self.pc_every) if self.pc_every > 0 else 1.0
        return {k: (self.pc_prev[k] + a * (v - self.pc_prev[k]) if k in self.pc_prev else v)
                for k, v in self.last_pc.items()}

    def _passing_lanes(self, ts: float, by_team: dict, ball: np.ndarray, poss: str, out: dict) -> None:
        """Companheiros do jogador com a bola sem adversário no corredor do passe."""
        mine = by_team[poss]
        if not mine:
            return
        cur = self.owner.current(ts)
        carrier = next((p for p in mine if cur and p.tid == cur["tid"]), None)
        if carrier is None:
            d = [float(np.linalg.norm(p.pos - ball)) for p in mine]
            carrier = mine[int(np.argmin(d))] if min(d) <= 3.0 else None
        if carrier is None:
            return
        opp = np.array([p.pos for p in by_team[other_team(poss)]]).reshape(-1, 2)
        n_open = n_prog = 0
        for p in mine:
            if p is carrier:
                continue
            if len(opp):
                dist, u = seg_point_dist(carrier.pos, p.pos, opp)
                length = float(np.linalg.norm(p.pos - carrier.pos))
                # o corredor alarga com a distância: o adversário tem mais tempo para chegar
                if (dist < self.lane_width + 0.1 * u * length).any():
                    continue
            n_open += 1
            if self.depth(poss, p.pos[0]) - self.depth(poss, carrier.pos[0]) >= 5.0:
                n_prog += 1
        out["linhas_passe"], out["linhas_passe_progressivas"] = n_open, n_prog

    def _offside(self, frame: int, ts: float, d: str, by_team: dict, ball: np.ndarray | None,
                 out: dict) -> set[int]:
        """Linha de impedimento da equipe `d` (que defende), atacantes à frente dela e corridas.

        Linha = penúltimo defensor (com o goleiro visível) ou último jogador de linha (sem o
        goleiro na imagem, supõe que ele está atrás de todos), limitada pela bola e pelo meio-campo.
        Só é calculada se a faixa atrás da linha estiver visível. Corrida em profundidade = atacante
        que cruza a linha rumo ao gol a ≥ 20 km/h. Devolve os track_ids em posição de impedimento.
        """
        att = other_team(d)
        prev, self.prev_rel[d] = self.prev_rel[d], {}
        ps = by_team[d]
        depths = sorted(float(self.depth(d, p.pos[0])) for p in ps)
        if any(p.gk for p in ps):
            if len(depths) < 2:
                return set()
            line = depths[1]
        else:
            if not depths:
                return set()
            line = depths[0]
        if not self.behind_visible(d, line):
            return set()
        if ball is not None:
            line = min(line, float(self.depth(d, ball[0])))
        line = min(line, PITCH_LENGTH / 2)
        x = self.to_x(d, line)
        ahead = set()
        for p in by_team[att]:
            rel = float(self.depth(d, p.pos[0])) - line  # < 0: à frente da linha
            if rel < 0:
                ahead.add(p.tid)
            if p.tid < 0:
                continue
            self.prev_rel[d][p.tid] = rel
            tr = self._tracks.get(p.tid)
            if (self.side_ok and tr is not None and prev.get(p.tid, -1.0) > 0 >= rel
                    and tr.speed >= HI_SPEED and (1 if self.attacks_right(att) else -1) * tr.v[0] > 3.0):
                self.cum[att]["corridas_profundidade"] += 1
                self._event(frame, ts, "corrida_profundidade", att, round(tr.speed * 3.6, 1),
                            f"track={p.tid}; vel_kmh; linha_x={x:.1f}")
        out[f"linha_impedimento_def_{d}_x"] = x
        out[f"impedidos_contra_{d}"] = len(ahead)
        self.shapes["offside"][d] = x
        return ahead

    # --- deslocamento --------------------------------------------------------- #
    def _displacement(self, frame: int, ts: float, by_team: dict, tracks: dict, ball: np.ndarray | None,
                      poss: str | None, team_v: dict, out: dict) -> None:
        """Agregados de deslocamento por equipe e linhas por jogador."""
        owner = self.owner.current(ts)
        self.player_rows = []
        for t in TEAM_KEYS:
            pre = f"{t}_"
            trs = [tracks[p.tid] for p in by_team[t] if p.tid in tracks and tracks[p.tid].t == ts]
            warm = [tr for tr in trs if tr.warm(ts) and np.isfinite(tr.speed)]
            inc = sum(tr.last_d for tr in warm)
            inc_hi = sum(tr.last_hi for tr in warm)
            pl_s = sum(tr.last_dt for tr in warm)  # jogador·segundo observados neste quadro
            self.frame_hi[t] = inc_hi
            c = self.cum[t]
            c["dist"] += inc
            c["dist_hi"] += inc_hi
            c["jog_s"] += pl_s
            if poss == t:
                c["dist_com_posse"] += inc
            elif poss in TEAM_KEYS:
                c["dist_sem_posse"] += inc
            if owner and owner["team"] == t and owner["tid"] in tracks and tracks[owner["tid"]].t == ts:
                tr = tracks[owner["tid"]]
                tr.carry += tr.last_d
                c["dist_conducao"] += tr.last_d
            out[pre + "dist_m_min"] = float(np.mean([tr.speed for tr in warm]) * 60) if warm else np.nan
            pw = [tr.power for tr in warm if np.isfinite(tr.power)]
            out[pre + "potencia_met_media"] = float(np.mean(pw)) if pw else np.nan
            tot60, hi60 = self.hi60[t].add(ts, [inc, inc_hi])
            out[pre + "pct_alta_int_60s"] = 100 * hi60 / tot60 if tot60 > 1.0 else np.nan
            hi5, ps5 = self.hi5min[t].add(ts, [inc_hi, pl_s])
            if ts - self.t_first > FATIGUE_WINDOW and c["dist_hi"] > 0 and ps5 > 0:
                # alta intensidade por jogador-minuto nos últimos 5 min / média do jogo
                out[pre + "indice_fadiga"] = (hi5 / ps5) / (c["dist_hi"] / c["jog_s"])
            syncs = []
            for tr in warm:
                tr.sync_val = tr.sync.update(ts, tr.v[0], team_v[t][0])
                if np.isfinite(tr.sync_val):
                    syncs.append(tr.sync_val)
            out[pre + "sinc_jogadores"] = float(np.mean(syncs)) if syncs else np.nan
            if ball is not None:
                n = 0
                for tr in warm:
                    r = ball - tr.s[:2]
                    dd = float(np.linalg.norm(r))
                    if 0.3 < dd <= 15 and float(tr.v @ r) / dd >= 2.0:
                        n += 1
                out[pre + "jog_rumo_bola"] = n

        # linhas por jogador
        for p in by_team["A"] + by_team["B"]:
            tr = tracks.get(p.tid)
            if tr is None or tr.t != ts:
                continue
            el = ts - tr.t0
            opp = [q.pos for q in by_team[other_team(p.team)]]
            row = {"frame": frame, "timestamp": ts, "track_id": tr.tid, "segmento": tr.seg, "equipe": tr.team,
                   "goleiro": int(tr.gk), "x": tr.s[0], "y": tr.s[1], "vx": tr.v[0], "vy": tr.v[1],
                   "vel_kmh": tr.speed * 3.6, "acel": tr.acc, "faixa": tr.zone, "dist": tr.dist,
                   "vel_max_kmh": tr.vmax * 3.6, "sprints": tr.sprints, "mud_direcao": tr.cod,
                   "carga": tr.load, "pot_met": tr.power, "energia": tr.energy,
                   "dist_m_min": tr.dist / el * 60 if el >= 5 else np.nan,
                   "alta_int_m_min_5min": tr.hi_win.s[0] / min(FATIGUE_WINDOW, max(el, 1e-6)) * 60,
                   "indice_fadiga": tr.fatigue_val, "sinc_equipe": tr.sync_val,
                   "espaco_livre": float(min(np.linalg.norm(np.array(opp) - tr.s[:2], axis=1))) if opp else np.nan,
                   "com_bola": int(bool(owner and owner["tid"] == tr.tid)), "dist_conducao": tr.carry,
                   "tempo_visivel": el}
            row.update({f"dist_{z}": dd for z, dd in zip(ZONE_NAMES, tr.zone_dist)})
            row.update({k: tr.acc_count[k] for k in tr.acc_open})
            if ball is not None:
                r = ball - tr.s[:2]
                dd = float(np.linalg.norm(r))
                row["dist_bola"] = dd
                row["vel_rumo_bola"] = float(tr.v @ r) / dd if dd > 0.3 else np.nan
            if not tr.warm(ts):
                for k in ("vx", "vy", "vel_kmh", "acel", "faixa", "pot_met", "sinc_equipe", "vel_rumo_bola"):
                    row[k] = np.nan if k != "faixa" else ""
            self.player_rows.append({k: fmt_value(row.get(k, "")) for k in PLAYER_METRIC_FIELDS})

    def _kin_event(self, frame: int, ts: float, tr: PlayerTrack, e: dict) -> None:
        detalhe = f"track={tr.tid}; {e['detalhe']}"
        if e["evento"] == "sprint":
            self.cum[tr.team]["sprints"] += 1
            disp = e.get("desloc")
            if self.side_ok and disp is not None and np.linalg.norm(disp) > 1:
                cos = (1 if self.attacks_right(tr.team) else -1) * disp[0] / np.linalg.norm(disp)
                direcao = "rumo_gol_adv" if cos > 0.5 else ("rumo_proprio_gol" if cos < -0.5 else "lateral")
                detalhe += f"; direcao={direcao}"
        else:
            self.cum[tr.team]["acel_intensas"] += 1
        self._event(frame, ts, e["evento"], tr.team, e["valor"], detalhe)

    # --- passes, perdas e PPDA ----------------------------------------------- #
    def _transfer(self, frame: int, ts: float, tr: dict, by_team: dict) -> None:
        src, dst, dist = tr["de"], tr["para"], tr["dist"]
        a, b = src["pos"], dst["pos"]
        if tr["tipo"] == "passe":
            t = src["team"]
            c = self.cum[t]
            c["passes"] += 1
            info = [f"de=({a[0]:.0f},{a[1]:.0f})", f"para=({b[0]:.0f},{b[1]:.0f})"]
            rec_tr = self._tracks.get(dst["tid"])
            if rec_tr is not None:
                info.append(f"desloc_receptor_2s={rec_tr.displacement(2.0):.1f}m")
            if self.side_ok:
                da, db = float(self.depth(t, a[0])), float(self.depth(t, b[0]))
                prog = db - da >= 10.0
                c["passes_progressivos"] += int(prog)
                # adversários entre a bola antes e depois do passe (linhas superadas)
                beaten = sum(da < self.depth(t, q.pos[0]) < db for q in by_team[other_team(t)]) if db > da else 0
                info += [f"progressivo={int(prog)}", f"adv_superados={beaten}"]
                if da < 0.6 * PITCH_LENGTH:  # passe no próprio 60%: entra no PPDA do adversário
                    self.cum[other_team(t)]["ppda_passes"] += 1
                # receptor em posição de impedimento quando a bola saiu
                at_release = [s for tt, s in self.offside_hist if tt <= src["t"] + 1e-6]
                if at_release and dst["tid"] in at_release[-1]:
                    self._event(frame, ts, "impedimento_no_passe", t, "", f"track={dst['tid']}")
            self._event(frame, ts, "passe", t, round(dist, 1), "; ".join(info))
            return
        lost, won = src["team"], dst["team"]
        self.cum[lost]["perdas"] += 1
        self.cum[won]["recuperacoes"] += 1
        where = f"x={b[0]:.1f}; y={b[1]:.1f}; zona={pitch_zone(b)}"
        self._event(frame, ts, "perda_de_bola", lost, round(dist, 1), f"recuperada_por={won}; {where}")
        self._event(frame, ts, "recuperacao", won, "", f"track={dst['tid']}; {where}")
        if self.side_ok and self.depth(won, b[0]) > 0.4 * PITCH_LENGTH:
            self.cum[won]["ppda_acoes"] += 1  # ação defensiva no campo de ataque (60% do adversário)

    def _cumulative(self, out: dict) -> None:
        for t in TEAM_KEYS:
            c, pre = self.cum[t], f"{t}_"
            out[pre + "dist_acum"] = float(c["dist"])
            for k in ("dist_com_posse", "dist_sem_posse", "dist_conducao"):
                out[pre + k] = float(c[k])
            out[pre + "sprints_acum"] = c["sprints"]
            out[pre + "acel_intensas_acum"] = c["acel_intensas"]
            out[pre + "corridas_profundidade"] = c["corridas_profundidade"]
            out[pre + "passes"] = c["passes"]
            out[pre + "passes_progressivos"] = c["passes_progressivos"]
            out[pre + "perdas"], out[pre + "recuperacoes"] = c["perdas"], c["recuperacoes"]
            tries = c["passes"] + c["perdas"]
            out[pre + "passes_certos_pct"] = 100 * c["passes"] / tries if tries else np.nan
            # PPDA: passes do adversário no 60% dele / ações defensivas da equipe nessa área
            out[pre + "ppda"] = c["ppda_passes"] / c["ppda_acoes"] if c["ppda_acoes"] else np.nan

    # --- trocas de posse: pressão pós-perda, reação e transição -------------- #
    def _transitions(self, frame: int, ts: float, by_team: dict, vel: dict, ball: np.ndarray | None,
                     poss: str | None, team_v: dict, out: dict) -> None:
        if poss in TEAM_KEYS and self.last_poss in TEAM_KEYS and poss != self.last_poss:
            self._event(frame, ts, "troca_posse", poss, "", f"perdeu={self.last_poss}")
            for w in self.windows:
                if w.recovered is None and poss == w.lost:
                    w.recovered = ts - w.t0
            self.windows.append(_LossWindow(ts, frame, self.last_poss, poss, out.get(f"{self.last_poss}_area_hull",
                                                                                      np.nan)))
        if poss in TEAM_KEYS:
            self.last_poss = poss

        keep = []
        for w in self.windows:
            age = ts - w.t0
            for t in TEAM_KEYS:
                w.hi[t] += self.frame_hi[t]
            area = out.get(f"{w.lost}_area_hull", np.nan)
            if w.t_compact is None and np.isfinite(w.area0) and np.isfinite(area) and area <= 0.9 * w.area0:
                w.t_compact = age  # quem perdeu reduziu a área ocupada em 10%
            if ball is not None:
                mine = by_team[w.lost]
                dist = [float(np.linalg.norm(p.pos - ball)) for p in mine]
                if w.t_press is None and dist and min(dist) <= self.pressure_radius:
                    w.t_press = age  # primeiro jogador de quem perdeu a 5 m da bola
                if self.side_ok:
                    bd = float(self.depth(w.won, ball[0]))
                    w.ball_d0 = bd if w.ball_d0 is None else w.ball_d0
                    w.ball_d = bd
                    if age <= self.press_window:
                        w.ball_d5 = bd
                    if not w.counter and w.ball_d - w.ball_d0 >= 20.0:
                        w.counter = True
                        self._event(frame, ts, "contra_ataque", w.won, round(w.ball_d - w.ball_d0, 1),
                                    f"progressao_bola_m_em={age:.1f}s")
                if age <= self.press_window:
                    n_press = sum(x <= self.press_radius for x in dist)
                    w.press_n.append(n_press)
                    out[f"{w.lost}_pressing_pos_perda"] = n_press
                    for p, dd in zip(mine, dist):
                        v = vel.get(p.tid)
                        if 0.5 < dd <= 15 and v is not None and np.isfinite(v).all():
                            w.close_v.append(float(v @ (ball - p.pos) / dd))  # velocidade rumo à bola
            pv = (1 if self.attacks_right(w.won) else -1) * team_v[w.won][0]
            if age <= self.press_window and self.side_ok and np.isfinite(pv):
                w.prog_v.append(float(pv))
            if age >= self.recover_window or (w.recovered is not None and age >= self.press_window):
                self._close(w)
            else:
                keep.append(w)
        self.windows = keep

    def _close(self, w: _LossWindow) -> None:
        def mean(v):
            return f"{np.mean(v):.2f}" if v else "nd"

        def sec(v):
            return f"{v:.1f}s" if v is not None else "nd"

        rec = f"{w.recovered:.1f}s" if w.recovered is not None else f"nao_em_{self.recover_window:g}s"
        self._event(w.frame, w.t0, "pressao_pos_perda", w.lost, mean(w.press_n),
                    f"jogadores_a_{self.press_radius:g}m_da_bola; vel_aproximacao={mean(w.close_v)}m/s; "
                    f"t_pressao={sec(w.t_press)}; t_compactar={sec(w.t_compact)}; "
                    f"alta_int_m={w.hi[w.lost]:.0f}; recuperou={rec}")
        prog = f"{w.ball_d5 - w.ball_d0:.1f}" if w.ball_d5 is not None and w.ball_d0 is not None else "nd"
        self._event(w.frame, w.t0, "transicao", w.won, prog,
                    f"progressao_bola_m_em_{self.press_window:g}s; vel_progressao_equipe={mean(w.prog_v)}m/s; "
                    f"alta_int_m={w.hi[w.won]:.0f}")

    # --- alertas -------------------------------------------------------------- #
    def _alerts(self, frame: int, ts: float, by_team: dict, ball: np.ndarray | None, poss: str | None,
                out: dict) -> None:
        for t in TEAM_KEYS:
            v = out.get(f"{t}_desalinhamento_def", np.nan)
            if self._alert(f"desalinhada_{t}", self.side_ok and np.isfinite(v) and v > 3.0, ts, 1.0, 5.0):
                self._event(frame, ts, "linha_desalinhada", t, round(v, 1), "desvio_padrao_m_da_linha_de_defesa")
        cond, label = False, ""
        if ball is not None and poss in TEAM_KEYS:
            n_att = sum(np.linalg.norm(p.pos - ball) <= 10 for p in by_team[poss])
            n_def = sum(np.linalg.norm(p.pos - ball) <= 10 for p in by_team[other_team(poss)])
            cond, label = n_att >= 3 and n_att > n_def, f"{n_att}x{n_def}"
        if self._alert("superioridade", cond, ts, 0.5, 5.0):
            self._event(frame, ts, "superioridade_local", poss, label, "a_10m_da_bola")

    # --- fim ------------------------------------------------------------------ #
    def flush(self) -> None:
        frame, ts = (self.last.get("frame", 0), self.last_ts or 0.0)
        for tr, e in self.kin.flush():
            self._kin_event(frame, ts, tr, e)
        for w in self.windows:
            self._close(w)
        self.windows = []

    def means(self) -> dict[str, float]:
        return {k: self._sums[k] / self._cnts[k] for k in self._cnts if self._cnts[k]}

    def player_summary(self, min_time: float = 1.0) -> list[dict]:
        trs = self.kin.done + list(self.kin.tracks.values())
        rows = [tr.summary() for tr in sorted(trs, key=lambda tr: (tr.tid, tr.seg)) if tr.t - tr.t0 >= min_time]
        return [{k: fmt_value(r.get(k, "")) for k in PLAYER_SUMMARY_FIELDS} for r in rows]

    def team_summary(self) -> list[dict]:
        """Totais do trecho por equipe (métrica, A, B), incluindo a posse por zona em segundos."""
        rows = []

        def add(name, fn):
            rows.append({"metrica": name, **{t: fmt_value(fn(t)) for t in TEAM_KEYS}})

        cum = self.cum
        add("dist_total_m", lambda t: float(cum[t]["dist"]))
        add("dist_m_min_por_jogador", lambda t: cum[t]["dist"] / cum[t]["jog_s"] * 60 if cum[t]["jog_s"] else np.nan)
        add("pct_alta_int", lambda t: 100 * cum[t]["dist_hi"] / cum[t]["dist"] if cum[t]["dist"] else np.nan)
        for k in ("dist_com_posse", "dist_sem_posse", "dist_conducao"):
            add(f"{k}_m", lambda t, k=k: float(cum[t][k]))
        for k in ("sprints", "acel_intensas", "corridas_profundidade", "passes", "passes_progressivos",
                  "perdas", "recuperacoes"):
            add(k, lambda t, k=k: cum[t][k])
        add("passes_certos_pct", lambda t: 100 * cum[t]["passes"] / (cum[t]["passes"] + cum[t]["perdas"])
            if cum[t]["passes"] + cum[t]["perdas"] else np.nan)
        add("ppda", lambda t: cum[t]["ppda_passes"] / cum[t]["ppda_acoes"] if cum[t]["ppda_acoes"] else np.nan)
        total = {t: sum(self.zone_time[t].values()) for t in TEAM_KEYS}
        for r in range(1, ZONE_ROWS + 1):
            for c in range(1, ZONE_COLS + 1):
                z = f"x{c}y{r}"
                add(f"posse_pct_zona_{z}", lambda t, z=z: 100 * self.zone_time[t][z] / total[t] if total[t] else np.nan)
        return rows


def draw_team_panel(img: np.ndarray, m: dict, colors: list, bottom: int) -> None:
    """Painel à esquerda, acima do painel de posse: métricas coletivas do quadro."""
    if not m:
        return
    s = img.shape[0] / 1080
    font = cv2.FONT_HERSHEY_SIMPLEX
    t1, t2 = max(1, int(2 * s)), max(1, int(1.5 * s))
    rows = [("Jogadores visiveis", "n", "{:.0f}"), ("Comprimento (m)", "comprimento", "{:.0f}"),
            ("Largura (m)", "largura", "{:.0f}"), ("Area ocupada (m2)", "area_hull", "{:.0f}"),
            ("Linha defensiva (m)", "altura_linha_def", "{:.0f}"), ("Linhas def-mei-ata", "formacao_janela", "{}"),
            ("Voronoi (%)", "voronoi_pct", "{:.0f}"), ("Pitch control (%)", "pitch_control_pct", "{:.0f}"),
            ("Progressao (m/s)", "vel_progressao", "{:+.1f}"), ("Ritmo (m/min/jog)", "dist_m_min", "{:.0f}"),
            ("Alta intens. 60s (%)", "pct_alta_int_60s", "{:.0f}"), ("Sprints", "sprints_acum", "{:.0f}"),
            ("Passes (certos %)", "passes_certos_pct", "{:.0f}")]
    rh = int(25 * s)
    pw, ph = int(430 * s), int(44 * s) + rh * (len(rows) + 1) + int(40 * s)
    x0, y0 = int(20 * s), bottom - ph
    if y0 < 0:
        return
    roi = img[y0:y0 + ph, x0:x0 + pw]
    roi[:] = cv2.addWeighted(roi, 0.35, np.full_like(roi, 20), 0.65, 0)
    cv2.putText(img, "METRICAS COLETIVAS", (x0 + int(14 * s), y0 + int(32 * s)), font, 0.75 * s,
                (255, 255, 255), t1, cv2.LINE_AA)
    cols = [x0 + int(285 * s), x0 + int(370 * s)]
    y = y0 + int(44 * s) + rh - int(6 * s)
    sw = int(16 * s)
    for i, cx in enumerate(cols):
        cv2.rectangle(img, (cx, y - sw), (cx + sw, y), colors[i], -1)
        cv2.rectangle(img, (cx, y - sw), (cx + sw, y), (255, 255, 255), 1)
        cv2.putText(img, TEAM_KEYS[i], (cx + sw + int(6 * s), y - int(1 * s)), font, 0.6 * s,
                    (255, 255, 255), t2, cv2.LINE_AA)
    for label, key, fmt_s in rows:
        y += rh
        cv2.putText(img, label, (x0 + int(14 * s), y), font, 0.55 * s, (230, 230, 230), t2, cv2.LINE_AA)
        for i, cx in enumerate(cols):
            v = m.get(f"{TEAM_KEYS[i]}_{key}", "")
            ok = v != "" and not (isinstance(v, float) and not np.isfinite(v))
            cv2.putText(img, fmt_s.format(v) if ok else "-", (cx, y), font, 0.55 * s,
                        (255, 255, 255), t2, cv2.LINE_AA)

    def num(k):
        v = m.get(k, "")
        return None if v == "" or (isinstance(v, float) and not np.isfinite(v)) else v

    parts = []
    if num("pressao_adv_5m") is not None:
        parts.append(f"{num('pressao_adv_5m')} adv a 5m")
    if num("linhas_passe") is not None:
        parts.append(f"{num('linhas_passe')} linhas de passe")
    if num("sup_local_bola") is not None:
        parts.append(f"sup. local {num('sup_local_bola'):+d}")
    txt = "Bola: " + (" | ".join(parts) if parts else "-")
    cv2.putText(img, txt, (x0 + int(14 * s), y0 + ph - int(16 * s)), font, 0.5 * s,
                (255, 255, 255), t2, cv2.LINE_AA)


# --------------------------------------------------------------------------- #
# Bola, equipes por track e leitura do vídeo
# --------------------------------------------------------------------------- #
class KalmanCV:
    """Kalman 2D de velocidade constante (estado x, y, vx, vy) com intervalos irregulares.

    `sigma_a` = desvio da aceleração aleatória (ruído de processo), `sigma_m` = desvio da medida,
    `v0_std` = incerteza da velocidade quando o filtro (re)começa.
    """

    def __init__(self, sigma_a: float, sigma_m: float, v0_std: float):
        self.sigma_a, self.sigma_m, self.v0_std = sigma_a, sigma_m, v0_std
        self.s: np.ndarray | None = None
        self.P = np.eye(4)
        self.t = 0.0
        self.n = 0

    @property
    def active(self) -> bool:
        return self.s is not None

    @property
    def pos(self) -> np.ndarray:
        return self.s[:2].copy()

    @property
    def vel(self) -> np.ndarray:
        return self.s[2:].copy()

    def reset(self, z: np.ndarray, ts: float) -> None:
        self.s = np.array([z[0], z[1], 0.0, 0.0], float)
        self.P = np.diag([self.sigma_m ** 2] * 2 + [self.v0_std ** 2] * 2)
        self.t, self.n = ts, 1

    def _predict(self, ts: float) -> tuple[np.ndarray, np.ndarray]:
        dt = max(0.0, ts - self.t)
        F = np.eye(4)
        F[0, 2] = F[1, 3] = dt
        a, b, c = dt ** 4 / 4, dt ** 3 / 2, dt ** 2
        Q = self.sigma_a ** 2 * np.array([[a, 0, b, 0], [0, a, 0, b], [b, 0, c, 0], [0, b, 0, c]])
        return F @ self.s, F @ self.P @ F.T + Q

    def predict(self, ts: float) -> tuple[np.ndarray, float]:
        """Posição prevista em `ts` e o desvio-padrão dela (média dos dois eixos)."""
        s, P = self._predict(ts)
        return s[:2], float(np.sqrt((P[0, 0] + P[1, 1]) / 2))

    def update(self, z: np.ndarray, ts: float, sigma_m: float | None = None) -> None:
        s, P = self._predict(ts)
        r = (sigma_m if sigma_m is not None else self.sigma_m) ** 2
        K = P[:, :2] @ np.linalg.inv(P[:2, :2] + r * np.eye(2))
        self.s = s + K @ (np.asarray(z, float) - s[:2])
        self.P = P - K @ P[:2, :]
        self.t = ts
        self.n += 1

    def coast(self, ts: float) -> None:
        """Avança o estado sem medida (a incerteza cresce)."""
        self.s, self.P = self._predict(ts)
        self.t = ts


BALL_DIAM_RATIO = 0.22 / 1.8   # diâmetro da bola / altura de um atleta (caixa)


class BallTracker:
    """Uma bola por quadro, seguida entre quadros por um Kalman de velocidade constante em px.

    * Associação: entre as candidatas, vence a que cai na janela da previsão (raio `min_gate` +
      3σ da previsão), ponderando confiança e distância; só a confiança decidia antes, e a bola
      pulava para cabeças, marcas do gramado ou a bola do banco.
    * Confiança por contexto: na janela da previsão basta `low_conf` (a bola costuma estar lá com
      confiança baixa); colada a um jogador (oclusão no pé), o meio-termo; isolada, `high_conf`.
      Mais de 1 m fora das linhas (bola reserva, fora de jogo): `high_conf` mesmo na janela e
      `high_conf` + 0,15 fora dela.
    * Tamanho: o diâmetro esperado sai da altura das caixas dos atletas na mesma faixa da imagem
      (bola ≈ 0,12 × atleta); candidatas 3× maiores ou menores são descartadas.
    * Sem detecção, a posição é prevista por até `max_pred` s (`state = "prevista"`, confiança 0).
    * Fora da janela, uma candidata só reinicia o track se for muito confiante ou se repetir no
      quadro seguinte (evita trocar de bola por um falso positivo isolado). Se o track está fraco
      (sem detecção forte há 0,5 s), uma bola forte que se repete fora da janela também o reinicia:
      sem isso ele fica preso numa bola reserva ou marca do gramado com confiança baixa.
    * Bola no alto (aproximado): longe dos atletas, com a altura na imagem descrevendo uma parábola
      com aceleração compatível com a gravidade; a projeção no gramado então não vale.
    `roi_center` diz onde rodar o detector num recorte em resolução maior quando a bola não foi
    achada com confiança perto da previsão.
    """

    def __init__(self, names: list[str], img_h: int, low_conf: float, high_conf: float,
                 max_pred: float = 0.5, roi: int = 640):
        s = img_h / 1080
        self.names = names
        self.ball_id = names.index("ball") if "ball" in names else 0
        self.low, self.high = min(low_conf, high_conf), high_conf
        self.mid = (self.low + self.high) / 2
        self.max_pred, self.roi = max_pred, roi
        self.img_h = img_h
        self.kf = KalmanCV(sigma_a=3000 * s, sigma_m=3 * s, v0_std=400 * s)
        self.min_gate = 30 * s
        self.last_seen = -np.inf
        self.size = np.array([10 * s, 10 * s])
        self.pending: tuple[float, np.ndarray] | None = None
        self.hist: deque = deque()   # (t, x, y) das detecções recentes, para a bola no alto
        self.state = ""
        self.aerial = False
        self.n_det = self.n_pred = self.n_roi = self.n_size = self.n_switch = 0
        self.last_strong = -np.inf   # última detecção escolhida com confiança ≥ high_conf
        self.weak_after = 0.5

    def active(self, ts: float) -> bool:
        return self.kf.active and ts - self.last_seen <= self.max_pred

    def _gate(self, ts: float) -> tuple[np.ndarray, float]:
        c, sd = self.kf.predict(ts)
        return c, self.min_gate + 3 * sd

    def _balls(self, det: Detections) -> np.ndarray:
        return np.array([class_name(self.names, int(c)) == "ball" for c in det.class_id], bool)

    def roi_center(self, ts: float, det: Detections, fallback: np.ndarray | None = None) -> np.ndarray | None:
        """Centro do recorte extra, ou None se a bola já foi achada com confiança (ou não há onde procurar)."""
        if self.roi <= 0:
            return None
        is_ball = self._balls(det)
        ctr = (det.xyxy[is_ball, :2] + det.xyxy[is_ball, 2:]) / 2
        conf = det.confidence[is_ball]
        if self.active(ts):
            c, gate = self._gate(ts)
            if ((np.linalg.norm(ctr - c, axis=1) <= gate) & (conf >= self.high)).any():
                return None
            return c
        if (conf >= self.high).any():
            return None
        return fallback

    @staticmethod
    def _people(det: Detections, names: list[str]) -> np.ndarray:
        keep = [class_name(names, int(c)) in PERSON_CLASSES for c in det.class_id]
        return det.xyxy[np.array(keep, bool)] if len(det) else np.zeros((0, 4), np.float32)

    @staticmethod
    def _near_player(c: np.ndarray, P: np.ndarray) -> bool:
        """Bola junto às pernas de alguém (provável oclusão parcial pelo pé)."""
        if not len(P):
            return False
        w, h = P[:, 2] - P[:, 0], P[:, 3] - P[:, 1]
        return bool(((P[:, 0] - 0.3 * w <= c[0]) & (c[0] <= P[:, 2] + 0.3 * w)
                     & (P[:, 1] + 0.4 * h <= c[1]) & (c[1] <= P[:, 3] + 0.25 * h)).any())

    @staticmethod
    def _player_h(y: float, P: np.ndarray) -> float | None:
        """Altura típica (px) de um atleta com os pés na altura `y` da imagem."""
        if not len(P):
            return None
        h = P[:, 3] - P[:, 1]
        band = np.abs(P[:, 3] - y) <= 1.5 * np.median(h)
        return float(np.median(h[band] if band.any() else h))

    def _size_ok(self, box: np.ndarray, P: np.ndarray) -> bool:
        ph = self._player_h(float(box[3]), P)
        if ph is None:
            return True
        exp = BALL_DIAM_RATIO * ph
        w, h = box[2] - box[0], box[3] - box[1]
        return max(w, h) >= exp / 3 and min(w, h) <= exp * 3

    def update(self, ts: float, det: Detections, outside: callable | None = None) -> Detections:
        """Escolhe (ou prevê) a bola do quadro; devolve as detecções com no máximo uma bola, no fim.

        `outside(c)` = True se o ponto c (px) cai fora do campo visível (usa a homografia).
        """
        is_ball = self._balls(det)
        others, balls = det.filter(~is_ball), det.filter(is_ball)
        P = self._people(others, self.names)
        active = self.active(ts)
        pred, gate = self._gate(ts) if active else (None, 0.0)
        cand_in, cand_out = [], []   # (score/confiança, índice, centro, confiança)
        for i in range(len(balls)):
            box, conf = balls.xyxy[i], float(balls.confidence[i])
            c = (box[:2] + box[2:]) / 2
            if not self._size_ok(box, P):
                self.n_size += 1
                continue
            d = float(np.linalg.norm(c - pred)) if active else np.inf
            in_gate = d <= gate
            out_lines = outside is not None and outside(c, 1.0)  # fora das linhas: reserva, fora de jogo
            if in_gate:
                req = self.high if out_lines else self.low
            elif self._near_player(c, P):
                req = self.mid
            else:
                req = self.high
            if not in_gate and out_lines:
                req = min(0.95, max(req, self.high + 0.15))
            if conf < req:
                continue
            if in_gate:
                cand_in.append((conf - 0.5 * d / gate, i, c, conf))
            else:
                cand_out.append((conf, i, c, conf))
        best_in = max(cand_in, key=lambda x: x[0]) if cand_in else None
        best_out = max(cand_out, key=lambda x: x[0]) if cand_out else None
        chosen, reset = None, False
        if not active:
            if best_out is not None:
                chosen, reset = best_out[1], True
        elif best_in is not None:
            chosen = best_in[1]
            # track fraco (sem detecção forte há `weak_after` s, ou só candidata fraca na janela), ou
            # bola bem mais confiante fora da janela, por 2 quadros seguidos: o track estava na bola errada
            weak = ts - self.last_strong > self.weak_after or best_in[3] < self.mid
            if (best_out is not None and best_out[3] >= self.high
                    and (weak or best_out[3] >= best_in[3] + 0.15) and self._confirm(ts, best_out[2])):
                chosen, reset = best_out[1], True
        elif best_out is not None:
            # sem nada na janela: só reinicia longe da previsão se for muito confiante ou se repetir
            if best_out[3] >= min(0.95, self.high + 0.2) or self._confirm(ts, best_out[2]):
                chosen, reset = best_out[1], True
        if chosen is not None:
            box = balls.xyxy[chosen]
            c = (box[:2] + box[2:]) / 2
            if reset:
                self.kf.reset(c, ts)
                self.hist.clear()
                self.n_switch += int(active)
                self.pending = None
            else:
                self.kf.update(c, ts)  # a candidata pendente (fora da janela) continua valendo
            if balls.confidence[chosen] >= self.high or reset:
                self.last_strong = ts
            self.last_seen, self.size = ts, box[2:] - box[:2]
            self.state = "detectada"
            self.n_det += 1
            self.hist.append((ts, float(c[0]), float(c[1])))
            while ts - self.hist[0][0] > 0.6:
                self.hist.popleft()
            self.aerial = self._aerial(c, P)
            ball = balls.filter(np.arange(len(balls)) == chosen)
        elif active:
            self.kf.coast(ts)
            c = self.kf.pos
            if not (0 <= c[0] and 0 <= c[1] <= self.img_h):  # saiu da imagem: para de prever
                self.state, self.aerial = "", False
                return others
            self.state = "prevista"
            self.n_pred += 1
            box = np.r_[c - self.size / 2, c + self.size / 2].astype(np.float32)
            ball = Detections(box[None], np.zeros(1, np.float32), np.array([self.ball_id]))
        else:
            self.state, self.aerial = "", False
            return others
        return Detections(np.concatenate([others.xyxy, ball.xyxy]),
                          np.concatenate([others.confidence, ball.confidence]),
                          np.concatenate([others.class_id, ball.class_id]))

    def _confirm(self, ts: float, c: np.ndarray) -> bool:
        """True se `c` repete (perto) a candidata pendente do quadro anterior; senão vira a pendente."""
        pend = self.pending
        if pend is not None and ts - pend[0] <= 0.3 and np.linalg.norm(c - pend[1]) <= 3 * self.min_gate:
            self.pending = None
            return True
        self.pending = (ts, c)
        return False

    def _aerial(self, c: np.ndarray, P: np.ndarray) -> bool:
        if len(self.hist) < 6 or self._near_player(c, P):
            return False
        ph = self._player_h(float(c[1]), P)
        if ph is None:
            return False
        a = np.asarray(self.hist)
        t = a[:, 0] - a[-1, 0]
        if t[-1] - t[0] < 0.25:
            return False
        coef = np.polyfit(t, a[:, 2], 2)
        res = float(np.sqrt(np.mean((np.polyval(coef, t) - a[:, 2]) ** 2)))
        px_m = ph / 1.8
        g = 9.81 * px_m            # gravidade em px/s² (y da imagem cresce para baixo)
        span = float(np.ptp(a[:, 2]))
        return 0.4 * g <= 2 * coef[0] <= 2.5 * g and span >= 0.5 * px_m and res <= max(2.0, 0.1 * span)


def detect_roi(detector, frame: np.ndarray, center: np.ndarray, size: int, threshold: float,
               names: list[str]) -> Detections:
    """Roda o detector num recorte `size` × `size` px em volta de `center`; devolve só as bolas."""
    H, W = frame.shape[:2]
    size = int(min(size, W, H))
    x0 = int(np.clip(center[0] - size / 2, 0, W - size))
    y0 = int(np.clip(center[1] - size / 2, 0, H - size))
    d = detector(frame[y0:y0 + size, x0:x0 + size], threshold)
    keep = np.array([class_name(names, int(c)) == "ball" for c in d.class_id], bool)
    d = d.filter(keep) if len(d) else d
    if len(d):
        d.xyxy = d.xyxy + np.array([x0, y0, x0, y0], np.float32)
    return d


def merge_detections(a: Detections, b: Detections) -> Detections:
    if not len(b):
        return a
    return Detections(np.concatenate([a.xyxy, b.xyxy]), np.concatenate([a.confidence, b.confidence]),
                      np.concatenate([a.class_id, b.class_id]))


class TeamVoter:
    """Equipe de cada track_id votada ao longo do tempo, não quadro a quadro.

    Jogadores: média exponencial (`alpha`) da margem de cor (`TeamClassifier.margins`); a equipe
    só troca quando a média cruza o lado oposto com folga (`hyst`). Goleiros: maioria dos votos
    do track; o voto de um quadro é o lado da imagem onde estão os jogadores de cada equipe, e,
    com o campo e o sentido de ataque conhecidos, o gol junto ao qual ele está (peso 3).
    """

    def __init__(self, names: list[str], alpha: float = 0.2, hyst: float = 0.06, max_age: float = 5.0):
        self.names, self.alpha, self.hyst, self.max_age = names, alpha, hyst, max_age
        self.score: dict[int, float] = {}
        self.team: dict[int, int] = {}
        self.gk_votes: dict[int, np.ndarray] = {}
        self.seen: dict[int, float] = {}
        self.n_flips = 0

    def update(self, ts: float, det: Detections, tids: np.ndarray, margins: np.ndarray,
               side_team=None) -> np.ndarray:
        """`side_team(i)` = equipe do goleiro i pelo gol mais próximo (ou None)."""
        teams = np.full(len(det), -1, int)
        cls = [class_name(self.names, int(c)) for c in det.class_id]
        for i, name in enumerate(cls):
            if name != "player":
                continue
            tid, m = int(tids[i]), margins[i]
            if tid < 0:
                teams[i] = (0 if m >= 0 else 1) if np.isfinite(m) else -1
                continue
            self.seen[tid] = ts
            if np.isfinite(m):
                sc = self.score.get(tid)
                sc = float(m) if sc is None else (1 - self.alpha) * sc + self.alpha * float(m)
                self.score[tid] = sc
                cur = self.team.get(tid)
                new = (0 if sc >= 0 else 1) if cur is None else \
                    (1 if cur == 0 and sc < -self.hyst else 0 if cur == 1 and sc > self.hyst else cur)
                self.n_flips += int(cur is not None and new != cur)
                self.team[tid] = new
            teams[i] = self.team.get(tid, -1)
        frame_gk = assign_goalkeepers(det, self.names, teams)
        for i, name in enumerate(cls):
            if name != "goalkeeper":
                continue
            vote, w = int(frame_gk[i]), 1.0
            st = side_team(i) if side_team else None
            if st is not None:
                vote, w = st, 3.0
            tid = int(tids[i])
            if tid < 0:
                teams[i] = vote
                continue
            self.seen[tid] = ts
            v = self.gk_votes.setdefault(tid, np.zeros(2))
            if vote >= 0:
                v[vote] += w
            teams[i] = int(np.argmax(v)) if v.sum() > 0 else -1
        for tid in [t for t, s in self.seen.items() if ts - s > self.max_age]:
            for d in (self.seen, self.score, self.team, self.gk_votes):
                d.pop(tid, None)
        return teams


class FrameReader:
    """Lê e decodifica o vídeo numa thread (em 4K custa ~10 ms por quadro), com fila limitada."""

    def __init__(self, cap, n: int, size: int = 8):
        self.q: queue.Queue = queue.Queue(maxsize=size)
        self.stop = False
        self.thread = threading.Thread(target=self._run, args=(cap, n), daemon=True)
        self.thread.start()

    def _run(self, cap, n: int) -> None:
        for _ in range(n):
            if self.stop:
                break
            ok, frame = cap.read()
            if not ok:
                break
            self.q.put(frame)
        self.q.put(None)

    def __iter__(self):
        while (frame := self.q.get()) is not None:
            yield frame

    def close(self) -> None:
        self.stop = True
        while self.thread.is_alive():
            try:
                self.q.get_nowait()
            except queue.Empty:
                self.thread.join(0.05)


# --------------------------------------------------------------------------- #
# Escrita do vídeo
# --------------------------------------------------------------------------- #
class VideoSink:
    """Grava H.264 via ffmpeg (toca em qualquer navegador); cai para OpenCV se não houver ffmpeg."""

    def __init__(self, path: Path, fps: float, size: tuple[int, int]):
        self.size = size
        w, h = size
        self.proc = None
        self.writer = None
        if shutil.which("ffmpeg"):
            cmd = ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
                   "-s", f"{w}x{h}", "-r", f"{fps}", "-i", "-", "-c:v", "libx264",
                   "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
                   "-movflags", "+faststart", str(path)]
            self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        else:
            self.writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)

    def fit(self, frame: np.ndarray) -> np.ndarray:
        """Redimensiona para o tamanho de saída (para guardar quadros pequenos no buffer)."""
        if frame.shape[1::-1] != self.size:
            frame = cv2.resize(frame, self.size, interpolation=cv2.INTER_AREA)
        return frame

    def write(self, frame: np.ndarray) -> None:
        frame = self.fit(frame)
        if self.proc:
            self.proc.stdin.write(frame.tobytes())
        else:
            self.writer.write(frame)

    def close(self) -> None:
        if self.proc:
            self.proc.stdin.close()
            self.proc.wait()
        elif self.writer:
            self.writer.release()


# --------------------------------------------------------------------------- #
# Pipeline
# --------------------------------------------------------------------------- #
CSV_FIELDS = ["frame", "timestamp", "class_id", "class_name", "confidence",
              "x1", "y1", "x2", "y2", "width", "height", "center_x", "center_y", "area", "team",
              "pitch_x", "pitch_y", "pitch_flag", "pitch_x_raw", "pitch_y_raw", "track_id",
              "ball_state", "ball_aerial"]
POSSESSION_FIELDS = ["frame", "timestamp", "ball_detected", "team_near_ball", "possession_team",
                     "seconds_A", "seconds_B", "pct_A", "pct_B"]
PITCH_FIELDS = ["frame", "timestamp", "keypoints", "homography", "fresh",
                "source", "inliers", "reproj_m", "jump_m", "rejected",
                *[f"h{r}{c}" for r in (1, 2, 3) for c in (1, 2, 3)]]


def parse_class_thresholds(items: list[str]) -> dict[str, float]:
    out = {}
    for item in items:
        name, _, val = item.partition("=")
        out[name.strip().lower()] = float(val)
    return out


def apply_class_thresholds(det: Detections, names: list[str], per_class: dict[str, float]) -> Detections:
    if not per_class or len(det) == 0:
        return det
    keep = np.array([det.confidence[i] >= per_class.get(class_name(names, int(c)), 0.0)
                     for i, c in enumerate(det.class_id)])
    return det.filter(keep)


def keep_best_ball(det: Detections, names: list[str]) -> Detections:
    """Só existe uma bola em campo: mantém apenas a de maior confiança."""
    is_ball = np.array([class_name(names, int(c)) == "ball" for c in det.class_id], bool)
    if is_ball.sum() <= 1:
        return det
    best = np.flatnonzero(is_ball)[np.argmax(det.confidence[is_ball])]
    keep = ~is_ball
    keep[best] = True
    return det.filter(keep)


def run(args: argparse.Namespace, detector=None) -> dict:
    src = Path(args.video)
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        sys.exit(f"Não consegui abrir o vídeo: {src}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    start = int(args.start * fps)
    end = total if args.end is None else min(total, int(args.end * fps))
    if args.max_frames:
        end = min(end, start + args.max_frames)
    if start:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    print(f"[video] {src.name}: {W}x{H} @ {fps:.2f} fps, {total} quadros — processando {start}..{end - 1}")

    if detector is None:
        names = [n.strip().lower() for n in args.class_names.split(",")] if args.class_names else None
        detector = SoccerDetector(args.weights, args.device, args.resolution, names, args.optimize, args.precision)
    names = detector.class_names
    per_class = parse_class_thresholds(args.class_threshold)
    thr_map = {n: per_class.get(n, args.threshold) for n in names}
    use_ball_tracker = not args.no_ball_tracker and "ball" in names
    ball_high = thr_map.get("ball", args.threshold)
    ball_low = min(args.ball_low_conf, ball_high) if use_ball_tracker else ball_high
    if "ball" in thr_map:
        thr_map["ball"] = ball_low  # candidatas fracas; o BallTracker decide pelo contexto
    base_thr = min(thr_map.values())

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = src.stem
    csv_path = out_dir / f"{stem}_detections.csv"
    video_path = out_dir / f"{stem}_annotated.mp4"

    def detect(frame: np.ndarray) -> Detections:
        det = (detect_tiled(detector, frame, base_thr, args.tiles, args.tile_overlap)
               if args.tiles > 1 else detector(frame, base_thr))
        return apply_class_thresholds(det, names, thr_map)

    teams_clf, tracker, poss_path = None, None, None
    if not args.no_possession:
        print(f"[posse] calibrando cores das equipes em {args.team_calib_frames} quadros...")
        teams_clf = calibrate_teams(cap, detect, start, end, args.team_calib_frames, names)
        if teams_clf.fitted:
            print(f"[posse] cores (BGR): A={teams_clf.colors[0]}  B={teams_clf.colors[1]}")
            tracker = PossessionTracker(args.possession_distance * H / 1080, args.possession_min_seconds,
                                        args.possession_distance_m)
            poss_path = out_dir / f"{stem}_possession.csv"
        else:
            print("[posse] jogadores insuficientes para separar as equipes; posse desativada")
            teams_clf = None

    img_tracker = ImageTracker(names, args.track_match_dist, args.max_gap)
    voter = TeamVoter(names) if teams_clf else None
    ball_tracker = None
    if use_ball_tracker:
        roi = args.ball_roi if 0 < args.ball_roi < min(W, H) else 0
        ball_tracker = BallTracker(names, H, ball_low, ball_high, args.ball_max_pred, roi)

    mapper, pitch_path, kp_model = None, None, None
    if args.pitch:
        kp_model = PitchKeypointModel(args.pitch_weights, args.device, args.pitch_imgsz)
        mapper = PitchMapper(kp_model, args.pitch_kp_conf, args.pitch_max_age,
                             ransac_thr=args.pitch_ransac_thr, max_reproj=args.pitch_max_reproj,
                             max_jump=args.pitch_max_jump, smooth=args.pitch_smooth,
                             flow=not args.no_pitch_flow, flow_max_age=args.pitch_flow_max_age)
        pitch_path = out_dir / f"{stem}_pitch.csv"
    metrics, metrics_path, events_path, summary_path = None, None, None, None
    if mapper and teams_clf and not args.no_team_metrics:
        cfg = MetricsConfig(attack_a=args.team_a_attacks, grid=args.metrics_grid,
                            pressure_radius=args.pressure_radius, local_radius=args.local_radius)
        metrics = TeamMetrics(cfg, names, (W, H))
        metrics_path = out_dir / f"{stem}_team_metrics.csv"
        events_path = out_dir / f"{stem}_team_events.csv"
        summary_path = out_dir / f"{stem}_team_summary.json"
    elif args.pitch and not args.no_team_metrics:
        print("[coletivo] indicadores coletivos precisam das equipes (posse ativa); desativados")
    speed_filter = None
<<<<<<< Updated upstream
    if mapper and args.max_speed > 0:
        speed_filter = PitchSpeedFilter(names, args.max_speed, args.max_gap)
    team_metrics, tm_path, tm_ev_path = None, None, None
    if mapper and teams_clf and not args.no_team_metrics:
        xt = np.loadtxt(args.xt_grid, delimiter=",", ndmin=2) if args.xt_grid else None
        team_metrics = TeamMetrics((W, H), args.defends_left, xt, window=args.team_window,
                                   pc_every=args.pc_every, pc_step=args.pc_step,
                                   kin_sigma_pos=args.kin_sigma_pos, kin_sigma_acc=args.kin_sigma_acc,
                                   persist=args.shape_persist, shape_min=args.shape_min_players,
                                   smooth=args.metric_smooth)
        tm_path = out_dir / f"{stem}_team_metrics.csv"
        tm_ev_path = out_dir / f"{stem}_team_events.csv"
    elif not args.no_team_metrics and not (mapper and teams_clf):
        print("[metricas] métricas coletivas precisam de --pitch e das equipes (posse ativa); desativadas")
=======
    if mapper and (args.max_speed > 0 or metrics):
        # os indicadores coletivos usam o track_id do filtro; com --max-speed 0 ele só associa
        speed_filter = PitchSpeedFilter(names, args.max_speed if args.max_speed > 0 else float("inf"),
                                        args.max_gap, args.track_match_dist)
>>>>>>> Stashed changes

    sink = None
    if not args.no_video:
        out_w = min(args.output_width or W, W)
        out_h = int(round(H * out_w / W / 2) * 2)
        sink = VideoSink(video_path, fps / (1 if args.reuse_detections else args.frame_skip),
                         (out_w, out_h))

    counts: Counter[str] = Counter()
    frames_done = 0
    infer_time = 0.0
    last = Detections.empty()
    last_teams = np.zeros(0, int)
    queue_: deque[FrameRecord] = deque()  # quadros à espera do filtro de velocidade
    last_rec: FrameRecord | None = None
    t0 = time.time()
    dt = args.frame_skip / fps  # segundos de vídeo representados por quadro analisado

    poss_fh = open(poss_path, "w", newline="") if poss_path else None
    poss_writer = csv.DictWriter(poss_fh, fieldnames=POSSESSION_FIELDS) if poss_fh else None
    if poss_writer:
        poss_writer.writeheader()
    pitch_fh = open(pitch_path, "w", newline="") if pitch_path else None
    pitch_writer = csv.DictWriter(pitch_fh, fieldnames=PITCH_FIELDS) if pitch_fh else None
    if pitch_writer:
        pitch_writer.writeheader()
    pitch_frames_ok = 0
    pitch_sources: Counter[str] = Counter()
<<<<<<< Updated upstream
    tm_fh = open(tm_path, "w", newline="") if tm_path else None
    tm_writer = csv.DictWriter(tm_fh, fieldnames=TEAM_METRIC_FIELDS) if tm_fh else None
    tm_raw_path = out_dir / f"{stem}_team_metrics_raw.csv" if tm_path else None
    tm_raw_fh = open(tm_raw_path, "w", newline="") if tm_raw_path else None
    tm_raw_writer = csv.DictWriter(tm_raw_fh, fieldnames=TEAM_METRIC_FIELDS) if tm_raw_fh else None
    tm_ev_fh = open(tm_ev_path, "w", newline="") if tm_ev_path else None
    tm_ev_writer = csv.DictWriter(tm_ev_fh, fieldnames=TEAM_EVENT_FIELDS) if tm_ev_fh else None
    pl_path = out_dir / f"{stem}_player_metrics.csv" if team_metrics else None
    pl_fh = open(pl_path, "w", newline="") if pl_path else None
    pl_writer = csv.DictWriter(pl_fh, fieldnames=PLAYER_METRIC_FIELDS) if pl_fh else None
    if tm_writer:
        tm_writer.writeheader()
        tm_raw_writer.writeheader()
        tm_ev_writer.writeheader()
        pl_writer.writeheader()
    n_events: Counter = Counter()

    def write_events() -> None:
        for e in team_metrics.pop_events():
            tm_ev_writer.writerow(e)
            n_events[(e["evento"], e["equipe"])] += 1

    def update_team_metrics(rec: FrameRecord) -> None:
        if not team_metrics:
            return
        tm_writer.writerow(team_metrics.update_record(rec, names))
        tm_raw_writer.writerow(team_metrics.raw_row)
        pl_writer.writerows(team_metrics.player_rows)
        rec.metrics, rec.shapes = team_metrics.last, team_metrics.shapes
        write_events()
=======
    met_fh = open(metrics_path, "w", newline="") if metrics else None
    met_writer = csv.DictWriter(met_fh, fieldnames=METRIC_FIELDS, extrasaction="ignore") if met_fh else None
    ev_fh = open(events_path, "w", newline="") if metrics else None
    ev_writer = csv.DictWriter(ev_fh, fieldnames=EVENT_FIELDS) if ev_fh else None
    if met_writer:
        met_writer.writeheader()
        ev_writer.writeheader()
    show_metrics_panel = bool(metrics) and not args.no_metrics_panel
>>>>>>> Stashed changes

    def fmt(v) -> float | str:
        return round(float(v), 2) if np.isfinite(v) else ""

    def write_rows(rec: FrameRecord) -> None:
        det = rec.det
        for k, ((x1, y1, x2, y2), conf, cid) in enumerate(zip(det.xyxy, det.confidence, det.class_id)):
            name = class_name(names, int(cid))
            counts[name] += 1
            w, h = x2 - x1, y2 - y1
            has = rec.pts is not None
            writer.writerow({
                "frame": rec.idx, "timestamp": round(rec.ts, 3), "class_id": int(cid),
                "class_name": name, "confidence": round(float(conf), 4),
                "x1": round(float(x1), 1), "y1": round(float(y1), 1),
                "x2": round(float(x2), 1), "y2": round(float(y2), 1),
                "width": round(float(w), 1), "height": round(float(h), 1),
                "center_x": round(float(x1 + w / 2), 1), "center_y": round(float(y1 + h / 2), 1),
                "area": round(float(w * h), 1),
                "team": TEAM_SHORT[rec.teams[k]] if rec.teams[k] >= 0 else "",
                "pitch_x": fmt(rec.pts[k, 0]) if has else "",
                "pitch_y": fmt(rec.pts[k, 1]) if has else "",
                "pitch_flag": POS_FLAG_LABELS[int(rec.flag[k])] if has else "",
                "pitch_x_raw": fmt(rec.raw[k, 0]) if has else "",
                "pitch_y_raw": fmt(rec.raw[k, 1]) if has else "",
                "track_id": int(rec.track[k]) if rec.track[k] >= 0 else "",
                "ball_state": rec.ball_state if name == "ball" else "",
                "ball_aerial": int(rec.ball_aerial) if name == "ball" else "",
            })

    def finish_img(rec: FrameRecord, img: np.ndarray) -> None:
        if mapper and not args.no_radar:
            draw_radar(img, rec.pts, rec.det, names, rec.teams,
<<<<<<< Updated upstream
                       teams_clf.colors if teams_clf else None, rec.holder, rec.shapes)
        if team_metrics and not args.no_team_panel:
            s = img.shape[0] / 1080
            # acima do painel de posse (165 px de altura + margens, em 1080p)
            draw_team_panel(img, rec.metrics, teams_clf.colors, img.shape[0] - int(205 * s))
=======
                       teams_clf.colors if teams_clf else None, rec.holder,
                       rec.flag if speed_filter and args.max_speed > 0 else None, rec.metrics)
        if show_metrics_panel:
            ih, iw = img.shape[:2]
            rx, ry, rw, _ = radar_box(ih, iw)
            ph = metrics_panel_height(ih)
            top = ry - int(12 * ih / 1080) - ph if not args.no_radar else ih - int(20 * ih / 1080) - ph
            draw_metrics_panel(img, rec.metrics, metrics, teams_clf.colors, (rx, top, rw, ph))
>>>>>>> Stashed changes
        sink.write(img)

    def release() -> None:
        """Grava, em ordem, os quadros cujas posições no campo já estão decididas."""
<<<<<<< Updated upstream
        while queue_ and queue_[0].pending == 0:
            rec = queue_.popleft()
            update_team_metrics(rec)
=======
        while queue and queue[0].pending == 0:
            rec = queue.popleft()
            if metrics:
                met_writer.writerow(metrics.update(rec, rec.poss_team))
                for ev in metrics.pop_events():
                    ev_writer.writerow(ev)
>>>>>>> Stashed changes
            write_rows(rec)
            for img in rec.imgs:
                finish_img(rec, img)
            rec.imgs = []
            rec.released = True

    pool = ThreadPoolExecutor(1) if kp_model and not args.no_parallel else None
    reader = FrameReader(cap, end - start)
    last_holder_px: np.ndarray | None = None

    def outside_pitch(c: np.ndarray, margin: float = 3.0) -> bool:
        """Ponto da imagem (px) fora do campo visível, pela homografia do quadro."""
        if not (mapper and mapper.valid):
            return False
        x, y = mapper.to_pitch(np.asarray(c, np.float32)[None])[0]
        return not (np.isfinite(x) and -margin <= x <= PITCH_LENGTH + margin
                    and -margin <= y <= PITCH_WIDTH + margin)

    def side_team(pitch_pts: np.ndarray | None):
        """Equipe de um goleiro pelo gol junto ao qual ele está (com o sentido de ataque confirmado)."""
        if not (team_metrics and team_metrics.side_ok and pitch_pts is not None):
            return None
        left = TEAM_SHORT.index(team_metrics.left)

        def f(i: int):
            x, y = pitch_pts[i]
            if np.isfinite(x) and (x <= 25 or x >= PITCH_LENGTH - 25) and abs(y - PITCH_WIDTH / 2) <= 25:
                return left if x < PITCH_LENGTH / 2 else 1 - left
            return None
        return f

    with open(csv_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for idx, frame in zip(range(start, end), reader):
            run_model = (idx - start) % args.frame_skip == 0
            if run_model:
                ts = idx / fps
                ti = time.time()
                use_kp = bool(mapper) and frames_done % max(1, args.pitch_kp_every) == 0
                # pontos-chave do campo em paralelo com o detector (GPU livre entre as chamadas)
                kp_fut = pool.submit(kp_model, frame) if pool and use_kp else None
                det = detect(frame)
                if mapper:
                    mapper.update(frame, dt, det.xyxy, kp=kp_fut.result() if kp_fut else None, skip_kp=not use_kp)
                if ball_tracker:
                    c = ball_tracker.roi_center(ts, det, last_holder_px)
                    if c is not None:  # recorte em resolução maior onde a bola deve estar
                        det = merge_detections(det, detect_roi(detector, frame, c, ball_tracker.roi, ball_low, names))
                        ball_tracker.n_roi += 1
                    det = ball_tracker.update(ts, det, outside_pitch)
                elif args.single_ball:
                    det = keep_best_ball(det, names)
                infer_time += time.time() - ti
                last = det
                tids = img_tracker.update(ts, det)
                frames_done += 1
                pitch_pts = None
                if mapper:
                    pitch_pts = mapper.to_pitch(anchor_points(det, names))
                    pitch_frames_ok += mapper.valid
                    pitch_sources[mapper.source] += 1
                    Hm = [float(v) for v in mapper.H.ravel()] if mapper.valid else [""] * 9
                    pitch_writer.writerow({
                        "frame": idx, "timestamp": round(ts, 3), "keypoints": mapper.n_points,
                        "homography": int(mapper.valid), "fresh": int(mapper.fresh),
                        "source": mapper.source, "inliers": mapper.n_inliers,
                        "reproj_m": fmt(mapper.reproj), "jump_m": fmt(mapper.jump),
                        "rejected": mapper.rejected,
                        **dict(zip(PITCH_FIELDS[10:], Hm)),
                    })
                if teams_clf:
                    last_teams = voter.update(ts, det, tids, teams_clf.margins(frame, det, names),
                                              side_team(pitch_pts))
                else:
                    last_teams = np.full(len(det), -1)
                is_ball = np.array([class_name(names, int(c)) == "ball" for c in det.class_id], bool)
                if tracker:
                    near = tracker.update(det, last_teams, names, dt, tids, pitch_pts)
                    hb = det.xyxy[tracker.holder] if tracker.holder is not None else None
                    last_holder_px = None if hb is None else np.array([(hb[0] + hb[2]) / 2, hb[3]])
                    pct = tracker.percentages()
                    poss_writer.writerow({
                        "frame": idx, "timestamp": round(ts, 3),
                        "ball_detected": int(ball_tracker.state == "detectada" if ball_tracker else is_ball.any()),
                        "team_near_ball": TEAM_SHORT[near] if near >= 0 else "",
                        "possession_team": TEAM_SHORT[tracker.team] if tracker.team >= 0 else "",
                        "seconds_A": round(tracker.seconds[0], 3), "seconds_B": round(tracker.seconds[1], 3),
                        "pct_A": round(pct[0], 2), "pct_B": round(pct[1], 2),
                    })
                last_rec = FrameRecord(idx, ts, det, last_teams, tracker.holder if tracker else None,
<<<<<<< Updated upstream
                                       pitch_pts,
                                       H=mapper.H.copy() if mapper and mapper.valid else None,
                                       poss=tracker.team if tracker else None,
                                       pitch_src=mapper.source if mapper else "")
                last_rec.track = tids
                if ball_tracker:
                    last_rec.ball_state, last_rec.ball_aerial = ball_tracker.state, ball_tracker.aerial
                elif is_ball.any():
                    last_rec.ball_state = "detectada"
                # bola no pé de quem está com ela: a posição no campo passa a ser a dos pés dele
                if last_rec.pts is not None and last_rec.holder is not None and is_ball.any():
                    b = int(np.flatnonzero(is_ball)[0])
                    hb = det.xyxy[last_rec.holder]
                    if (BallTracker._near_player((det.xyxy[b, :2] + det.xyxy[b, 2:]) / 2, hb[None])
                            and np.isfinite(last_rec.raw[last_rec.holder]).all()):
                        last_rec.pts[b] = last_rec.raw[last_rec.holder]
=======
                                       pitch_pts)
                last_rec.poss_team = tracker.team if tracker else -1
                if mapper and mapper.valid:
                    last_rec.H = mapper.H.copy()
>>>>>>> Stashed changes
                if speed_filter:
                    speed_filter.update(last_rec)
                queue_.append(last_rec)
            if sink and (run_model or args.reuse_detections):
                if tracker:
                    img = annotate(frame, last, names, not args.hide_conf, last_teams,
                                   teams_clf.colors, last_rec.holder)
                    draw_possession_panel(img, tracker, teams_clf.colors)
                else:
                    img = annotate(frame, last, names, not args.hide_conf)
                if mapper and args.pitch_show_keypoints:
                    draw_pitch_keypoints(img, mapper)
                img = sink.fit(img)  # o minimapa é desenhado quando as posições ficam definitivas
                if last_rec.released:
                    finish_img(last_rec, img)
                else:
                    last_rec.imgs.append(img)
            release()
            if run_model and frames_done % 10 == 0:
                el = time.time() - t0
                n_left = (end - idx - 1) / args.frame_skip
                print(f"  quadro {idx}/{end - 1} | {frames_done / el:.2f} q/s | "
                      f"restam ~{n_left * el / frames_done:.0f}s", flush=True)
        if speed_filter:
            speed_filter.flush()
        release()
        if team_metrics:
            team_metrics.flush()
            write_events()

    reader.close()
    if pool:
        pool.shutdown()
    cap.release()
    if sink:
        sink.close()
<<<<<<< Updated upstream
    for f in (poss_fh, pitch_fh, tm_fh, tm_raw_fh, tm_ev_fh, pl_fh):
        if f:
            f.close()
    pl_sum_path = tm_sum_path = None
    if team_metrics:
        pl_sum_path = out_dir / f"{stem}_player_summary.csv"
        with open(pl_sum_path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=PLAYER_SUMMARY_FIELDS)
            w.writeheader()
            w.writerows(team_metrics.player_summary())
        tm_sum_path = out_dir / f"{stem}_team_summary.csv"
        with open(tm_sum_path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["metrica", *TEAM_KEYS])
            w.writeheader()
            w.writerows(team_metrics.team_summary())
=======
    if poss_fh:
        poss_fh.close()
    if pitch_fh:
        pitch_fh.close()
    team_summary = None
    if metrics:
        if last_rec is not None:
            metrics.finish(last_rec.idx, last_rec.ts)
            for ev in metrics.pop_events():
                ev_writer.writerow(ev)
        met_fh.close()
        ev_fh.close()
        team_summary = metrics.summary()
        with open(summary_path, "w", encoding="utf-8") as fh:
            json.dump(team_summary, fh, ensure_ascii=False, indent=2,
                      default=lambda o: o.item() if hasattr(o, "item") else str(o))
>>>>>>> Stashed changes

    elapsed = time.time() - t0
    print(f"\n[ok] {frames_done} quadros analisados em {elapsed:.1f}s "
          f"(modelos: média {1000 * infer_time / max(frames_done, 1):.0f} ms/quadro)")
    print(f"[ok] CSV:   {csv_path}")
    if sink:
        print(f"[ok] vídeo: {video_path}")
    print("\nDetecções por classe (média por quadro analisado):")
    for name in names:
        if counts[name] or name in DEFAULT_CLASS_NAMES:
            print(f"  {LABELS_PT.get(name, name):10s} {counts[name]:6d}  ({counts[name] / max(frames_done, 1):.1f}/quadro)")
    if ball_tracker:
        bt = ball_tracker
        print(f"\nBola: detectada em {bt.n_det}/{frames_done} quadros, prevista em {bt.n_pred}; "
              f"recorte extra em {bt.n_roi}; {bt.n_size} candidatas descartadas pelo tamanho; "
              f"{bt.n_switch} trocas de bola")
    if voter:
        print(f"Equipes por track: {voter.n_flips} trocas de equipe confirmadas")
    possession = None
    if tracker:
        pct = tracker.percentages()
        print(f"\nPosse de bola (CSV: {poss_path}):")
        for t in (0, 1):
            print(f"  {TEAM_NAMES[t]}  {fmt_time(tracker.seconds[t])}  {pct[t]:5.1f}%")
        possession = {"seconds": list(tracker.seconds), "pct": pct, "csv": str(poss_path)}
    pitch = None
    if mapper:
        ratio = pitch_frames_ok / max(frames_done, 1)
        print(f"\nHomografia do campo (CSV: {pitch_path}): {pitch_frames_ok}/{frames_done} "
              f"quadros ({100 * ratio:.0f}%)")
        src_counts = dict(sorted(pitch_sources.items()))
        print("  origem: " + ", ".join(f"{k}={v}" for k, v in src_counts.items()))
        pitch = {"frames_ok": pitch_frames_ok, "ratio": ratio, "csv": str(pitch_path), "sources": src_counts}
        if speed_filter:
            sf = speed_filter
            print(f"Filtro de velocidade (> {args.max_speed:g} m/s): {sf.n_checked} posições de atletas, "
                  f"{sf.n_interp} interpoladas, {sf.n_removed} removidas")
            pitch.update(speed_checked=sf.n_checked, speed_interpolated=sf.n_interp,
                         speed_removed=sf.n_removed)
<<<<<<< Updated upstream
    team = None
    if team_metrics:
        team = {"means": team_metrics.means(), "events": {f"{e}_{t}": n for (e, t), n in n_events.items()},
                "csv": str(tm_path), "events_csv": str(tm_ev_path), "summary_csv": str(tm_sum_path),
                "player_csv": str(pl_path), "player_summary_csv": str(pl_sum_path)}
        print_team_summary(team_metrics, n_events, tm_path, tm_ev_path)
        print(f"  métricas sem suavização (CSV): {tm_raw_path}")
        print(f"  resumo da equipe (CSV): {tm_sum_path}")
        print(f"  jogadores por quadro (CSV): {pl_path}")
        print(f"  resumo por jogador/track (CSV): {pl_sum_path}")
    return {"frames": frames_done, "counts": dict(counts), "csv": str(csv_path),
            "video": str(video_path) if sink else None, "possession": possession, "pitch": pitch,
            "team_metrics": team}


TEAM_SUMMARY = [
    ("n", "jogadores visíveis"), ("comprimento", "comprimento (m)"), ("largura", "largura (m)"),
    ("area_hull", "área ocupada - hull (m²)"), ("stretch_index", "stretch index (m)"),
    ("altura_linha_def", "altura linha def. (m)"), ("dist_def_meio", "dist. defesa-meio (m)"),
    ("dist_meio_ata", "dist. meio-ataque (m)"), ("vel_progressao", "vel. progressão (m/s)"),
    ("polarizacao", "polarização (0-1)"), ("voronoi_pct", "Voronoi (% visível)"),
    ("pitch_control_pct", "pitch control (% visível)"), ("controle_ponderado_ameaca", "controle pond. ameaça (%)"),
    ("dist_adv_mais_prox", "dist. ao adv. mais próx. (m)"), ("pressing_pos_perda", "pressing pós-perda (jog.)"),
    ("dist_m_min", "ritmo (m/min por jogador)"), ("potencia_met_media", "potência metab. (W/kg)"),
    ("pct_alta_int_60s", "alta intensidade 60 s (%)"), ("sinc_jogadores", "sincronia jogador-equipe"),
    ("jog_rumo_bola", "jogadores rumo à bola"), ("desalinhamento_def", "desalinhamento defesa (m)"),
]


def print_team_summary(tm: TeamMetrics, n_events: Counter, path: Path, ev_path: Path) -> None:
    mean = tm.means()
    lado = tm.left + ("" if tm.side_ok else " (não confirmado; use --defends-left)")
    print(f"\nMétricas coletivas (média no trecho; CSV: {path})")
    print(f"  equipe que defende o gol da esquerda (x = 0): {lado}")
    print(f"  {'':32s}{'A':>9s}{'B':>9s}")
    for key, label in TEAM_SUMMARY:
        vals = [mean.get(f"{t}_{key}") for t in TEAM_KEYS]
        print(f"  {label:32s}" + "".join(f"{v:9.2f}" if v is not None else f"{'-':>9s}" for v in vals))
    for key, label in [("dist_centroides", "distância entre centroides (m)"), ("sinc_vx_A_B", "sincronia vx A x B"),
                       ("pressao_adv_5m", "adversários a 5 m da bola"), ("linhas_passe", "linhas de passe livres"),
                       ("sup_local_bola", "superioridade local (10 m)"),
                       ("pitch_control_bola_posse", "pitch control na bola (%)")]:
        v = mean.get(key)
        print(f"  {label:32s}" + (f"{v:9.2f}" if v is not None else f"{'-':>9s}"))
    print("  totais no trecho:")
    for r in tm.team_summary():
        if r["metrica"].startswith("posse_pct_zona"):
            continue
        vals = [r[t] for t in TEAM_KEYS]
        print(f"  {r['metrica']:32s}" + "".join(f"{v:9.2f}" if v != "" else f"{'-':>9s}" for v in vals))
    if n_events:
        print("  eventos: " + ", ".join(f"{e} {t}={n}" for (e, t), n in sorted(n_events.items())))
    print(f"  eventos (CSV): {ev_path}")
=======
    if team_summary:
        print(f"\nIndicadores coletivos (CSV: {metrics_path}, eventos: {events_path}, "
              f"resumo: {summary_path}):")

        def show(v, unit=""):
            return "--" if v is None else f"{v}{unit}"
        for t in (0, 1):
            ts_ = team_summary["teams"][TEAM_SHORT[t]]
            mn = ts_["means"]
            print(f"  {TEAM_NAMES[t]}: compr. {show(mn['length'], ' m')}, larg. {show(mn['width'], ' m')}, "
                  f"area {show(mn['hull_area'], ' m2')}, linha def. {show(mn['def_line'], ' m')}, "
                  f"controle {show(mn['pitch_control_pct'], '%')}, formacao {show(ts_['formation_mode'])}")
            print(f"    passes {ts_['passes_completed']} ({show(ts_['pass_accuracy_pct'], '%')} certos, "
                  f"{ts_['progressive_passes']} progressivos), perdas {ts_['losses']}, "
                  f"recuperacoes {ts_['recoveries']}, PPDA {show(ts_['ppda'])}, "
                  f"contra-ataques {ts_['counter_attacks']}")
    return {"frames": frames_done, "counts": dict(counts), "csv": str(csv_path),
            "video": str(video_path) if sink else None, "possession": possession, "pitch": pitch,
            "team_metrics": team_summary}
>>>>>>> Stashed changes


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Detecta bola, jogadores, árbitros e goleiros em vídeo de futebol (RF-DETR SoccerNet).")
    p.add_argument("video", help="arquivo de vídeo de entrada")
    p.add_argument("-o", "--output-dir", default="saida", help="pasta de saída (padrão: ./saida)")
    p.add_argument("--weights", help="checkpoint .pth local (padrão: baixa do Hugging Face)")
    p.add_argument("--device", help="cpu, cuda, cuda:0 ou mps (padrão: automático)")
    p.add_argument("--resolution", type=int, default=None,
                   help="resolução de entrada do modelo (padrão: a do checkpoint; o Large legado exige múltiplo de 56, ex.: 1288)")
    p.add_argument("--threshold", type=float, default=0.5, help="confiança mínima (padrão 0.5)")
    p.add_argument("--class-threshold", action="append", default=[], metavar="CLASSE=VALOR",
                   help="limiar por classe, ex.: --class-threshold player=0.7 --class-threshold ball=0.4")
    p.add_argument("--class-names", help="nomes das classes na ordem dos IDs, separados por vírgula "
                                         f"(padrão: do checkpoint, ou {','.join(DEFAULT_CLASS_NAMES)})")
    p.add_argument("--frame-skip", type=int, default=1, help="analisa 1 a cada N quadros (padrão 1)")
    p.add_argument("--reuse-detections", action="store_true",
                   help="com --frame-skip, grava todos os quadros no vídeo repetindo a última detecção")
    p.add_argument("--start", type=float, default=0.0, help="início em segundos")
    p.add_argument("--end", type=float, default=None, help="fim em segundos")
    p.add_argument("--max-frames", type=int, default=None, help="limite de quadros a ler")
    p.add_argument("--tiles", type=int, default=1,
                   help="divide o quadro em N x N blocos sobrepostos (ex.: 2 para 4K); melhora bola/jogadores pequenos, custa N²+1 inferências")
    p.add_argument("--tile-overlap", type=float, default=0.2, help="sobreposição entre blocos (padrão 0.2)")
    p.add_argument("--single-ball", action="store_true",
                   help="com --no-ball-tracker: mantém só a bola de maior confiança por quadro "
                        "(o rastreador de bola já escolhe uma só)")
    p.add_argument("--no-ball-tracker", action="store_true",
                   help="desliga o rastreamento da bola (associação, previsão, recorte extra)")
    p.add_argument("--ball-low-conf", type=float, default=0.1,
                   help="confiança mínima de uma bola perto da posição prevista (padrão 0.1); "
                        "longe dela vale o limiar da classe ball")
    p.add_argument("--ball-max-pred", type=float, default=0.5,
                   help="segundos que a bola é prevista sem detecção (padrão 0.5)")
    p.add_argument("--ball-roi", type=int, default=640,
                   help="lado (px do quadro original) do recorte extra em volta da bola prevista, "
                        "quando ela não é achada com confiança no quadro inteiro (0 desliga; padrão 640)")
    p.add_argument("--output-width", type=int, default=1920, help="largura do vídeo anotado (padrão 1920; 0 = original)")
    p.add_argument("--no-video", action="store_true", help="não gera o vídeo anotado, só o CSV")
    p.add_argument("--hide-conf", action="store_true", help="não mostra a confiança nos rótulos")
    p.add_argument("--optimize", action="store_true",
                   help="compila o modelo (torchscript): um pouco mais rápido, demora para iniciar")
    p.add_argument("--precision", choices=["auto", "fp16", "fp32"], default="auto",
                   help="precisão do detector (auto = fp16 em GPU, fp32 em CPU)")
    p.add_argument("--no-parallel", action="store_true",
                   help="não roda o modelo do campo em paralelo com o detector")
    p.add_argument("--no-possession", action="store_true", help="desativa equipes e posse de bola")
    p.add_argument("--possession-distance", type=float, default=100,
                   help="distância máx. bola-jogador para posse, em px de um quadro 1080p (escala com a resolução; padrão 100)")
    p.add_argument("--possession-distance-m", type=float, default=2.0,
                   help="com --pitch: distância máx. (m) bola–pés do jogador para ele ter a bola; "
                        "quem já está com ela só a perde a 1,5× isso (padrão 2)")
    p.add_argument("--possession-min-seconds", type=float, default=3.0,
                   help="segundos seguidos com a outra equipe para a posse trocar (padrão 3)")
    p.add_argument("--team-calib-frames", type=int, default=10,
                   help="quadros amostrados para aprender as cores das equipes (padrão 10)")
    p.add_argument("--pitch", action="store_true",
                   help="detecta os pontos do campo (modelo Soccana) e calcula a homografia para metros")
    p.add_argument("--pitch-weights",
                   help=f"pesos .pt locais do modelo de campo (padrão: baixa {PITCH_HF_FILE} de {PITCH_HF_REPO})")
    p.add_argument("--pitch-imgsz", type=int, default=640,
                   help="resolução de entrada do modelo de campo (padrão 640, a do treino)")
    p.add_argument("--pitch-kp-conf", type=float, default=0.5,
                   help="confiança mínima de cada ponto do campo (padrão 0.5)")
    p.add_argument("--pitch-max-age", type=float, default=0.5,
                   help="segundos que a última homografia vale quando faltam pontos e o fluxo óptico falha (padrão 0.5)")
    p.add_argument("--pitch-ransac-thr", type=float, default=2.0,
                   help="tolerância do RANSAC dos pontos do campo, em metros (padrão 2.0)")
    p.add_argument("--pitch-max-reproj", type=float, default=2.0,
                   help="erro médio de reprojeção máx. dos pontos usados, em metros (padrão 2.0)")
    p.add_argument("--pitch-max-jump", type=float, default=3.0,
                   help="diferença máx. (m) entre a homografia observada e a prevista pelo movimento "
                        "da câmera; acima disso a observação é descartada (padrão 3)")
    p.add_argument("--pitch-smooth", type=float, default=0.5,
                   help="peso da previsão pelo fluxo óptico na fusão com a observação "
                        "(0 = só observação, padrão 0.5)")
    p.add_argument("--pitch-flow-max-age", type=float, default=10.0,
                   help="segundos que a homografia segue só pelo fluxo óptico sem observação válida (padrão 10)")
    p.add_argument("--pitch-kp-every", type=int, default=1,
                   help="roda o modelo de pontos do campo 1 a cada N quadros analisados; nos demais a "
                        "homografia segue pelo fluxo óptico (padrão 1)")
    p.add_argument("--no-pitch-flow", action="store_true",
                   help="não estima o movimento da câmera por fluxo óptico")
    p.add_argument("--pitch-show-keypoints", action="store_true",
                   help="desenha no vídeo os pontos do campo detectados")
    p.add_argument("--no-radar", action="store_true", help="não desenha o minimapa do campo")
    p.add_argument("--max-speed", type=float, default=11.0,
                   help="velocidade máx. de um atleta no campo, em m/s; posições acima disso são "
                        "removidas e interpoladas até a próxima válida (padrão 11; 0 desativa)")
    p.add_argument("--max-gap", type=float, default=1.0,
                   help="segundos máx. esperando a próxima posição válida para interpolar; "
                        "depois disso as posições são removidas (padrão 1)")
    p.add_argument("--track-match-dist", type=float, default=1.0,
                   help="distância máx. entre os pés de um atleta em quadros analisados seguidos, "
                        "em alturas de caixa, para considerá-lo o mesmo (padrão 1)")
<<<<<<< Updated upstream
    g = p.add_argument_group("métricas coletivas (com --pitch e posse ativa)")
    g.add_argument("--no-team-metrics", action="store_true", help="não calcula as métricas coletivas")
    g.add_argument("--no-team-panel", action="store_true", help="calcula, mas não desenha o painel no vídeo")
    g.add_argument("--defends-left", choices=["A", "B"],
                   help="equipe que defende o gol de x = 0 (padrão: inferida pela posição dos goleiros)")
    g.add_argument("--xt-grid", help="CSV com grade xT (linhas = faixas de y, colunas = faixas de x rumo ao "
                   "gol adversário); sem ela a ameaça usa o ângulo de visão do gol como proxy")
    g.add_argument("--team-window", type=float, default=10.0,
                   help="janela (s) da sincronia e da formação (padrão 10)")
    g.add_argument("--pc-every", type=float, default=0.2,
                   help="intervalo (s) entre cálculos do pitch control (padrão 0.2)")
    g.add_argument("--pc-step", type=float, default=2.0, help="célula (m) do pitch control (padrão 2)")
    g.add_argument("--kin-sigma-pos", type=float, default=0.5,
                   help="ruído (m) da posição no filtro de Kalman dos jogadores (padrão 0.5); maior = mais suave")
    g.add_argument("--metric-smooth", type=float, default=1.0,
                   help="escala das constantes de tempo da suavização das métricas do painel e do CSV "
                        "principal (0 = sem suavização; o *_team_metrics_raw.csv é sempre bruto)")
    g.add_argument("--shape-persist", type=float, default=1.0,
                   help="segundos que um jogador que saiu do quadro continua (posição prevista) nas "
                        "métricas de forma e espaço (padrão 1; 0 desliga)")
    g.add_argument("--shape-min-players", type=int, default=4,
                   help="mínimo de jogadores de linha para comprimento, largura, hull e stretch (padrão 4)")
    g.add_argument("--kin-sigma-acc", type=float, default=3.0,
                   help="aceleração aleatória (m/s²) do modelo do Kalman (padrão 3); maior = reage mais rápido")
=======
    p.add_argument("--no-team-metrics", action="store_true",
                   help="não calcula os indicadores coletivos (com --pitch eles são calculados por padrão)")
    p.add_argument("--no-metrics-panel", action="store_true",
                   help="não desenha o painel de indicadores coletivos no vídeo")
    p.add_argument("--team-a-attacks", choices=("auto", "right", "left"), default="auto",
                   help="sentido de ataque da equipe A no campo de referência (padrão: auto)")
    p.add_argument("--metrics-grid", type=float, default=1.0,
                   help="lado da célula (m) da grade de Voronoi e pitch control (padrão 1)")
    p.add_argument("--pressure-radius", type=float, default=5.0,
                   help="raio (m) em volta do portador da bola para contar marcadores (padrão 5)")
    p.add_argument("--local-radius", type=float, default=15.0,
                   help="raio (m) em volta da bola para a superioridade numérica (padrão 15)")
>>>>>>> Stashed changes
    return p


if __name__ == "__main__":
    a = build_parser().parse_args()
    if a.frame_skip < 1:
        sys.exit("--frame-skip deve ser >= 1")
    run(a)
