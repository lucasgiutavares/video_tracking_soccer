#!/usr/bin/env python3
"""
Filtro 1 (normalmente rodado pelo pipeline.py). Filtro de candidatos a falta em video de transmissao continuo (sem cortes,
replays ou closes). Prioriza RECALL: gera muitos candidatos de proposito.

Etapas (a primeira e a unica que precisa de GPU; o resultado fica em cache):
  detectar    video -> deteccoes.npz   (YOLO + movimento de camera + apitos)
  candidatos  deteccoes.npz -> candidatos.csv   (regras; segundos para recalibrar). Ultima
              etapa: junta em um lance os candidatos com score >= --juntar-score-min que estao a
              ate --juntar s um do outro, ate nenhum lance ficar a essa distancia de outro
  exportar    candidatos.csv -> clipes .mp4     (recorte e quadro inteiro)
  avaliar     candidatos.csv x faltas.csv -> recall por limiar de score
  tudo        detectar + candidatos + exportar

Exemplo:
  python filtros/f1_detector_contatos.py tudo jogo.mp4 --saida saida_jogo
  python filtros/f1_detector_contatos.py avaliar saida_jogo --faltas faltas.csv
"""
import argparse
import csv
import json
import math
import shutil
import subprocess
import sys
from bisect import bisect_left, bisect_right
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import linear_sum_assignment

JOGADOR, ARBITRO, BOLA = 0, 1, 2
ALTURA_M = 1.80  # altura media usada para converter pixels em metros

# Peso de cada sinal no score (0 a 1). Combinados por: 1 - produto(1 - peso*forca)
PESOS = {
    "proximidade": 0.25,
    "aproximacao": 0.30,
    "fusao": 0.25,
    "desaceleracao": 0.30,
    "queda": 0.55,
    "apito": 0.40,
    "bola": 0.15,
}


# ------------------------------------------------------------------ video/ffmpeg
def ffmpeg_exe():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        sys.exit("ffmpeg nao encontrado. Instale o ffmpeg ou: pip install imageio-ffmpeg")


def info_video(caminho):
    cap = cv2.VideoCapture(str(caminho))
    if not cap.isOpened():
        sys.exit(f"Nao consegui abrir o video: {caminho}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    n = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    ok, quadro = cap.read()  # o quadro lido ja vem com a rotacao aplicada
    cap.release()
    if not ok:
        sys.exit(f"Nao consegui ler quadros de: {caminho}")
    alt, larg = quadro.shape[:2]
    return {"fps": float(fps), "largura": larg, "altura": alt,
            "duracao": float(n / fps) if n > 0 else 0.0}


def ler_quadros(video, larg, alt, fps, inicio=0.0, duracao=None):
    """Gera quadros BGR a uma taxa constante (funciona tambem com fps variavel)."""
    cmd = [ffmpeg_exe(), "-v", "error", "-ss", f"{inicio:.3f}", "-i", str(video)]
    if duracao is not None:
        cmd += ["-t", f"{duracao:.3f}"]
    cmd += ["-an", "-vf", f"fps={fps},scale={larg}:{alt}",
            "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=10 ** 8)
    tam = larg * alt * 3
    try:
        while True:
            buf = p.stdout.read(tam)
            if len(buf) < tam:
                break
            yield np.frombuffer(buf, np.uint8).reshape(alt, larg, 3)
    finally:
        p.stdout.close()
        p.terminate()
        p.wait()


class Gravador:
    """Grava quadros BGR em H.264, com o audio do trecho original se existir."""

    def __init__(self, destino, larg, alt, fps, video, inicio, duracao):
        cmd = [ffmpeg_exe(), "-v", "error", "-y",
               "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{larg}x{alt}",
               "-r", f"{fps}", "-i", "-",
               "-ss", f"{inicio:.3f}", "-t", f"{duracao:.3f}", "-i", str(video),
               "-map", "0:v:0", "-map", "1:a:0?",
               "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
               "-pix_fmt", "yuv420p", "-c:a", "aac", "-movflags", "+faststart",
               str(destino)]
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        self.destino = destino

    def escrever(self, quadro):
        self.p.stdin.write(np.ascontiguousarray(quadro).tobytes())

    def fechar(self):
        self.p.stdin.close()
        if self.p.wait() != 0:
            raise RuntimeError(f"ffmpeg falhou ao gravar {self.destino}")


# ------------------------------------------------------------------ etapa 1
class DetectorYOLO:
    def __init__(self, pesos, imgsz, conf, device):
        import torch
        from ultralytics import YOLO
        self.modelo = YOLO(pesos)
        if device is None:
            device = "0" if torch.cuda.is_available() else "cpu"
        if device == "cpu":
            print("AVISO: rodando em CPU; um jogo inteiro vai demorar muito.")
        self.args = dict(imgsz=imgsz, conf=conf, iou=0.7, device=device,
                         max_det=100, verbose=False)
        if device not in ("cpu", "mps"):
            self.args["half"] = True
        self.mapa = {}
        for i, nome in self.modelo.names.items():
            n = str(nome).lower()
            if n in ("person", "player", "goalkeeper", "jogador", "goleiro"):
                self.mapa[int(i)] = JOGADOR
            elif n in ("referee", "arbitro", "árbitro"):
                self.mapa[int(i)] = ARBITRO
            elif n in ("sports ball", "ball", "bola"):
                self.mapa[int(i)] = BOLA
        if JOGADOR not in self.mapa.values():
            sys.exit(f"O modelo nao tem classe de jogador/pessoa: {self.modelo.names}")
        self.args["classes"] = list(self.mapa)

    def __call__(self, quadros):
        saida = []
        for r in self.modelo.predict(quadros, **self.args):
            b = r.boxes
            cls = np.array([self.mapa[int(c)] for c in b.cls.cpu().numpy()], np.float32)
            saida.append(np.column_stack([b.xyxy.cpu().numpy(), b.conf.cpu().numpy(), cls])
                         .astype(np.float32).reshape(-1, 6))
        return saida


def poligono_campo(quadro):
    """Contorno aproximado do gramado, ou None se nao for confiavel."""
    esc = 320.0 / quadro.shape[1]
    peq = cv2.resize(quadro, None, fx=esc, fy=esc, interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(peq, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, (28, 35, 25), (95, 255, 255))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((13, 13), np.uint8))
    cont, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cont:
        return None
    c = max(cont, key=cv2.contourArea)
    if cv2.contourArea(c) < 0.20 * m.size:
        return None
    return (cv2.convexHull(c).astype(np.float32) / esc).astype(np.float32)


def filtrar_campo(dets, quadro):
    """Remove pessoas claramente fora do gramado (torcida, banco). Tolerante."""
    pol = poligono_campo(quadro)
    if pol is None or len(dets) == 0:
        return dets
    manter = []
    for d in dets:
        pe = (float((d[0] + d[2]) / 2), float(d[3]))
        folga = 0.5 * float(d[3] - d[1])
        manter.append(d[5] == BOLA or cv2.pointPolygonTest(pol, pe, True) > -folga)
    return dets[np.array(manter, bool)]


class MovimentoCamera:
    """Transformacao (2x3) que leva pontos do quadro anterior ao atual."""

    def __init__(self, larg, alt, ignorar):
        self.esc = min(1.0, 640.0 / larg)
        self.ignorar = ignorar
        self.ant = None
        self.dets_ant = np.zeros((0, 6), np.float32)

    def __call__(self, quadro, dets):
        cinza = cv2.cvtColor(cv2.resize(quadro, None, fx=self.esc, fy=self.esc,
                                        interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        M = np.array([[1, 0, 0], [0, 1, 0]], np.float64)
        if self.ant is not None:
            masc = np.full(cinza.shape, 255, np.uint8)
            h, w = cinza.shape
            for d in self.dets_ant:
                x1, y1, x2, y2 = (d[:4] * self.esc).astype(int)
                masc[max(0, y1 - 3):y2 + 3, max(0, x1 - 3):x2 + 3] = 0
            for x1, y1, x2, y2 in self.ignorar:
                masc[int(y1 * h):int(y2 * h), int(x1 * w):int(x2 * w)] = 0
            p0 = cv2.goodFeaturesToTrack(self.ant, 400, 0.01, 8, mask=masc)
            if p0 is not None and len(p0) >= 12:
                p1, st, _ = cv2.calcOpticalFlowPyrLK(self.ant, cinza, p0, None,
                                                     winSize=(21, 21), maxLevel=4)
                ok = st.ravel() == 1
                if ok.sum() >= 12:
                    A, inl = cv2.estimateAffinePartial2D(
                        p0[ok], p1[ok], method=cv2.RANSAC, ransacReprojThreshold=1.5)
                    if A is not None and inl.sum() >= 10 and 0.8 < math.hypot(A[0, 0], A[1, 0]) < 1.25:
                        M = A.astype(np.float64)
                        M[:, 2] /= self.esc
        self.ant, self.dets_ant = cinza, dets
        return M


def detectar_apitos(video, inicio, duracao, taxa=16000):
    """Heuristica: tom forte e estreito entre 2 e 4,8 kHz por pelo menos ~0,15 s."""
    cmd = [ffmpeg_exe(), "-v", "quiet", "-ss", f"{inicio:.3f}", "-i", str(video)]
    if duracao is not None:
        cmd += ["-t", f"{duracao:.3f}"]
    cmd += ["-vn", "-ac", "1", "-ar", str(taxa), "-f", "s16le", "-"]
    bruto = subprocess.run(cmd, stdout=subprocess.PIPE).stdout
    x = np.frombuffer(bruto[:len(bruto) // 2 * 2], np.int16).astype(np.float32) / 32768
    jan, passo = 1024, 512
    if len(x) < jan * 4:
        return []
    freq = np.fft.rfftfreq(jan, 1 / taxa)
    banda = (freq >= 2000) & (freq <= 4800)
    hann = np.hanning(jan).astype(np.float32)
    n = 1 + (len(x) - jan) // passo
    ativo = np.zeros(n, bool)
    for a in range(0, n, 4096):  # em blocos, para nao estourar a memoria
        idx = np.arange(a, min(n, a + 4096))[:, None] * passo + np.arange(jan)
        esp = np.abs(np.fft.rfft(x[idx] * hann, axis=1)) ** 2 + 1e-9
        eb = esp[:, banda]
        pico = eb.max(axis=1)
        ativo[idx[:, 0] // passo] = ((eb.sum(1) / esp.sum(1) > 0.35)
                                     & (pico / np.median(eb, axis=1) > 60)
                                     & (pico > 0.05))
    tempos, k, dt = [], 0, passo / taxa
    while k < n:
        if ativo[k]:
            j = k
            while j < n and ativo[j:j + 3].any():
                j += 1
            if (j - k) * dt >= 0.15 and (not tempos or inicio + k * dt - tempos[-1] > 1.0):
                tempos.append(inicio + k * dt)
            k = j
        k += 1
    return tempos


def etapa_detectar(a, detector=None):
    saida = Path(a.saida)
    saida.mkdir(parents=True, exist_ok=True)
    inf = info_video(a.video)
    fps = min(a.fps_analise, inf["fps"])
    L, A = inf["largura"], inf["altura"]
    dur = None if a.fim is None else a.fim - a.inicio
    total = dur if dur is not None else max(0.0, inf["duracao"] - a.inicio)
    if detector is None:
        detector = DetectorYOLO(a.modelo, a.imgsz, a.conf, a.device)
    cam = MovimentoCamera(L, A, a.ignorar)
    linhas, Ms, lote, k = [], [], [], 0

    def processar():
        nonlocal k
        for quadro, d in zip(lote, detector(lote)):
            for x1, y1, x2, y2 in a.ignorar:
                cx, cy = (d[:, 0] + d[:, 2]) / 2 / L, (d[:, 1] + d[:, 3]) / 2 / A
                d = d[~((cx > x1) & (cx < x2) & (cy > y1) & (cy < y2))]
            if not a.sem_filtro_campo:
                d = filtrar_campo(d, quadro)
            Ms.append(cam(quadro, d))
            linhas.append(np.column_stack([np.full(len(d), k, np.float32), d]))
            k += 1
            if k % 250 == 0:
                print(f"\r  {k / fps:7.0f} s de {total:.0f} s", end="", flush=True)
        lote.clear()

    print(f"Detectando em {a.video} ({L}x{A}, analise a {fps:g} qps)")
    try:
        for q in ler_quadros(a.video, L, A, fps, a.inicio, dur):
            lote.append(q)
            if len(lote) >= a.lote:
                processar()
        if lote:
            processar()
    except KeyboardInterrupt:
        print("\nInterrompido: salvando o que ja foi processado.")
    if not Ms:
        sys.exit("Nenhum quadro foi lido.")
    print()
    apitos = [] if a.sem_audio else detectar_apitos(a.video, a.inicio, k / fps)
    meta = dict(video=str(Path(a.video).resolve()), fps_analise=fps, inicio=a.inicio,
                n_quadros=k, **inf)
    dets = np.concatenate(linhas).reshape(-1, 7)
    np.savez_compressed(saida / "deteccoes.npz", dets=dets, cam=np.array(Ms),
                        apitos=np.array(apitos, np.float64), meta=json.dumps(meta))
    pess = (dets[:, 6] != BOLA).sum() / k
    print(f"  {k} quadros, media de {pess:.1f} pessoas por quadro, {len(apitos)} apitos provaveis")
    if pess < 8:
        print("  AVISO: poucas pessoas por quadro. Tente --imgsz 1920, --conf menor, um modelo\n"
              "  treinado em futebol ou --sem-filtro-campo antes de confiar no resultado.")


# ------------------------------------------------------------------ geometria
def aplicar(M, p):
    return np.asarray(p, float) @ M[:, :2].T + M[:, 2]


def inverter(M):
    return cv2.invertAffineTransform(M)


class Camera:
    """Leva um ponto de um quadro a outro compensando pan, tilt e zoom."""

    def __init__(self, cam):
        self.cam = cam
        self.inv = [inverter(M) for M in cam]

    def levar(self, p, de, para):
        p = np.asarray(p, float)
        if para >= de:
            for f in range(de + 1, para + 1):
                p = aplicar(self.cam[f], p)
        else:
            for f in range(de, para, -1):
                p = aplicar(self.inv[f], p)
        return p


def distancia_m(p, q, h, kprof):
    """Distancia aproximada no chao, em metros, usando a altura do jogador como escala.
    kprof corrige o encurtamento da profundidade na imagem."""
    d = np.asarray(p) - np.asarray(q)
    return np.hypot(d[..., 0], d[..., 1] * kprof) / h * ALTURA_M


# ------------------------------------------------------------------ rastreamento
def rastrear(dets, cam, n, fps):
    """Associacao hungara em dois estagios (confianca alta, depois baixa)."""
    pess = dets[dets[:, 6] != BOLA]
    ini = np.searchsorted(pess[:, 0], np.arange(n + 1))
    ativos, todos = {}, {}
    prox_id, max_perdido = 0, int(round(1.0 * fps))
    for f in range(n):
        D = pess[ini[f]:ini[f + 1]]
        esc = math.hypot(cam[f][0, 0], cam[f][1, 0])
        for t in ativos.values():
            t["pe"] = aplicar(cam[f], t["pe"]) + t["v"]
            t["h"] *= esc
        livres_t, livres_d = list(ativos), list(range(len(D)))
        pes = np.column_stack([(D[:, 1] + D[:, 3]) / 2, D[:, 4]]) if len(D) else np.zeros((0, 2))
        hs = np.maximum(D[:, 4] - D[:, 2], 1.0)
        for alta in (True, False):
            di = [i for i in livres_d if (D[i, 5] >= 0.35) == alta]
            if not di or not livres_t:
                continue
            P = np.array([ativos[i]["pe"] for i in livres_t])
            H = np.array([ativos[i]["h"] for i in livres_t])
            custo = np.linalg.norm(P[:, None] - pes[di][None], axis=2) / H[:, None]
            falta = np.array([f - ativos[i]["ult"] for i in livres_t])
            limite = 0.45 + 0.08 * np.minimum(falta, 8)
            c2 = np.where(custo < limite[:, None], custo, 1e3)
            for r, c in zip(*linear_sum_assignment(c2)):
                if c2[r, c] >= 1e3:
                    continue
                i, d = livres_t[r], di[c]
                t = ativos[i]
                passo = f - t["ult"]
                resid = pes[d] - t["pe"]
                t["v"] = np.clip(0.8 * t["v"] + 0.35 * resid / passo, -0.4 * t["h"], 0.4 * t["h"])
                t["pe"], t["ult"] = pes[d].copy(), f
                t["h"] = 0.9 * t["h"] + 0.1 * hs[d]
                todos[i].append((f, *D[d, 1:5], D[d, 6]))
                livres_d.remove(d)
            livres_t = [i for i in livres_t if ativos[i]["ult"] != f]
        for i in livres_t:
            ativos[i]["v"] = ativos[i]["v"] * 0.8
            if f - ativos[i]["ult"] > max_perdido:
                del ativos[i]
        for d in livres_d:
            if D[d, 5] >= 0.20:
                ativos[prox_id] = dict(pe=pes[d].copy(), v=np.zeros(2), h=float(hs[d]), ult=f)
                todos[prox_id] = [(f, *D[d, 1:5], D[d, 6])]
                prox_id += 1
    return {i: np.array(v, float) for i, v in todos.items() if len(v) >= 3}


def preparar(trilhas, cam, fps, kprof):
    """Preenche lacunas curtas e calcula altura de referencia, velocidade e forma."""
    prep, gap = {}, int(round(0.5 * fps))
    jan = max(3, int(round(2 * fps)) | 1)
    for i, T in trilhas.items():
        f = T[:, 0].astype(int)
        quadros, caixas, reais = [], [], []
        for a in range(len(f)):
            quadros.append(f[a]); caixas.append(T[a, 1:5]); reais.append(True)
            if a + 1 < len(f) and 1 < f[a + 1] - f[a] <= gap:
                for g in range(f[a] + 1, f[a + 1]):
                    w = (g - f[a]) / (f[a + 1] - f[a])
                    quadros.append(g); reais.append(False)
                    caixas.append((1 - w) * T[a, 1:5] + w * T[a + 1, 1:5])
        q, c = np.array(quadros), np.array(caixas)
        alt = c[:, 3] - c[:, 1]
        # mediana movel: um jogador caido nao encolhe a escala
        ext = np.pad(alt, jan // 2, mode="edge")
        h = np.median(np.lib.stride_tricks.sliding_window_view(ext, jan), axis=1)
        h = np.maximum(h, 4.0)
        pe = np.column_stack([(c[:, 0] + c[:, 2]) / 2, c[:, 3]])
        vel = np.zeros((len(q), 2))
        for k in range(1, len(q)):
            if q[k] - q[k - 1] == 1:
                d = pe[k] - aplicar(cam[q[k]], pe[k - 1])
                vel[k] = d * [1, kprof] / h[k] * ALTURA_M * fps
        s = max(0.5, 0.15 * fps)
        v = np.linalg.norm(gaussian_filter1d(vel, s, axis=0, mode="nearest"), axis=1)
        prep[i] = dict(q=q, caixa=c, h=h, pe=pe, v=v, real=np.array(reais),
                       forma=alt / np.maximum(c[:, 2] - c[:, 0], 1.0),
                       arbitro=(T[:, 5] == ARBITRO).mean() > 0.8,
                       pos={int(x): k for k, x in enumerate(q)})
    return prep


# ------------------------------------------------------------------ sinais
def gerar_sinais(tr, meta, a):
    fps, n = meta["fps_analise"], meta["n_quadros"]
    L, A = meta["largura"], meta["altura"]
    por_quadro = defaultdict(list)
    for i, t in tr.items():
        for k, f in enumerate(t["q"]):
            por_quadro[int(f)].append((i, k))
    sinais = []

    def add(f, tipo, forca, ids):
        cx = [tr[i]["caixa"][tr[i]["pos"][f]] for i in ids if f in tr[i]["pos"]]
        if not cx:
            return
        cx = np.array(cx)
        u = [cx[:, 0].min(), cx[:, 1].min(), cx[:, 2].max(), cx[:, 3].max()]
        h = float(np.median([tr[i]["h"][tr[i]["pos"][f]] for i in ids if f in tr[i]["pos"]]))
        sinais.append(dict(f=int(f), tipo=tipo, forca=float(np.clip(forca, 0, 1)),
                           ids=tuple(ids), caixa=u, h=h,
                           p=np.array([(u[0] + u[2]) / 2, u[3]])))

    # distancias entre todos os pares proximos, quadro a quadro
    pares, viz = defaultdict(list), {}
    for f in range(n):
        lst = [(i, k) for i, k in por_quadro.get(f, ()) if not tr[i]["arbitro"]]
        if len(lst) < 2:
            continue
        pe = np.array([tr[i]["pe"][k] for i, k in lst])
        h = np.array([tr[i]["h"][k] for i, k in lst])
        d = distancia_m(pe[:, None], pe[None], (h[:, None] + h[None]) / 2, a.k_profundidade)
        np.fill_diagonal(d, 1e9)
        j = d.argmin(1)
        for r, (i, _) in enumerate(lst):
            viz[(i, f)] = (lst[j[r]][0], d[r, j[r]])
        for r, c in zip(*np.where(np.triu(d < 4 * a.dist_max, 1))):
            i1, i2 = sorted((lst[r][0], lst[c][0]))
            pares[(i1, i2)].append((f, d[r, c]))

    # 1) proximidade e aproximacao: picos espacados cobrindo todo o trecho proximo
    esp, atras = int(round(2.0 * fps)), max(1, int(round(0.8 * fps)))
    for (i1, i2), v in pares.items():
        fs, ds = np.array([x[0] for x in v]), np.array([x[1] for x in v])
        perto = np.where(ds < a.dist_max)[0]
        if len(perto) < 2:
            continue
        prox = 1 - ds / a.dist_max
        apr = np.zeros(len(fs))
        for k in perto:
            k0 = np.searchsorted(fs, fs[k] - atras)
            if k0 < k:
                apr[k] = max(0.0, ds[k0:k].max() - ds[k]) / 0.8 / 4.0  # 4 m/s = forca 1
        nota = prox + np.clip(apr, 0, 1)
        livres = np.zeros(len(fs), bool)
        livres[perto] = True
        while livres.any():
            k = np.where(livres, nota, -1e9).argmax()
            add(fs[k], "proximidade", prox[k], (i1, i2))
            if apr[k] > 0.1:
                add(fs[k], "aproximacao", apr[k], (i1, i2))
            livres &= np.abs(fs - fs[k]) >= esp

    for i, t in tr.items():
        if t["arbitro"]:
            continue
        q, v, forma = t["q"], t["v"], t["forma"]
        # 2) fusao/oclusao: trilha some perto de outro jogador, longe da borda
        fim = [k for k in range(len(q)) if t["real"][k]
               and (k + 1 == len(q) or q[k + 1] - q[k] > 1 or not t["real"][k + 1])]
        for k in fim:
            f = int(q[k])
            seg = q[k + 1:][t["real"][k + 1:]]
            sumico = (seg[0] if len(seg) else n) - f
            x, y = t["pe"][k]
            borda = min(x, L - x) < 0.02 * L or y > 0.99 * A
            if k < 0.4 * fps or sumico < 0.2 * fps or borda or f >= n - 2:
                continue
            o = viz.get((i, f))
            if o and o[1] < 1.5 * a.dist_max:
                add(f, "fusao", 1 - o[1] / (2 * a.dist_max), (i, o[0]))
        # 3) queda: a caixa passa de vertical a achatada
        ult, base_n, dur = -10 ** 9, int(1.5 * fps), max(2, int(round(0.25 * fps)))
        for k in range(dur, len(q) - dur + 1):
            if q[k] - ult < 2 * fps or np.median(forma[k:k + dur]) > 1.1:
                continue
            if np.median(forma[max(0, k - base_n):k]) > 1.5:
                ult, f = q[k], int(q[k])
                o = viz.get((i, f))
                ids = (i, o[0]) if o and o[1] < 2 * a.dist_max else (i,)
                add(f, "queda", 1.6 - np.median(forma[k:k + dur]), ids)
        # 4) desaceleracao brusca com alguem por perto
        ult, jv = -10 ** 9, max(2, int(round(0.7 * fps)))
        for k in range(jv, len(q)):
            pico = v[k - jv:k].max()
            if q[k] - ult < 1.5 * fps or pico < 4.0 or v[k] > 0.4 * pico:
                continue
            o = viz.get((i, int(q[k])))
            if o and o[1] < 1.5 * a.dist_max:
                ult = q[k]
                add(q[k], "desaceleracao", (pico - v[k]) / 6.0, (i, o[0]))
    return sinais


def agrupar(sinais, tr, dets, camera, apitos, meta, a):
    """Une sinais do mesmo lance (perto no tempo E no espaco) em um candidato."""
    fps, ini, n = meta["fps_analise"], meta["inicio"], meta["n_quadros"]
    sinais.sort(key=lambda s: s["f"])
    fs = [s["f"] for s in sinais]
    usado = [False] * len(sinais)
    jan = int(round(1.5 * fps))
    bolas = dets[dets[:, 6] == BOLA]
    cands = []
    ordem = sorted(range(len(sinais)),
                   key=lambda k: -PESOS[sinais[k]["tipo"]] * sinais[k]["forca"])
    for k in ordem:
        if usado[k]:
            continue
        s = sinais[k]
        grupo = []
        for j in range(bisect_left(fs, s["f"] - jan), bisect_right(fs, s["f"] + jan)):
            if usado[j]:
                continue
            o = sinais[j]
            if set(o["ids"]) & set(s["ids"]):
                junto = True
            else:
                p = camera.levar(o["p"], o["f"], s["f"])
                junto = distancia_m(p, s["p"], s["h"], a.k_profundidade) < 3.0
            if junto:
                usado[j] = True
                grupo.append(o)
        forcas = {}
        for o in grupo:
            forcas[o["tipo"]] = max(forcas.get(o["tipo"], 0), o["forca"])
        # instante e lugar: o ponto de maior proximidade; sem ele, o sinal mais forte
        prox = [o for o in grupo if o["tipo"] == "proximidade" and set(o["ids"]) & set(s["ids"])]
        ref = max(prox, key=lambda o: o["forca"]) if prox else s
        cands.append(dict(f=ref["f"], caixa=ref["caixa"], h=ref["h"], p=ref["p"],
                          ids=ref["ids"], forcas=forcas, canal="interacao"))

    for c in cands:
        b = bolas[np.abs(bolas[:, 0] - c["f"]) <= 0.4 * fps]
        if len(b):
            pb = np.column_stack([(b[:, 1] + b[:, 3]) / 2, b[:, 4]])
            d = distancia_m(pb, c["p"], c["h"], a.k_profundidade).min()
            if d < 4:
                c["forcas"]["bola"] = 1 - d / 8
        c["t"] = ini + c["f"] / fps

    # canal B: apito. Reforca lances anteriores; sem lance forte, cria um candidato proprio
    for ta in apitos:
        antes = [c for c in cands if c["canal"] == "interacao" and -0.5 <= ta - c["t"] <= 5.0]
        for c in antes:
            c["forcas"]["apito"] = max(c["forcas"].get("apito", 0), 1 - max(0, ta - c["t"]) / 10)
        t = max(ini, ta - 1.5)
        L, A = meta["largura"], meta["altura"]
        cands.append(dict(f=min(n - 1, int(round((t - ini) * fps))), t=t, ids=(), h=A / 10,
                          caixa=[0, 0, L, A], p=np.array([L / 2, A / 2]),
                          forcas={"apito": 1.0}, canal="apito"))
    for c in cands:
        r = 1.0
        for tipo, x in c["forcas"].items():
            r *= 1 - PESOS[tipo] * min(1.0, x)
        c["score"] = 1 - r
    cands.sort(key=lambda c: c["t"])
    return cands


def mmss(t):
    t = max(0.0, t)
    return f"{int(t // 60):02d}:{t % 60:04.1f}"


CAMPOS = ["id", "tempo_s", "tempo", "score", "canal", "sinais", "x1", "y1", "x2", "y2",
          "altura_ref", "trilhas", "inicio_s", "fim_s", "candidatos", "instantes"]


def juntar_lances(cands, dist, score_min):
    """Ultima etapa do filtro 1: os candidatos com score >= `score_min` que estao a ate `dist` s
    um do outro viram um lance so; repete ate nenhum lance ficar a `dist` s de outro (distancia
    entre lances = do fim de um ao inicio do outro). O instante, a caixa e as trilhas do lance sao
    as do candidato de contato de maior score; o score e o maior do grupo e cada sinal fica com a
    maior forca entre os candidatos."""
    lances = [dict(c, t0=c["t"], t1=c["t"], membros=[c]) for c in cands if c["score"] >= score_min]
    mudou = True
    while mudou:
        mudou = False
        lances.sort(key=lambda l: l["t0"])
        out = []
        for l in lances:
            if out and l["t0"] - out[-1]["t1"] <= dist:
                u = out[-1]
                u["t1"] = max(u["t1"], l["t1"])
                u["membros"] += l["membros"]
                mudou = True
            else:
                out.append(l)
        lances = out
    res = []
    for l in lances:
        m = l["membros"]
        contato = [c for c in m if c["canal"] == "interacao"]
        ref = max(contato or m, key=lambda c: c["score"])
        forcas = {}
        for c in m:
            for tipo, x in c["forcas"].items():
                forcas[tipo] = max(forcas.get(tipo, 0), x)
        # instantes dos candidatos de contato do lance: o filtro seguinte avalia cada trecho, e o
        # lance passa se qualquer trecho passar (juntar nunca faz um lance sumir)
        inst = sorted(c["t"] for c in (contato or m))
        res.append(dict(ref, score=max(c["score"] for c in m), forcas=forcas,
                        t0=l["t0"], t1=l["t1"], n=len(m), inst=inst))
    return res


def carregar(saida):
    arq = Path(saida) / "deteccoes.npz"
    if not arq.exists():
        sys.exit(f"Nao encontrei {arq}. Rode antes a etapa 'detectar'.")
    z = np.load(arq)
    return z["dets"], z["cam"], z["apitos"].tolist(), json.loads(str(z["meta"]))


def trilhas_prontas(dets, cam, meta, a):
    t = rastrear(dets, cam, meta["n_quadros"], meta["fps_analise"])
    return preparar(t, cam, meta["fps_analise"], a.k_profundidade)


def etapa_candidatos(a):
    dets, cam, apitos, meta = carregar(a.saida)
    tr = trilhas_prontas(dets, cam, meta, a)
    sinais = gerar_sinais(tr, meta, a)
    cands = agrupar(sinais, tr, dets, Camera(cam), apitos, meta, a)
    print(f"{len(cands)} candidatos")
    for lim in (0.0, 0.2, 0.4, 0.6):
        print(f"  score >= {lim:.1f}: {sum(c['score'] >= lim for c in cands):5d}")
    # ultima etapa: lances proximos viram um so
    lances = juntar_lances(cands, a.juntar, a.juntar_score_min)
    with open(Path(a.saida) / "candidatos.csv", "w", newline="", encoding="utf-8") as fp:
        w = csv.writer(fp)
        w.writerow(CAMPOS)
        for k, c in enumerate(lances, 1):
            sin = " ".join(f"{t}={x:.2f}" for t, x in sorted(c["forcas"].items()))
            w.writerow([k, f"{c['t']:.2f}", mmss(c["t"]), f"{c['score']:.3f}", c["canal"], sin,
                        *[f"{x:.0f}" for x in c["caixa"]], f"{c['h']:.1f}",
                        " ".join(map(str, c["ids"])), f"{c['t0']:.2f}", f"{c['t1']:.2f}", c["n"],
                        " ".join(f"{t:.2f}" for t in c["inst"])])
    dur = np.array([c["t1"] - c["t0"] for c in lances]) if lances else np.zeros(1)
    print(f"Juntando candidatos com score >= {a.juntar_score_min:g} a ate {a.juntar:g} s: "
          f"{len(lances)} lances (duracao mediana {np.median(dur):.0f} s, maxima {dur.max():.0f} s)")
    print(f"  {Path(a.saida) / 'candidatos.csv'}")


def ler_candidatos(saida):
    arq = Path(saida) / "candidatos.csv"
    if not arq.exists():
        sys.exit(f"Nao encontrei {arq}. Rode antes a etapa 'candidatos'.")
    with open(arq, newline="", encoding="utf-8") as fp:
        return list(csv.DictReader(fp))


# ------------------------------------------------------------------ exportacao
def caminho_recorte(c, tr, camera, f0, f1, larg_rec, kprof):
    """Centro do recorte em cada quadro de analise: segue a dupla enquanto ela esta junta
    e, depois, fica no ponto do campo onde ela estava, compensando a camera."""
    ids = [int(x) for x in c["trilhas"].split() if int(x) in tr]
    fc = c["f"]
    cx = np.array([(c["x1"] + c["x2"]) / 2, (c["y1"] + c["y2"]) / 2])
    centros = {fc: cx}
    for passo in (1, -1):
        p = cx
        f = fc
        while (f < f1) if passo == 1 else (f > f0):
            g = f + passo
            p = camera.levar(p, f, g)
            bs = [tr[i]["caixa"][tr[i]["pos"][g]] for i in ids if g in tr[i]["pos"]]
            if bs and len(bs) == len(ids):
                b = np.array(bs)
                if b[:, 2].max() - b[:, 0].min() < 0.8 * larg_rec:
                    alvo = np.array([(b[:, 0].min() + b[:, 2].max()) / 2,
                                     (b[:, 1].min() + b[:, 3].max()) / 2])
                    p = p + 0.5 * (alvo - p)
            centros[g] = p
            f = g
    arr = np.array([centros[f] for f in range(f0, f1 + 1)])
    return gaussian_filter1d(arr, 2.0, axis=0, mode="nearest")


def etapa_exportar(a):
    dets, cam, _, meta = carregar(a.saida)
    video = getattr(a, "video", None) or meta["video"]
    if not Path(video).exists():
        sys.exit(f"Video nao encontrado: {video}. Informe com --video.")
    fa, ini, n = meta["fps_analise"], meta["inicio"], meta["n_quadros"]
    L, A, fps = meta["largura"], meta["altura"], meta["fps"]
    camera = Camera(cam)
    tr = trilhas_prontas(dets, cam, meta, a)
    pasta = Path(a.saida) / "clipes"
    pasta.mkdir(exist_ok=True)
    lista = [c for c in ler_candidatos(a.saida) if float(c["score"]) >= a.score_min]
    if a.max_clipes:
        lista = sorted(lista, key=lambda c: -float(c["score"]))[:a.max_clipes]
        lista.sort(key=lambda c: float(c["tempo_s"]))
    if a.etapa == "tudo" and len(lista) > 300 and not a.max_clipes:
        print(f"{len(lista)} clipes passariam no limiar; nao exportei para nao lotar o disco.\n"
              f"Calibre com 'avaliar' e rode: exportar {a.saida} --score-min X (ou --max-clipes N)")
        return
    print(f"Exportando {len(lista)} candidatos com score >= {a.score_min}")
    fim_video = ini + n / fa
    indice = []
    for k, c in enumerate(lista, 1):
        for x in ("x1", "y1", "x2", "y2", "altura_ref", "score", "tempo_s"):
            c[x] = float(c[x])
        t = c["tempo_s"]
        c["f"] = min(n - 1, max(0, int(round((t - ini) * fa))))
        # o clipe cobre o lance inteiro (do 1o ao ultimo candidato juntado) mais a margem
        li = float(c.get("inicio_s") or t)
        lf = float(c.get("fim_s") or t)
        t0, t1 = max(ini, li - a.margem), min(fim_video, lf + a.margem)
        dur = t1 - t0
        nome = f"{int(c['id']):04d}_{mmss(t).replace(':', 'm').replace('.', 's')}"
        recortar = c["canal"] == "interacao"  # apito isolado nao tem local conhecido
        if recortar:
            lado = max((c["x2"] - c["x1"]) * 1.8, (c["y2"] - c["y1"]) * 1.8 * 4 / 3,
                       a.recorte_min * c["altura_ref"] * 4 / 3)
            w = int(min(lado, L, A * 4 / 3)) // 2 * 2
            h = int(w * 3 / 4) // 2 * 2
            f0 = min(c["f"], max(0, int((t0 - ini) * fa)))
            f1 = max(c["f"], min(n - 1, int(math.ceil((t1 - ini) * fa))))
            cent = caminho_recorte(c, tr, camera, f0, f1, w, a.k_profundidade)
            eixo = ini + np.arange(f0, f1 + 1) / fa
            g_rec = Gravador(pasta / f"{nome}_recorte.mp4", w, h, fps, video, t0, dur)
        g_full = None if a.so_recorte and recortar else \
            Gravador(pasta / f"{nome}_completo.mp4", L // 2 * 2, A // 2 * 2, fps, video, t0, dur)
        for j, q in enumerate(ler_quadros(video, L, A, fps, t0, dur)):
            tq = t0 + j / fps
            if recortar:
                x = np.interp(tq, eixo, cent[:, 0])
                y = np.interp(tq, eixo, cent[:, 1])
                x0 = int(np.clip(round(x - w / 2), 0, L - w))
                y0 = int(np.clip(round(y - h / 2), 0, A - h))
                g_rec.escrever(q[y0:y0 + h, x0:x0 + w])
            if g_full:
                if a.marcar and recortar:
                    q = q.copy()
                    cv2.rectangle(q, (x0, y0), (x0 + w, y0 + h), (0, 255, 255), 3)
                g_full.escrever(q[:A // 2 * 2, :L // 2 * 2])
        if recortar:
            g_rec.fechar()
        if g_full:
            g_full.fechar()
        indice.append([c["id"], c["tempo"], f"{t0:.2f}", f"{t1:.2f}", c["score"], c["canal"],
                       f"{nome}_recorte.mp4" if recortar else "",
                       f"{nome}_completo.mp4" if g_full else "", ""])
        print(f"\r  {k}/{len(lista)}", end="", flush=True)
    print()
    with open(pasta / "indice.csv", "w", newline="", encoding="utf-8") as fp:
        w_ = csv.writer(fp)
        w_.writerow(["id", "tempo", "inicio_s", "fim_s", "score", "canal", "recorte",
                     "completo", "e_falta"])
        w_.writerows(indice)


# ------------------------------------------------------------------ avaliacao
def ler_tempo(s):
    partes = [float(x) for x in str(s).strip().replace(",", ".").split(":")]
    t = 0.0
    for p in partes:
        t = t * 60 + p
    return t


def etapa_avaliar(a):
    _, _, _, meta = carregar(a.saida)
    ini, fim = meta["inicio"], meta["inicio"] + meta["n_quadros"] / meta["fps_analise"]
    with open(a.faltas, newline="", encoding="utf-8-sig") as fp:
        gt = [x for x in csv.DictReader(fp) if (x.get("tempo") or "").strip()]
    gt = [(ler_tempo(x["tempo"]), x) for x in gt]
    gt = [(t, x) for t, x in gt if ini <= t <= fim]
    if not gt:
        sys.exit("Nenhuma falta dentro do trecho analisado. O CSV precisa da coluna 'tempo'.")
    cands = ler_candidatos(a.saida)

    def acerta(t, x, c):
        if abs(float(c["tempo_s"]) - t) > a.tolerancia:
            return False
        if (x.get("x") or "").strip() and (x.get("y") or "").strip():
            if c["canal"] != "interacao":
                return False
            h = float(c["altura_ref"])
            return (float(c["x1"]) - 2 * h <= float(x["x"]) <= float(c["x2"]) + 2 * h
                    and float(c["y1"]) - 2 * h <= float(x["y"]) <= float(c["y2"]) + 2 * h)
        return True

    grade = np.arange(ini, fim, 0.1)
    print(f"{len(gt)} faltas anotadas, tolerancia de +/-{a.tolerancia:g} s")
    print(" score>=  candidatos  recall   acaso")
    for lim in np.arange(0, 0.75, 0.05):
        cs = [c for c in cands if float(c["score"]) >= lim]
        if not cs:
            break
        rec = np.mean([any(acerta(t, x, c) for c in cs) for t, x in gt])
        ts = np.sort([float(c["tempo_s"]) for c in cs])
        i = np.searchsorted(ts, grade)
        d = np.minimum(np.abs(grade - ts[np.clip(i, 0, len(ts) - 1)]),
                       np.abs(grade - ts[np.clip(i - 1, 0, len(ts) - 1)]))
        print(f"   {lim:4.2f}   {len(cs):8d}   {rec:6.1%}  {np.mean(d <= a.tolerancia):6.1%}")
    print("'acaso' = recall que instantes sorteados teriam so pelo tempo coberto. Se estiver\n"
          "perto do recall, o resultado nao prova nada: reduza a tolerancia ou anote x,y.")
    perdidas = [mmss(t) for t, x in gt
                if not any(acerta(t, x, c) for c in cands if float(c["score"]) >= a.score_min)]
    print(f"Faltas perdidas com score >= {a.score_min}: {', '.join(perdidas) or 'nenhuma'}")


# ------------------------------------------------------------------ linha de comando
def regiao(s):
    v = tuple(float(x) for x in s.split(","))
    if len(v) != 4 or not all(0 <= x <= 1 for x in v):
        raise argparse.ArgumentTypeError("use x1,y1,x2,y2 com valores entre 0 e 1")
    return v


def montar_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="etapa", required=True)

    def grupo_detectar(s):
        s.add_argument("--modelo", default="yolo11m.pt", help="pesos YOLO (COCO ou de futebol)")
        s.add_argument("--imgsz", type=int, default=1280)
        s.add_argument("--conf", type=float, default=0.10)
        s.add_argument("--device", default=None, help="0, 1, cpu, mps (padrao: automatico)")
        s.add_argument("--lote", type=int, default=8, help="reduza se faltar memoria na GPU")
        s.add_argument("--fps-analise", type=float, default=12.5)
        s.add_argument("--inicio", type=ler_tempo, default=0.0, help="segundos ou mm:ss")
        s.add_argument("--fim", type=ler_tempo, default=None, help="segundos ou mm:ss")
        s.add_argument("--ignorar", type=regiao, action="append", default=[],
                       help="regiao fixa x1,y1,x2,y2 (0 a 1), p. ex. o placar; pode repetir")
        s.add_argument("--sem-filtro-campo", action="store_true")
        s.add_argument("--sem-audio", action="store_true", help="nao procurar apitos")

    def grupo_regras(s):
        s.add_argument("--dist-max", type=float, default=2.0, help="metros aproximados")
        s.add_argument("--juntar", type=float, default=5.0,
                       help="s: candidatos a ate essa distancia viram um lance so (padrao 5)")
        s.add_argument("--juntar-score-min", type=float, default=0.6,
                       help="so candidatos com esse score entram nos lances (padrao 0.6; com 0 "
                            "os candidatos fracos, espalhados pelo jogo todo, viram poucos lances enormes)")
        s.add_argument("--k-profundidade", type=float, default=2.0,
                       help="maior para cameras mais baixas (2 a 4)")

    def grupo_exportar(s):
        s.add_argument("--score-min", type=float, default=0.20)
        s.add_argument("--margem", type=float, default=5.0, help="segundos antes e depois")
        s.add_argument("--recorte-min", type=float, default=4.0,
                       help="altura minima do recorte, em alturas de jogador")
        s.add_argument("--so-recorte", action="store_true")
        s.add_argument("--marcar", action="store_true", help="desenha o recorte no video completo")
        s.add_argument("--max-clipes", type=int, default=0, help="so os N de maior score")

    s = sub.add_parser("detectar"); s.add_argument("video"); s.add_argument("--saida", default="saida")
    grupo_detectar(s)
    s = sub.add_parser("candidatos"); s.add_argument("saida"); grupo_regras(s)
    s = sub.add_parser("exportar"); s.add_argument("saida"); s.add_argument("--video", default=None)
    grupo_regras(s); grupo_exportar(s)
    s = sub.add_parser("avaliar"); s.add_argument("saida")
    s.add_argument("--faltas", required=True, help="CSV com coluna tempo e, se possivel, x,y")
    s.add_argument("--tolerancia", type=float, default=2.0)
    s.add_argument("--score-min", type=float, default=0.20)
    s = sub.add_parser("tudo"); s.add_argument("video"); s.add_argument("--saida", default="saida")
    grupo_detectar(s); grupo_regras(s); grupo_exportar(s)
    return p


def main(argv=None):
    a = montar_args().parse_args(argv)
    if a.etapa in ("detectar", "tudo"):
        etapa_detectar(a)
    if a.etapa in ("candidatos", "tudo"):
        etapa_candidatos(a)
    if a.etapa in ("exportar", "tudo"):
        etapa_exportar(a)
    if a.etapa == "avaliar":
        etapa_avaliar(a)


if __name__ == "__main__":
    main()
