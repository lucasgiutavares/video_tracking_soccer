#!/usr/bin/env python3
"""
Filtro 3: arbitragem e recomeco.

Modulo independente: le as SAIDAS do filtro 2 (candidatos.csv com os lances aprovados, o apito
da decisao e a qualidade dele) e o deteccoes.npz do filtro 1, e olha o video em volta do apito:

  1. Arbitros: pessoas com camisa amarelo-limao e calcao escuro (o goleiro amarelo tem calcao
     amarelo). O ASSISTENTE e o arbitro que fica na borda dos atletas da mesma faixa da imagem
     (quase ninguem alem dele, em cima ou embaixo, porque ele corre na linha lateral); o outro e
     o CENTRAL.
     Cores ajustaveis (--cor-camisa, --cor-calcao) para jogos com outro uniforme de arbitragem.
  2. Pose (yolo11m-pose) de cada arbitro: braco ERGUIDO (punho acima da cabeca: bandeira do
     assistente, tiro livre indireto do central) e braco APONTANDO (estendido na horizontal:
     direcao do tiro livre, escanteio, tiro de meta).
  3. Recomeco: a bola fica PARADA (compensando o movimento da camera) depois do apito, e a que
     distancia do ponto do contato (levado pelo movimento da camera ate o quadro do recomeco):
     no tiro livre a bola e posta onde houve a falta.
  4. Cortes de camera (replay, outro angulo) encerram a observacao depois do apito.

Decisao (cada regra pode ser desligada):
  - assistente: ele ergue a bandeira perto do apito (--bandeira-antes / --bandeira-depois) E o
    central ergue o braco depois dele -> reprova. E o impedimento (tiro livre indireto) e a
    saida de bola sinalizada (lateral, escanteio, tiro de meta).
  - apito fraco (o filtro 2 nao achou um tom limpo de apito): precisa de confirmacao visual,
    bola parada no local do contato (tiro livre) ou o central apontando; sem ela -> reprova.
  - os demais lances passam. Sem video legivel ou sem arbitro visivel, o sinal fica vazio e o
    lance passa: na duvida o filtro nao reprova.

Saidas (--destino):
  eventos.csv     todos os lances de entrada, com os sinais medidos, a decisao e o motivo
  candidatos.csv  so os aprovados, com as colunas da entrada (inicio_s/fim_s = decisao)
  [quadros/]      com --quadros, um quadro anotado por lance (arbitros, pose e bola)

Exemplo (normalmente rodado pelo pipeline.py, depois do filtro 2):
  python filtros/f3_arbitragem.py saida/2_apito_parada --deteccoes saida/1_contatos/deteccoes.npz \\
      --video jogo.mp4 --destino saida/3_arbitragem
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

JOGADOR, ARBITRO, BOLA = 0, 1, 2
# COCO: 0 nariz, 5/6 ombros, 7/8 cotovelos, 9/10 punhos, 11/12 quadris
OMBROS, COTOVELOS, PUNHOS, QUADRIS = (5, 6), (7, 8), (9, 10), (11, 12)


def mmss(t):
    t = max(0.0, float(t))
    return f"{int(t // 60):02d}:{t % 60:04.1f}"


def faixa_hsv(s):
    """'24-42,90,110' -> (hmin, hmax, smin, vmin)."""
    h, sat, v = s.split(",")
    h0, h1 = h.split("-")
    return int(h0), int(h1), int(sat), int(v)


# ------------------------------------------------------------------ entrada
def carregar(entrada, deteccoes):
    entrada = Path(entrada)
    with open(entrada / "candidatos.csv", newline="", encoding="utf-8") as fp:
        rd = csv.DictReader(fp)
        campos, lances = rd.fieldnames, list(rd)
    npz = Path(deteccoes) if deteccoes else entrada / "deteccoes.npz"
    if not npz.exists():
        sys.exit(f"deteccoes.npz nao encontrado ({npz}): informe --deteccoes.")
    z = np.load(npz, allow_pickle=True)
    meta = json.loads(str(z["meta"]))
    dets = z["dets"]
    dets = dets[np.argsort(dets[:, 0], kind="stable")]
    return lances, campos, dets, z["cam"], meta


# ------------------------------------------------------------------ video
class Leitor:
    """Le quadros em ordem a partir de um instante (pula com grab, decodifica so os pedidos)."""

    def __init__(self, video):
        import cv2
        self.cv2 = cv2
        self.cap = cv2.VideoCapture(str(video))
        if not self.cap.isOpened():
            raise OSError(f"nao abri {video}")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 25.0
        self.pos = None
        self.larg = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))

    def quadro(self, t):
        n = int(round(t * self.fps))
        if self.pos is None or n < self.pos or n - self.pos > 3 * self.fps:
            self.cap.set(self.cv2.CAP_PROP_POS_FRAMES, n)
            self.pos = n
        while self.pos < n:
            self.cap.grab()
            self.pos += 1
        ok, img = self.cap.read()
        self.pos += 1
        return img if ok else None


def assinatura(img, cv2):
    hsv = cv2.cvtColor(cv2.resize(img, (160, 90)), cv2.COLOR_BGR2HSV)
    h = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
    return cv2.normalize(h, h).flatten()


# ------------------------------------------------------------------ arbitros
def cor_arbitro(img, caixa, camisa, calcao_vmax, cv2):
    """Fracao de pixels amarelo-limao no tronco e de pixels escuros no calcao."""
    x1, y1, x2, y2 = caixa
    h, w = y2 - y1, x2 - x1
    H, W = img.shape[:2]
    tor = img[max(0, int(y1 + .18 * h)):min(H, int(y1 + .45 * h)), max(0, int(x1 + .2 * w)):min(W, int(x2 - .2 * w))]
    cal = img[max(0, int(y1 + .5 * h)):min(H, int(y1 + .65 * h)), max(0, int(x1 + .25 * w)):min(W, int(x2 - .25 * w))]
    if tor.size < 12 or cal.size < 6:
        return 0.0, 0.0
    a = cv2.cvtColor(tor, cv2.COLOR_BGR2HSV)
    lima = ((a[..., 0] >= camisa[0]) & (a[..., 0] <= camisa[1]) & (a[..., 1] >= camisa[2])
            & (a[..., 2] >= camisa[3])).mean()
    escuro = (cv2.cvtColor(cal, cv2.COLOR_BGR2HSV)[..., 2] <= calcao_vmax).mean()
    return float(lima), float(escuro)


def arbitros_no_quadro(img, D, a, cv2, escala):
    """[(caixa, papel, lado)] dos arbitros do quadro; papel 'central' ou 'assistente'."""
    pess = D[D[:, 6] != BOLA]
    caixas = pess[:, 1:5] * escala
    refs = []
    for i, c in enumerate(caixas):
        if c[3] - c[1] < a.altura_min:
            continue
        lima, escuro = cor_arbitro(img, c, a.camisa, a.calcao_vmax, cv2)
        if lima >= a.min_camisa and escuro >= a.min_calcao:
            refs.append(i)
    # sem caixas repetidas (o YOLO as vezes da duas para a mesma pessoa)
    refs.sort(key=lambda i: -(caixas[i, 2] - caixas[i, 0]) * (caixas[i, 3] - caixas[i, 1]))
    uni = []
    for i in refs:
        c = caixas[i]
        ok = True
        for j in uni:
            d = caixas[j]
            ix = max(0, min(c[2], d[2]) - max(c[0], d[0])) * max(0, min(c[3], d[3]) - max(c[1], d[1]))
            if ix >= 0.5 * (c[2] - c[0]) * (c[3] - c[1]):
                ok = False
                break
        if ok:
            uni.append(i)
    outros = np.setdiff1d(np.arange(len(caixas)), refs)
    largura = img.shape[1]
    out = []
    for i in uni:
        c = caixas[i]
        h = c[3] - c[1]
        papel, lado = "central", ""
        # a linha lateral fica na diagonal: compara com os atletas da mesma faixa horizontal
        # (se houver ao menos 3), senao com todos
        cx = (caixas[outros, 0] + caixas[outros, 2]) / 2
        perto = np.abs(cx - (c[0] + c[2]) / 2) <= a.faixa * largura
        pes = caixas[outros[perto], 3] if perto.sum() >= 3 else caixas[outros, 3]
        if len(pes) >= (3 if perto.sum() >= 3 else a.min_atletas):
            abaixo = float(np.mean(pes > c[3] + 0.15 * h))
            acima = float(np.mean(pes < c[3] - 0.15 * h))
            if min(abaixo, acima) <= a.borda:
                papel, lado = "assistente", "embaixo" if abaixo <= acima else "em cima"
        out.append((c, papel, lado))
    return out


def recorte(img, c):
    """Recorte com folga para os bracos e a bandeira acima da cabeca."""
    H, W = img.shape[:2]
    x1, y1, x2, y2 = c
    w, h = x2 - x1, y2 - y1
    X1, X2 = int(max(0, x1 - 0.7 * w)), int(min(W, x2 + 0.7 * w))
    Y1, Y2 = int(max(0, y1 - 0.9 * h)), int(min(H, y2 + 0.1 * h))  # a caixa nao inclui o braco erguido
    return img[Y1:Y2, X1:X2], (X1, Y1)


def gesto(kp, conf, cmin=0.35):
    """('erguido', 'apontando') a partir dos 17 pontos COCO de uma pessoa."""
    ok = conf >= cmin
    if not all(ok[i] for i in OMBROS) or not any(ok[i] for i in QUADRIS):
        return False, False
    ombro_y = kp[list(OMBROS), 1].mean()
    quad = [kp[i, 1] for i in QUADRIS if ok[i]]
    tronco = max(np.mean(quad) - ombro_y, 4.0)
    erguido = apontando = False
    for p, o, c in zip(PUNHOS, OMBROS, COTOVELOS):
        if ok[c] and kp[c, 1] - kp[o, 1] < -0.15 * tronco:
            erguido = True
        if not ok[p]:
            continue
        dy = kp[p, 1] - kp[o, 1]
        if dy < -0.35 * tronco:
            erguido = True
        elif abs(dy) < 0.45 * tronco and abs(kp[p, 0] - kp[o, 0]) > 0.75 * tronco:
            apontando = True
    return erguido, apontando


class Pose:
    def __init__(self, modelo, device):
        from ultralytics import YOLO
        self.m = YOLO(modelo)
        self.args = dict(imgsz=320, conf=0.25, verbose=False, device=device)

    def __call__(self, crops):
        """Para cada recorte: (erguido, apontando, pontos) da pessoa mais central e maior."""
        out = []
        for k in range(0, len(crops), 32):
            for r, img in zip(self.m.predict(crops[k:k + 32], **self.args), crops[k:k + 32]):
                if r.keypoints is None or len(r.boxes) == 0:
                    out.append((False, False, None))
                    continue
                b = r.boxes.xyxy.cpu().numpy()
                H, W = img.shape[:2]
                cx, cy = (b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2
                area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
                i = int(np.argmax(area / (W * H) - np.hypot(cx / W - 0.5, cy / H - 0.55)))
                kp = r.keypoints.xy.cpu().numpy()[i]
                cf = r.keypoints.conf.cpu().numpy()[i] if r.keypoints.conf is not None else np.ones(17)
                e, ap = gesto(kp, cf)
                out.append((e, ap, kp))
        return out


# ------------------------------------------------------------------ bola
def leva(pt, cam, f0, f1):
    """Leva um ponto do quadro de analise f0 ao f1 (f1 > f0) pelo movimento da camera."""
    p = np.asarray(pt, float)
    for f in range(f0 + 1, f1 + 1):
        if 0 <= f < len(cam):
            M = cam[f]
            p = M[:, :2] @ p + M[:, 2]
    return p


def bola_parada(amostras, cam, a):
    """Maior trecho com a bola parada (no campo, compensando a camera): (duracao, posicao,
    quadro, altura de caixa) no fim do trecho. amostras: [(t, f, bola_xy|None, h_mediana)]
    depois do apito, ate o corte."""
    melhor, atual, ant = (0.0, None), None, None
    for t, f, b, h in amostras:
        if b is None:
            continue
        if ant is not None:
            t_a, f_a, p_a, _ = ant
            d = np.linalg.norm(leva(p_a, cam, f_a, f) - b) / max(h, 8.0)
            if d / max(t - t_a, 1e-3) <= a.bola_vel_max and t - t_a <= 1.2:
                atual = [t_a if atual is None else atual[0], t, b, f, h]
            else:
                atual = None
            if atual is not None and atual[1] - atual[0] > melhor[0]:
                melhor = (atual[1] - atual[0], tuple(atual[2:]))
        ant = (t, f, b, h)
    dur, onde = melhor
    return (dur, *onde) if onde else (0.0, None, None, None)


def ponto_contato(lance, ini, fa):
    """(quadro, ponto) do contato: os pes no meio da caixa do candidato."""
    try:
        x1, y1, x2, y2 = (float(lance[k]) for k in ("x1", "y1", "x2", "y2"))
        return int(round((float(lance["tempo_s"]) - ini) * fa)), ((x1 + x2) / 2, y2)
    except (KeyError, ValueError, TypeError):
        return None


def distancia_contato(contato, b, f_b, h, cam, fa, max_s=40.0):
    """Distancia (alturas de caixa) entre um ponto do quadro f_b e o ponto do contato, levado
    pelo movimento da camera do quadro do contato ate f_b. None se nao da para medir."""
    if contato is None or b is None or f_b is None:
        return None
    f_c, pc = contato
    if f_c > f_b or (f_b - f_c) / fa > max_s:
        return None
    return float(np.linalg.norm(leva(pc, cam, f_c, f_b) - np.asarray(b)) / max(h, 8.0))


# ------------------------------------------------------------------ principal
def analisar(lance, leitor, dets, ini_d, cam, meta, pose, a, cv2, dest_quadros=None):
    fa, ini = float(meta["fps_analise"]), float(meta["inicio"])
    escala = leitor.larg / float(meta.get("largura") or leitor.larg)
    ta = float(lance["apito_s"]) if lance.get("apito_s") else float(lance["fim_s"])
    t0, t1 = ta - a.antes, ta + a.depois
    passo = max(1, int(round(fa / a.amostras_s)))
    f_ini = max(0, int(round((t0 - ini) * fa)))
    f_fim = min(int(meta["n_quadros"]) - 1, int(round((t1 - ini) * fa)))
    sig = None
    amostras, crops, donos = [], [], []
    corte = None
    melhor_quadro = None
    for f in range(f_ini, f_fim + 1, passo):
        t = ini + f / fa
        img = leitor.quadro(t)
        if img is None:
            break
        s = assinatura(img, cv2)
        if sig is not None and cv2.compareHist(sig, s, cv2.HISTCMP_CORREL) < a.corte:
            if t > ta + 0.3:
                corte = t
                break
            amostras, crops, donos = [], [], []  # corte antes do apito: so vale o que vem depois
        sig = s
        D = dets[ini_d[f]:ini_d[f + 1]]
        refs = arbitros_no_quadro(img, D, a, cv2, escala)
        pess = D[D[:, 6] != BOLA]
        h_med = float(np.median(pess[:, 4] - pess[:, 2]) * escala) if len(pess) else 0.0
        bolas = D[D[:, 6] == BOLA]
        if len(bolas) and len(pess):  # bola acima de todos os atletas e placa ou torcida
            bolas = bolas[bolas[:, 4] >= pess[:, 2].min() - h_med / escala]
        bola = None
        if len(bolas):
            b = bolas[bolas[:, 5].argmax()]
            bola = np.array([(b[1] + b[3]) / 2, (b[2] + b[4]) / 2]) * escala
        amostras.append((t, f, bola, h_med))
        for c, papel, lado in refs:
            cr, org = recorte(img, c)
            if cr.size == 0:
                continue
            crops.append(cr)
            donos.append((t, papel, lado, c, org))
        if dest_quadros is not None and abs(t - (ta + 1.0)) < passo / fa / 2 + 1e-6:
            melhor_quadro = (img.copy(), refs, bola)
    res = pose(crops) if crops else []
    dt = passo / fa
    sinais = {"arbitros_vistos": len({round(d[0], 2) for d in donos}) * dt, "corte_s": corte}
    def dur(papel, campo, de, ate):
        return sum(dt for (t, p, *_), r in zip(donos, res) if p == papel and de <= t <= ate and r[campo])
    sinais["central_erguido_s"] = dur("central", 0, ta, ta + a.gesto_depois)
    sinais["central_apontando_s"] = dur("central", 1, ta, ta + a.gesto_depois)
    sinais["assistente_visto_s"] = sum(dt for d in donos if d[1] == "assistente")
    sinais["bandeira_s"] = dur("assistente", 0, ta - a.bandeira_antes, ta + a.bandeira_depois)
    sinais["assistente_apontando_s"] = dur("assistente", 1, ta, ta + a.gesto_depois)
    lados = [d[2] for d in donos if d[1] == "assistente"]
    sinais["assistente_lado"] = max(set(lados), key=lados.count) if lados else ""
    depois = [x for x in amostras if x[0] >= ta]
    dur_b, b, f_b, h_b = bola_parada(depois, cam, a)
    sinais["bola_parada_s"] = dur_b
    contato = ponto_contato(lance, ini, fa)
    sinais["bola_dist_contato"] = (distancia_contato(contato, b / escala, f_b, h_b / escala, cam, fa)
                                   if b is not None else None)
    # o central vai ao local da falta? distancia dele ao contato no apito e a menor depois
    dist_c = []
    for t, papel, lado, c, org in donos:
        if papel == "central" and ta <= t <= ta + a.gesto_depois:
            f = int(round((t - ini) * fa))
            d = distancia_contato(contato, (((c[0] + c[2]) / 2) / escala, c[3] / escala), f,
                                  (c[3] - c[1]) / escala, cam, fa)
            if d is not None:
                dist_c.append((t, d))
    sinais["central_dist_apito"] = dist_c[0][1] if dist_c and dist_c[0][0] <= ta + 1.5 else None
    sinais["central_dist_min"] = min(d for _, d in dist_c) if dist_c else None
    if dest_quadros is not None and melhor_quadro is not None:
        img, refs, bola = melhor_quadro
        for c, papel, lado in refs:
            cor = (0, 0, 255) if papel == "central" else (255, 0, 255)
            cv2.rectangle(img, (int(c[0]), int(c[1])), (int(c[2]), int(c[3])), cor, 2)
            cv2.putText(img, papel, (int(c[0]), int(c[1]) - 4), 0, 0.5, cor, 2)
        for (t, papel, lado, c, org), r in zip(donos, res):
            if abs(t - (ta + 1.0)) < dt / 2 + 1e-6 and r[2] is not None:
                for x, y in r[2]:
                    if x > 0 or y > 0:
                        cv2.circle(img, (int(x + org[0]), int(y + org[1])), 2, (0, 255, 255), -1)
        if bola is not None:
            cv2.circle(img, (int(bola[0]), int(bola[1])), 9, (255, 255, 0), 2)
        cv2.imwrite(str(dest_quadros / f"{lance.get('id', 'x')}_{mmss(ta).replace(':', 'm')}.jpg"), img)
    return sinais


def decidir(lance, s, a):
    forte = str(lance.get("apito_forte", "1")) != "0"
    if not a.sem_assistente and s["bandeira_s"] >= a.min_gesto and s["central_erguido_s"] >= a.min_gesto:
        return False, "assistente sinalizou (bandeira) e o central gesticulou"
    if not forte and not a.sem_apito_fraco:
        d = s["bola_dist_contato"]
        tiro_livre = s["bola_parada_s"] >= a.min_bola_parada and d is not None and d <= a.dist_contato
        aponta = s["central_apontando_s"] >= a.min_gesto
        if not (tiro_livre or aponta):
            return False, "apito fraco sem confirmacao visual"
    return True, ""


def main(argv=None):
    p = argparse.ArgumentParser(description="Confirma os lances pelo arbitro, assistentes e recomeco.")
    p.add_argument("entrada", help="pasta com o candidatos.csv do filtro 2")
    p.add_argument("--deteccoes", default=None, help="deteccoes.npz (padrao: <entrada>/deteccoes.npz)")
    p.add_argument("--video", default=None, help="video (padrao: o registrado em deteccoes.npz)")
    p.add_argument("--destino", default=None, help="pasta de saida (padrao: <entrada>/arbitragem)")
    p.add_argument("--modelo-pose", default="yolo11m-pose.pt")
    p.add_argument("--device", default=None)
    p.add_argument("--quadros", action="store_true", help="grava um quadro anotado por lance")
    g = p.add_argument_group("observacao")
    g.add_argument("--antes", type=float, default=5.0, help="s antes do apito")
    g.add_argument("--depois", type=float, default=10.0, help="s depois do apito")
    g.add_argument("--amostras-s", type=float, default=6.25, help="quadros analisados por segundo")
    g.add_argument("--corte", type=float, default=0.5, help="correlacao de cor abaixo da qual ha corte")
    g = p.add_argument_group("arbitros")
    g.add_argument("--cor-camisa", default="24-42,90,110", help="H min-max, S min, V min (HSV OpenCV)")
    g.add_argument("--calcao-vmax", type=int, default=80, help="V maximo do calcao escuro")
    g.add_argument("--min-camisa", type=float, default=0.30)
    g.add_argument("--min-calcao", type=float, default=0.40)
    g.add_argument("--altura-min", type=float, default=24, help="altura minima da caixa (px)")
    g.add_argument("--min-atletas", type=int, default=6)
    g.add_argument("--borda", type=float, default=0.10, help="fracao max. de atletas alem da borda")
    g.add_argument("--faixa", type=float, default=0.2,
                   help="meia largura (fracao da imagem) da faixa de atletas comparada ao arbitro")
    g = p.add_argument_group("decisao")
    g.add_argument("--bandeira-antes", type=float, default=5.0, help="janela da bandeira: s antes do apito")
    g.add_argument("--bandeira-depois", type=float, default=3.0, help="... e s depois")
    g.add_argument("--gesto-depois", type=float, default=6.0)
    g.add_argument("--min-gesto", type=float, default=0.5, help="s minimos de um gesto")
    g.add_argument("--bola-vel-max", type=float, default=0.3, help="bola parada: alturas de caixa/s")
    g.add_argument("--min-bola-parada", type=float, default=1.5)
    g.add_argument("--dist-contato", type=float, default=4.0,
                   help="tiro livre: bola parada a ate N alturas de caixa do ponto do contato")
    g.add_argument("--sem-assistente", action="store_true", help="nao reprova pelo sinal do assistente")
    g.add_argument("--sem-apito-fraco", action="store_true", help="nao pede confirmacao ao apito fraco")
    a = p.parse_args(argv)
    a.camisa = faixa_hsv(a.cor_camisa)

    import cv2
    entrada = Path(a.entrada)
    lances, campos, dets, cam, meta = carregar(entrada, a.deteccoes)
    video = a.video or meta.get("video")
    destino = Path(a.destino) if a.destino else entrada / "arbitragem"
    destino.mkdir(parents=True, exist_ok=True)
    dq = None
    if a.quadros:
        dq = destino / "quadros"
        dq.mkdir(exist_ok=True)
    ini_d = np.searchsorted(dets[:, 0], np.arange(int(meta["n_quadros"]) + 1))

    print(f"{len(lances)} lances do filtro 2")
    sinais = []
    if lances:
        leitor = Leitor(video)
        pose = Pose(a.modelo_pose, a.device)
        ordem = sorted(range(len(lances)), key=lambda i: float(lances[i].get("apito_s") or lances[i]["fim_s"]))
        sinais = [None] * len(lances)
        for k, i in enumerate(ordem, 1):
            sinais[i] = analisar(lances[i], leitor, dets, ini_d, cam, meta, pose, a, cv2, dq)
            print(f"  {k}/{len(lances)}", end="", flush=True)
        print()

    def fmt(v, nd=2):
        if v is None or v == "":
            return ""
        if isinstance(v, bool):
            return str(int(v))
        if isinstance(v, str):
            return v
        return "" if not np.isfinite(v) else f"{v:.{nd}f}"

    cols = ["arbitros_vistos", "central_erguido_s", "central_apontando_s", "assistente_visto_s",
            "assistente_lado", "bandeira_s", "assistente_apontando_s", "bola_parada_s",
            "bola_dist_contato", "central_dist_apito", "central_dist_min", "corte_s"]
    aprov, motivos = [], {}
    with open(destino / "eventos.csv", "w", newline="", encoding="utf-8") as fp:
        w = csv.writer(fp)
        w.writerow(["lance", "tempo_s", "inicio_s", "fim_s", "apito_s", "apito_forte", *cols,
                    "aprovado", "motivo"])
        for l, s in zip(lances, sinais):
            ok, mot = decidir(l, s, a)
            if ok:
                aprov.append(l)
            else:
                motivos[mot] = motivos.get(mot, 0) + 1
            w.writerow([l.get("id", ""), l["tempo_s"], l.get("inicio_s", ""), l.get("fim_s", ""),
                        l.get("apito_s", ""), l.get("apito_forte", ""), *[fmt(s[c]) for c in cols],
                        int(ok), mot])
    with open(destino / "candidatos.csv", "w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=campos)
        w.writeheader()
        w.writerows(aprov)
    print(f"Lances aprovados: {len(aprov)} de {len(lances)}"
          + (f" (reprovados: {', '.join(f'{v} {k}' for k, v in motivos.items())})" if motivos else ""))
    vistos = sum(1 for s in sinais if s["arbitros_vistos"] > 0)
    assist = sum(1 for s in sinais if s["assistente_visto_s"] > 0)
    print(f"  arbitro visto em {vistos} lances, assistente em {assist}")
    for nome in ("eventos.csv", "candidatos.csv"):
        print(f"  {destino / nome}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
