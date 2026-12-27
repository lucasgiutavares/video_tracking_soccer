#!/usr/bin/env python3
"""
Filtro 2: confirmacao de lances de falta pelo apito e pela parada coletiva.

Modulo independente: le apenas as SAIDAS do filtro anterior (candidatos.csv e deteccoes.npz, no
formato gravado pelo f1_detector_contatos.py) e o video, e decide quais contatos viraram lance de
falta provavel: o arbitro apitou e o jogo parou logo depois.

  1. Eventos: lances do canal 'interacao' com score >= --score-min (o filtro 1 ja junta os
     candidatos proximos em lances, com inicio_s e fim_s), agrupados se ainda estiverem a menos de
     --agrupar s um do outro.
  2. Apito: algum apito entre --apito-antes s antes do inicio do evento e --apito-depois s depois
     do fim. Os apitos vem do proprio audio do video (tom estreito e de frequencia fixa na faixa
     do apito do jogo) somados aos gravados em deteccoes.npz.
  3. Parada coletiva: velocidade mediana dos atletas (alturas de caixa por segundo, descontando o
     movimento da camera) entre --parada-de e --parada-ate s depois do trecho, dividida pela de
     --parada-antes s antes dele; passa se a razao for < --parada-max.
  Qualidade do apito: FORTE se ha, a ate 1 s, um tom plano na faixa do apito com proeminencia
  >= --apito-forte-db; FRACO se nao ha tom (so o detector do filtro 1 o viu) ou ele e torto. Na
  janela vale o 1o apito forte (senao o 1o). O apito fraco nao reprova: o filtro 3 pede uma
  confirmacao visual para ele.
  Apito e parada sao medidos em cada trecho do lance (os instantes dos candidatos que o filtro 1
  juntou, agrupados a --agrupar s), e o lance passa se QUALQUER trecho passar: juntar candidatos
  em lances so aumenta o lance, nunca faz uma falta sumir. Sem atletas suficientes
     depois (corte de camera), a parada nao e medida e o evento passa (--exigir-medida reprova).

Formato esperado de deteccoes.npz:
  dets  (N, 7) quadro de analise, x1, y1, x2, y2, confianca, classe (0 jogador, 1 arbitro, 2 bola)
  cam   (n, 2, 3) transformacao afim que leva pontos do quadro anterior ao atual
  apitos (k,) instantes (s) dos apitos
  meta  JSON com video, fps_analise, inicio e n_quadros

Saidas (--destino, padrao <entrada>/filtrado):
  eventos.csv     todos os eventos, com os sinais medidos, se passaram e por que nao
  candidatos.csv  os lances aprovados, com as colunas da entrada; inicio_s/fim_s passam a ser o
                  intervalo da DECISAO (do trecho que decidiu ate o apito), e o lance inteiro do
                  filtro 1 fica em lance_inicio_s/lance_fim_s; mais evento, apito_s, apito_forte
  apitos.csv      apitos usados (instante, origem e qualidade)

Exemplo (normalmente rodado pelo pipeline.py, depois do filtro 1):
  python filtros/f2_apito_parada.py saida/1_contatos --destino saida/2_apito_parada
  python filtros/f2_apito_parada.py saida/1_contatos --gabarito faltas.txt --tolerancia 5
"""
import argparse
import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

BOLA = 2
AUDIO_SR, N_FFT, HOP = 16000, 1024, 256


# ------------------------------------------------------------------ utilidades
def mmss(t):
    t = max(0.0, float(t))
    return f"{int(t // 60):02d}:{t % 60:04.1f}"


def ler_tempo(s):
    """'123.4', '2:03.4' ou '1:02:03' -> segundos."""
    s = str(s).strip()
    v = 0.0
    for parte in s.split(":"):
        v = v * 60 + float(parte)
    return v


def ffmpeg():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        sys.exit("ffmpeg nao encontrado: instale o ffmpeg ou rode com --sem-audio.")


def carregar_entrada(entrada, deteccoes=None):
    entrada = Path(entrada)
    npz, csv_c = Path(deteccoes) if deteccoes else entrada / "deteccoes.npz", entrada / "candidatos.csv"
    for arq in (npz, csv_c):
        if not arq.exists():
            sys.exit(f"Nao encontrei {arq}.")
    z = np.load(npz, allow_pickle=False)
    meta = json.loads(str(z["meta"]))
    with open(csv_c, newline="", encoding="utf-8") as fp:
        leitor = csv.DictReader(fp)
        cands, campos = list(leitor), leitor.fieldnames
    return z["dets"], z["cam"], z["apitos"].astype(float), meta, cands, campos


# ------------------------------------------------------------------ apitos no audio
def carregar_audio(video, inicio, duracao):
    """Audio mono 16 kHz do trecho; None se o video nao tem audio ou ele e mudo."""
    cmd = [ffmpeg(), "-v", "error", "-nostdin", "-ss", f"{inicio:.3f}", "-i", str(video),
           "-t", f"{duracao:.3f}", "-map", "0:a:0?", "-af", "aresample=async=1:first_pts=0",
           "-ac", "1", "-ar", str(AUDIO_SR), "-f", "s16le", "-"]
    r = subprocess.run(cmd, capture_output=True)
    if not r.stdout:
        return None
    y = np.frombuffer(r.stdout, np.int16)
    if float(np.percentile(np.abs(y[::97].astype(np.float32)), 99)) < 8:
        return None
    return y


def quadros_tonais(y, fmin=1800, fmax=5000):
    """Por quadro de 16 ms: frequencia do pico, proeminencia local (o quanto o pico se destaca
    dos bins vizinhos: tom estreito) e subida sobre o fundo daquela frequencia no minuto."""
    janela = np.hanning(N_FFT).astype(np.float32)
    freqs = np.fft.rfftfreq(N_FFT, 1 / AUDIO_SR)
    banda = np.flatnonzero((freqs >= fmin) & (freqs <= fmax))
    fb, dt = freqs[banda], HOP / AUDIO_SR
    n = max(0, (len(y) - N_FFT) // HOP + 1)
    bloco = int(60 / dt)
    vizinhos = np.r_[-26:-6, 6:26]
    prom, pico, subida = (np.zeros(n, np.float32) for _ in range(3))
    for a in range(0, n, bloco):
        b = min(a + bloco, n)
        seg = y[a * HOP:(b - 1) * HOP + N_FFT].astype(np.float32)
        q = np.lib.stride_tricks.sliding_window_view(seg, N_FFT)[::HOP] * janela
        db = 10 * np.log10(np.abs(np.fft.rfft(q, axis=1)[:, banda]) ** 2 + 1.0)
        k = db.argmax(1)
        lin = np.arange(len(k))
        topo = db[lin, k]
        nb = np.clip(k[:, None] + vizinhos, 0, len(banda) - 1)
        prom[a:b] = topo - np.median(db[lin[:, None], nb], axis=1)
        subida[a:b] = topo - np.median(db, axis=0)[k]
        pico[a:b] = fb[k]
    return prom, subida, pico, dt


def tons(prom, subida, pico, dt, min_quadros=6):
    """Trechos continuos de tom estreito: inicio, duracao, frequencia, oscilacao, proeminencia."""
    ok = (prom >= 10) & (subida >= 6)
    out, i, n = [], 0, len(ok)
    while i < n:
        if not ok[i]:
            i += 1
            continue
        j, falhas, k = i, 0, i + 1
        while k < n and falhas <= 2:
            if ok[k] and abs(pico[k] - pico[j]) < 120:
                j, falhas = k, 0
            else:
                falhas += 1
            k += 1
        sel = np.arange(i, j + 1)[ok[i:j + 1]]
        if len(sel) >= min_quadros:
            t, f = sel * dt, pico[sel].astype(np.float64)
            reta = np.polyfit(t - t[0], f, 1)
            out.append({"t": i * dt, "dur": (j - i + 1) * dt, "f": float(np.median(f)),
                        "osc": float(np.std(f - np.polyval(reta, t - t[0]))),
                        "prom": float(np.median(prom[sel]))})
        i = j + 1
    return out


def faixa_do_apito(ts, fmin=3000, fmax=4600, meia=600):
    """O apito do jogo e o tom forte e plano mais frequente: moda da frequencia desses tons."""
    f = np.array([e["f"] for e in ts if e["prom"] >= 24 and e["osc"] < 25 and fmin <= e["f"] <= fmax])
    if len(f) < 3:
        return 3300.0, fmax
    h, bordas = np.histogram(f, bins=np.arange(fmin, fmax + 1, 100))
    moda = float(bordas[np.convolve(h, np.ones(5), "same").argmax()] + 50)
    return max(fmin, moda - meia), min(fmax, moda + meia)


def apitos_no_audio(y, min_prom_db=20.0, max_osc=40.0, juntar=1.2):
    """Instantes (s desde o inicio do audio) dos apitos: tom plano, estreito e curto na faixa do
    apito do jogo. Sopros seguidos viram um apito, no instante do mais forte. Devolve tambem os
    tons achados e a faixa do apito, para medir a qualidade dos apitos de outras fontes."""
    ts = tons(*quadros_tonais(y))
    lo, hi = faixa_do_apito(ts)
    sopros = []
    for e in ts:
        if lo <= e["f"] <= hi and e["prom"] >= min_prom_db and e["osc"] < max_osc and e["dur"] <= 1.5:
            forca = (np.clip((e["prom"] - min_prom_db) / 15, 0, 1) * 0.6
                     + np.clip(1 - e["osc"] / max_osc, 0, 1) * 0.2 + np.clip(e["dur"] / 0.4, 0, 1) * 0.2)
            sopros.append([e["t"], e["dur"], float(forca)])
    out = []
    for t, dur, forca in sopros:
        if out and t - (out[-1][0] + out[-1][1]) <= juntar:
            o = out[-1]
            fim = t + dur
            if forca > o[2] + 0.15:
                o[0], o[2] = t, forca
            o[1] = fim - o[0]
        else:
            out.append([t, dur, forca])
    return [t for t, _, _ in out], ts, (lo, hi)


def qualidade_apitos(apitos, ts, faixa, inicio, forte_db, max_osc=40.0, raio=1.0, folga=300.0):
    """Para cada apito: o tom mais forte a ate `raio` s dele, na faixa do apito (com `folga` Hz).
    O apito e FORTE se esse tom tem proeminencia >= forte_db e frequencia plana (oscilacao <
    max_osc); sem tom (so o detector do filtro 1 o viu) ou com tom torto, e FRACO."""
    lo, hi = faixa[0] - folga, faixa[1] + folga
    t_ton = np.array([inicio + e["t"] for e in ts]) if ts else np.zeros(0)
    out = []
    for t, _ in apitos:
        idx = np.flatnonzero(np.abs(t_ton - t) <= raio)
        sel = [ts[i] for i in idx if lo <= ts[i]["f"] <= hi]
        if not sel:
            out.append({"prom": float("nan"), "dur": float("nan"), "osc": float("nan"), "forte": False})
            continue
        b = max(sel, key=lambda e: e["prom"])
        out.append({"prom": b["prom"], "dur": b["dur"], "osc": b["osc"],
                    "forte": bool(b["prom"] >= forte_db and b["osc"] < max_osc)})
    return out


def unir_apitos(fontes, sep=1.0):
    """[(instante, origem)] sem repetir o mesmo apito achado por duas fontes."""
    todos = sorted((t, nome) for nome, ts in fontes for t in ts)
    out = []
    for t, nome in todos:
        if out and t - out[-1][0] <= sep:
            if nome not in out[-1][1].split("+"):
                out[-1] = (out[-1][0], out[-1][1] + "+" + nome)
            continue
        out.append((t, nome))
    return out


# ------------------------------------------------------------------ velocidade coletiva
def velocidade_coletiva(dets, cam, n, fps, min_atletas=4, porta=0.5):
    """Por quadro de analise: mediana do deslocamento dos pes dos atletas desde o quadro anterior,
    em alturas de caixa por segundo. Cada pe e ligado ao pe mais proximo do quadro anterior
    (levado ao quadro atual pelo movimento da camera), se estiver a menos de `porta` altura de
    caixa; nao precisa de rastreamento. NaN com menos de `min_atletas` ligacoes."""
    pess = dets[dets[:, 6] != BOLA]
    pess = pess[np.argsort(pess[:, 0], kind="stable")]
    ini = np.searchsorted(pess[:, 0], np.arange(n + 1))
    vel = np.full(n, np.nan)
    ant = None
    for f in range(n):
        D = pess[ini[f]:ini[f + 1]]
        pe = np.column_stack([(D[:, 1] + D[:, 3]) / 2, D[:, 4]])
        h = np.maximum(D[:, 4] - D[:, 2], 4.0)
        if ant is not None and len(D) and len(ant):
            M = cam[f]
            prev = ant @ M[:, :2].T + M[:, 2]
            dist = np.linalg.norm(pe[:, None] - prev[None], axis=2)
            k = dist.argmin(1)
            d = dist[np.arange(len(D)), k] / h
            # cada pe anterior so serve a um atual (o mais perto)
            uso = {}
            for i in np.argsort(d):
                if d[i] <= porta and k[i] not in uso:
                    uso[k[i]] = i
            if len(uso) >= min_atletas:
                vel[f] = float(np.median(d[list(uso.values())])) * fps
        ant = pe
    return vel


def mediana_trecho(vel, inicio, fps, t0, t1, min_validos=0.3):
    i0 = max(0, int(round((t0 - inicio) * fps)))
    i1 = min(len(vel), int(round((t1 - inicio) * fps)))
    v = vel[i0:i1]
    ok = np.isfinite(v)
    if len(v) == 0 or ok.mean() < min_validos:
        return float("nan")
    return float(np.median(v[ok]))


# ------------------------------------------------------------------ eventos e avaliacao
def agrupar_eventos(cands, score_min, gap):
    sel = sorted((c for c in cands if c.get("canal") == "interacao" and float(c["score"]) >= score_min),
                 key=lambda c: float(c["tempo_s"]))
    def intervalo(c):  # lance do filtro 1 (inicio_s..fim_s) ou candidato isolado
        t = float(c["tempo_s"])
        return float(c.get("inicio_s") or t), float(c.get("fim_s") or t)

    sel.sort(key=lambda c: intervalo(c)[0])
    eventos = []
    for c in sel:
        t0, t1 = intervalo(c)
        if eventos and t0 - eventos[-1]["fim"] <= gap:
            eventos[-1]["fim"] = max(eventos[-1]["fim"], t1)
            eventos[-1]["cands"].append(c)
        else:
            eventos.append({"inicio": t0, "fim": t1, "cands": [c]})
    for e in eventos:
        melhor = max(e["cands"], key=lambda c: float(c["score"]))
        e["score"], e["pico"] = float(melhor["score"]), float(melhor["tempo_s"])
        # trechos: os instantes dos candidatos juntados pelo filtro 1, agrupados a `gap` s (sem a
        # coluna 'instantes', o proprio intervalo do lance)
        ts = sorted(float(x) for c in e["cands"] for x in (c.get("instantes") or "").split())
        if not ts:
            e["trechos"] = [intervalo(c) for c in e["cands"]]
            continue
        tr = [[ts[0], ts[0]]]
        for t in ts[1:]:
            if t - tr[-1][1] <= gap:
                tr[-1][1] = t
            else:
                tr.append([t, t])
        e["trechos"] = [tuple(x) for x in tr]
    return eventos


def ler_gabarito(caminho):
    """Instantes das faltas: CSV com coluna 'tempo' ou um instante por linha (s ou mm:ss);
    o resto da linha e ignorado, e linhas com # sao comentarios."""
    linhas = Path(caminho).read_text(encoding="utf-8-sig").splitlines()
    if linhas and "tempo" in [c.strip().lower() for c in linhas[0].split(",")]:
        with open(caminho, newline="", encoding="utf-8-sig") as fp:
            return [ler_tempo(x["tempo"]) for x in csv.DictReader(fp) if (x.get("tempo") or "").strip()]
    out = []
    for ln in linhas:
        tok = ln.strip().split()
        if tok and not tok[0].startswith("#"):
            out.append(ler_tempo(tok[0]))
    return out


def avaliar(eventos, gt, tol, ini, fim, rotulo):
    """Revocacao, precisao por evento e a revocacao que instantes sorteados teriam (acaso)."""
    if not eventos:
        print(f"  {rotulo:7s} nenhum evento")
        return
    perto = lambda e, g: e["inicio"] - tol <= g <= e["fim"] + tol
    achadas = [any(perto(e, g) for e in eventos) for g in gt]
    certos = sum(any(perto(e, g) for g in gt) for e in eventos)
    grade = np.arange(ini, fim, 0.1)
    coberto = np.zeros(len(grade), bool)
    for e in eventos:
        coberto |= (grade >= e["inicio"] - tol) & (grade <= e["fim"] + tol)
    print(f"  {rotulo:7s} eventos {len(eventos):4d}  revocacao {sum(achadas)}/{len(gt)} "
          f"(acaso {coberto.mean():.0%})  precisao {certos}/{len(eventos)} = {certos / len(eventos):.1%}")
    perdidas = [mmss(g) for g, ok in zip(gt, achadas) if not ok]
    if perdidas:
        print(f"          perdidas: {', '.join(perdidas)}")


# ------------------------------------------------------------------ principal
def main(argv=None):
    p = argparse.ArgumentParser(description="Confirma contatos candidatos pelo apito e pela parada coletiva.")
    p.add_argument("entrada", help="pasta com o candidatos.csv do filtro anterior")
    p.add_argument("--deteccoes", default=None,
                   help="deteccoes.npz do filtro 1 (padrao: <entrada>/deteccoes.npz)")
    p.add_argument("--video", default=None, help="video (padrao: o registrado em deteccoes.npz)")
    p.add_argument("--destino", default=None, help="pasta de saida (padrao: <entrada>/filtrado)")
    p.add_argument("--score-min", type=float, default=0.6)
    p.add_argument("--agrupar", type=float, default=2.0, help="s entre candidatos do mesmo evento")
    g = p.add_argument_group("apito")
    g.add_argument("--apito-antes", type=float, default=2.0, help="s antes do inicio do evento")
    g.add_argument("--apito-depois", type=float, default=12.0, help="s depois do fim do evento")
    g.add_argument("--apito-db", type=float, default=20.0, help="proeminencia minima do tom (dB)")
    g.add_argument("--apito-forte-db", type=float, default=20.0,
                   help="proeminencia do tom para o apito contar como forte (dB)")
    g.add_argument("--sem-audio", action="store_true",
                   help="nao analisa o audio: usa so os apitos de deteccoes.npz")
    g = p.add_argument_group("parada coletiva")
    g.add_argument("--parada-max", type=float, default=0.8,
                   help="razao maxima velocidade depois / antes (padrao 0.8)")
    g.add_argument("--parada-antes", type=float, default=4.0, help="s antes do trecho (referencia)")
    g.add_argument("--parada-de", type=float, default=2.0, help="inicio da janela depois do trecho")
    g.add_argument("--parada-ate", type=float, default=8.0, help="fim da janela depois do trecho")
    g.add_argument("--exigir-medida", action="store_true",
                   help="reprova o evento quando a parada nao pode ser medida")
    g = p.add_argument_group("avaliacao")
    g.add_argument("--gabarito", default=None,
                   help="instantes das faltas: CSV com coluna 'tempo' ou um por linha (s ou mm:ss)")
    g.add_argument("--tolerancia", type=float, default=5.0)
    a = p.parse_args(argv)

    entrada = Path(a.entrada)
    dets, cam, apitos_npz, meta, cands, campos = carregar_entrada(entrada, a.deteccoes)
    fps, n, ini = float(meta["fps_analise"]), int(meta["n_quadros"]), float(meta["inicio"])
    fim = ini + n / fps
    video = a.video or meta.get("video")
    destino = Path(a.destino) if a.destino else entrada / "filtrado"
    destino.mkdir(parents=True, exist_ok=True)

    fontes = [("deteccoes.npz", list(apitos_npz))]
    tons_audio, faixa = None, None
    if not a.sem_audio:
        if not video or not Path(video).exists():
            sys.exit(f"Video nao encontrado ({video}): informe --video ou use --sem-audio.")
        print(f"Apitos no audio de {Path(video).name} ({mmss(ini)} a {mmss(fim)})...")
        y = carregar_audio(video, ini, fim - ini)
        if y is None:
            print("  video sem audio: ficam so os apitos de deteccoes.npz")
        else:
            ts_audio, tons_audio, faixa = apitos_no_audio(y, a.apito_db)
            fontes.append(("audio", [ini + t for t in ts_audio]))
    apitos = unir_apitos(fontes)
    t_apito = np.array([t for t, _ in apitos])
    print("  " + ", ".join(f"{nome}: {len(ts)}" for nome, ts in fontes) + f"; sem repeticao: {len(apitos)}")
    if tons_audio is not None:
        qual = qualidade_apitos(apitos, tons_audio, faixa, ini, a.apito_forte_db)
        print(f"  fortes (tom plano >= {a.apito_forte_db:g} dB na faixa {faixa[0]:.0f}-{faixa[1]:.0f} Hz): "
              f"{sum(q['forte'] for q in qual)}; fracos: {sum(not q['forte'] for q in qual)}")
    else:  # sem audio nao ha como medir: todos contam como fortes, como antes
        qual = [{"prom": float("nan"), "dur": float("nan"), "osc": float("nan"), "forte": True} for _ in apitos]
    forte = np.array([q["forte"] for q in qual], bool)

    print("Velocidade coletiva...")
    vel = velocidade_coletiva(dets, cam, n, fps)

    eventos = agrupar_eventos(cands, a.score_min, a.agrupar)
    for e in eventos:
        # o lance passa se qualquer trecho dele passar: apito por perto e parada logo depois
        escolha = None
        for t0, t1 in e["trechos"]:
            k = np.flatnonzero((t_apito >= t0 - a.apito_antes) & (t_apito <= t1 + a.apito_depois))
            if len(k) and forte[k].any():  # o apito do trecho e o 1o forte da janela, se houver
                k = k[forte[k]]
            antes = mediana_trecho(vel, ini, fps, t0 - a.parada_antes, t0)
            depois = mediana_trecho(vel, ini, fps, t1 + a.parada_de, t1 + a.parada_ate)
            medida = np.isfinite(antes) and np.isfinite(depois) and antes > 0
            razao = depois / antes if medida else float("nan")
            parou = razao < a.parada_max if medida else not a.exigir_medida
            ok = bool(len(k)) and parou
            motivo = "" if ok else "sem apito" if not len(k) else "jogo seguiu" if medida else "parada nao medida"
            cand = dict(trecho=(t0, t1), apito=float(t_apito[k[0]]) if len(k) else None,
                        apito_origem=apitos[k[0]][1] if len(k) else "",
                        apito_q=qual[k[0]] if len(k) else None, vel_antes=antes,
                        vel_depois=depois, razao=razao, aprovado=ok, motivo=motivo)
            # guarda o trecho aprovado; sem nenhum, o 1o com apito (ou o 1o)
            # guarda o 1o trecho aprovado com apito forte; senao o 1o aprovado; sem nenhum, o 1o com
            # apito (ou o 1o)
            melhor = lambda c: (c["aprovado"], c["aprovado"] and c["apito_q"]["forte"], c["apito"] is not None)
            if escolha is None or melhor(cand) > melhor(escolha):
                escolha = cand
            if ok and cand["apito_q"]["forte"]:
                break
        e.update(escolha)
        # intervalo da decisao: do trecho que decidiu ate o apito (item usado na avaliacao, nos
        # clipes e no filtro seguinte); o lance inteiro do filtro 1 fica em lance_inicio/lance_fim
        t0, t1 = e["trecho"]
        if e["apito"] is not None:
            t0, t1 = min(t0, e["apito"]), max(t1, e["apito"])
        e["decisao"] = (t0, t1)

    def fmt(v, nd=2):
        return "" if v is None or not np.isfinite(v) else f"{v:.{nd}f}"

    with open(destino / "eventos.csv", "w", newline="", encoding="utf-8") as fp:
        w = csv.writer(fp)
        w.writerow(["evento", "inicio_s", "fim_s", "inicio", "pico_s", "score_max", "candidatos",
                    "trechos", "trecho_inicio_s", "trecho_fim_s",
                    "apito_s", "apito_dt", "apito_origem", "apito_prom_db", "apito_forte",
                    "decisao_inicio_s", "decisao_fim_s",
                    "vel_antes", "vel_depois", "razao_parada", "aprovado", "motivo"])
        for k, e in enumerate(eventos, 1):
            w.writerow([k, fmt(e["inicio"]), fmt(e["fim"]), mmss(e["inicio"]), fmt(e["pico"]),
                        fmt(e["score"], 3), len(e["cands"]), len(e["trechos"]),
                        fmt(e["trecho"][0]), fmt(e["trecho"][1]), fmt(e["apito"]),
                        fmt(e["apito"] - e["trecho"][1] if e["apito"] is not None else None, 1),
                        e["apito_origem"], fmt(e["apito_q"]["prom"], 1) if e["apito_q"] else "",
                        int(e["apito_q"]["forte"]) if e["apito_q"] else "",
                        fmt(e["decisao"][0]), fmt(e["decisao"][1]),
                        fmt(e["vel_antes"], 3), fmt(e["vel_depois"], 3),
                        fmt(e["razao"], 3), int(e["aprovado"]), e["motivo"]])
    aprovados = [e for e in eventos if e["aprovado"]]
    # candidatos.csv: os lances aprovados, com o intervalo da decisao em inicio_s/fim_s
    extra = ["evento", "lance_inicio_s", "lance_fim_s", "apito_s", "apito_forte"]
    with open(destino / "candidatos.csv", "w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=list(campos) + [c for c in extra if c not in campos])
        w.writeheader()
        for k, e in enumerate(eventos, 1):
            if not e["aprovado"]:
                continue
            for c in e["cands"]:
                w.writerow(dict(c, evento=k, lance_inicio_s=c.get("inicio_s") or c["tempo_s"],
                                lance_fim_s=c.get("fim_s") or c["tempo_s"],
                                inicio_s=fmt(e["decisao"][0]), fim_s=fmt(e["decisao"][1]),
                                apito_s=fmt(e["apito"]), apito_forte=int(e["apito_q"]["forte"])))
    with open(destino / "apitos.csv", "w", newline="", encoding="utf-8") as fp:
        w = csv.writer(fp)
        w.writerow(["tempo_s", "tempo", "origem", "prom_db", "duracao_s", "oscilacao_hz", "forte"])
        for (t, nome), q in zip(apitos, qual):
            w.writerow([f"{t:.2f}", mmss(t), nome, fmt(q["prom"], 1), fmt(q["dur"]), fmt(q["osc"], 1),
                        int(q["forte"])])

    motivos = {}
    for e in eventos:
        if not e["aprovado"]:
            motivos[e["motivo"]] = motivos.get(e["motivo"], 0) + 1
    print(f"\nEventos com score >= {a.score_min:g}: {len(eventos)}; aprovados: {len(aprovados)}"
          + (f" (reprovados: {', '.join(f'{v} {k}' for k, v in motivos.items())})" if motivos else ""))
    for nome in ("eventos.csv", "candidatos.csv", "apitos.csv"):
        print(f"  {destino / nome}")

    if a.gabarito:
        gt = [t for t in ler_gabarito(a.gabarito) if ini <= t <= fim]
        if not gt:
            sys.exit("Nenhuma falta do gabarito dentro do trecho analisado.")
        print(f"\nAvaliacao: {len(gt)} faltas, tolerancia +/-{a.tolerancia:g} s")
        avaliar(eventos, gt, a.tolerancia, ini, fim, "antes")
        avaliar([dict(e, inicio=e["decisao"][0], fim=e["decisao"][1]) for e in aprovados],
                gt, a.tolerancia, ini, fim, "depois")
    return 0


if __name__ == "__main__":
    sys.exit(main())
