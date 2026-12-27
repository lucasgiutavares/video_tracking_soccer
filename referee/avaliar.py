#!/usr/bin/env python3
"""
Avaliacao das saidas dos filtros contra um gabarito, e material para anotar o gabarito.

Gabarito (--gabarito): um lance por linha, "instante [tipo]" (instante em s ou mm:ss; tipo
opcional, padrao 'falta'), ou CSV com colunas 'tempo' e, opcionalmente, 'tipo'. Linhas com #
sao comentarios. Tipos sugeridos: falta, impedimento, lateral, escanteio, tiro_de_meta, gol,
substituicao, outro. Um gabarito so com minutos ("8 Falta Flamengo") nao serve: o instante
precisa ter segundos (mm:ss).

Para cada pasta de filtro (candidatos.csv com inicio_s/fim_s, ou tempo_s), um lance acerta uma
falta se ela esta dentro do seu intervalo com --tolerancia s de folga:
  revocacao = faltas com algum lance / faltas
  precisao  = lances com alguma falta / lances
  acaso     = fracao do tempo coberta pelos lances (com a folga): a revocacao que instantes
              sorteados teriam
Com outros tipos no gabarito, conta tambem a que paradas correspondem os lances que nao sao falta.

--anotar PASTA grava em PASTA (os lances finais) anotacao.csv, com TODOS os apitos do jogo
(2_apito_parada/apitos.csv), o lance final que cobre cada um, o clipe dele e colunas tipo e
observacao em branco, e folhas/<mm>m<ss>.jpg (quadros de 3 s antes a 9 s depois de cada apito).
Toda falta e apitada: anotando o tipo de cada apito, o gabarito fica completo, com as faltas
que o sistema perdeu e as outras paradas. Preenchido, o anotacao.csv serve como gabarito.

Exemplos:
  python avaliar.py output/<execucao> --gabarito faltas.csv
  python avaliar.py output/<execucao>/2_apito_parada --gabarito faltas.txt --tolerancia 5
  python avaliar.py output/<execucao> --anotar output/<execucao>/3_arbitragem
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np


def mmss(t):
    t = max(0.0, float(t))
    return f"{int(t // 60):02d}:{t % 60:04.1f}"


def ler_tempo(s):
    s = str(s).strip()
    v = 0.0
    for p in s.split(":"):
        v = v * 60 + float(p)
    return v


def ler_gabarito(caminho):
    """[(instante, tipo)]."""
    linhas = Path(caminho).read_text(encoding="utf-8-sig").splitlines()
    cab = [c.strip().lower() for c in linhas[0].split(",")] if linhas else []
    out = []
    if "tempo" in cab:
        with open(caminho, newline="", encoding="utf-8-sig") as fp:
            for r in csv.DictReader(fp):
                t = (r.get("tempo") or "").strip()
                if not t or t.startswith("#"):
                    continue
                if "tipo" in r:  # com coluna tipo (ex.: anotacao.csv), linha sem tipo fica de fora
                    tipo = (r.get("tipo") or "").strip().lower()
                    if tipo:
                        out.append((ler_tempo(t), tipo))
                else:
                    out.append((ler_tempo(t), "falta"))
        return out
    for ln in linhas:
        tok = ln.strip().split()
        if not tok or tok[0].startswith("#"):
            continue
        tipo = tok[1].lower() if len(tok) > 1 and tok[1][0].isalpha() else "falta"
        if ":" not in tok[0] and float(tok[0]) < 130 and len(tok) > 1 and tok[1][0].isalpha():
            # "8 Falta Flamengo": minuto, nao instante
            sys.exit(f"{caminho}: '{ln.strip()}' parece um minuto, nao um instante. Use mm:ss "
                     "(ex.: 07:59.3 falta) ou segundos.")
        out.append((ler_tempo(tok[0]), tipo))
    return out


def ler_lances(pasta):
    arq = Path(pasta) / "candidatos.csv"
    if not arq.exists():
        return None
    with open(arq, newline="", encoding="utf-8") as fp:
        rows = list(csv.DictReader(fp))
    out = []
    for r in rows:
        if r.get("canal", "interacao") != "interacao":
            continue
        t = float(r["tempo_s"])
        out.append(dict(r, t0=float(r.get("inicio_s") or t), t1=float(r.get("fim_s") or t)))
    return out


def duracao_video(raiz):
    for c in (Path(raiz) / "1_contatos" / "deteccoes.npz", Path(raiz) / "deteccoes.npz"):
        if c.exists():
            m = json.loads(str(np.load(c, allow_pickle=True)["meta"]))
            return float(m["inicio"]), float(m["inicio"]) + float(m["n_quadros"]) / float(m["fps_analise"])
    return None


def avaliar(lances, gab, tol, ini, fim, alvo="falta"):
    faltas = [t for t, tipo in gab if tipo == alvo]
    perto = lambda l, t: l["t0"] - tol <= t <= l["t1"] + tol
    achadas = [any(perto(l, t) for l in lances) for t in faltas]
    certos = [any(perto(l, t) for t in faltas) for l in lances]
    grade = np.arange(ini, fim, 0.1)
    cob = np.zeros(len(grade), bool)
    for l in lances:
        cob |= (grade >= l["t0"] - tol) & (grade <= l["t1"] + tol)
    R = sum(achadas) / len(faltas) if faltas else float("nan")
    P = sum(certos) / len(lances) if lances else float("nan")
    F = 2 * P * R / (P + R) if lances and faltas and P + R > 0 else 0.0
    outros = {}
    for l, ok in zip(lances, certos):
        if ok:
            continue
        tipos = sorted({tipo for t, tipo in gab if tipo != alvo and perto(l, t)}) or ["sem anotacao"]
        outros["/".join(tipos)] = outros.get("/".join(tipos), 0) + 1
    return dict(lances=len(lances), faltas=len(faltas), achadas=sum(achadas), certos=sum(certos),
                revocacao=R, precisao=P, f1=F, acaso=float(cob.mean()) if len(grade) else float("nan"),
                perdidas=[mmss(t) for t, ok in zip(faltas, achadas) if not ok], outros=outros)


def pastas_de(alvo):
    alvo = Path(alvo)
    if (alvo / "candidatos.csv").exists():
        return alvo.parent, [alvo]
    return alvo, sorted(p for p in alvo.iterdir() if p.is_dir() and (p / "candidatos.csv").exists())


def anotar(raiz, pasta, video):
    """anotacao.csv + folhas/<apito>.jpg na pasta `pasta` (lances finais): um apito por linha
    (de <raiz>/2_apito_parada/apitos.csv), com o lance final que o cobre e o clipe dele."""
    import cv2
    pasta = Path(pasta)
    lances = ler_lances(pasta) or []
    arq_ap = Path(raiz) / "2_apito_parada" / "apitos.csv"
    if arq_ap.exists():
        with open(arq_ap, newline="", encoding="utf-8") as fp:
            apitos = [(float(r["tempo_s"]), r.get("forte", "")) for r in csv.DictReader(fp)]
    else:  # sem a lista de apitos: os proprios lances
        apitos = [(float(l.get("apito_s") or l["t1"]), l.get("apito_forte", "")) for l in lances]
    (pasta / "folhas").mkdir(exist_ok=True)
    clipes = {p.name.split("_")[0]: p for p in (pasta / "clipes").glob("*_completo.mp4")} \
        if (pasta / "clipes").exists() else {}
    cap = cv2.VideoCapture(str(video)) if video and Path(video).exists() else None
    with open(pasta / "anotacao.csv", "w", newline="", encoding="utf-8") as fp:
        w = csv.writer(fp)
        w.writerow(["tempo", "tempo_s", "apito_forte", "lance", "clipe", "folha", "tipo", "observacao"])
        for t, forte in apitos:
            dono = next((l for l in lances if l["t0"] - 1 <= t <= l["t1"] + 1), None)
            ident = f"{int(float(dono['id'])):04d}" if dono and dono.get("id") else ""
            folha = ""
            if cap is not None:
                quadros = []
                for o in (-3, 0, 2, 4, 6, 9):
                    cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, t + o) * 1000)
                    ok, img = cap.read()
                    img = cv2.resize(img, (640, 360)) if ok else np.zeros((360, 640, 3), np.uint8)
                    txt = f"{mmss(t + o)}  ({o:+d} s do apito)"
                    cv2.putText(img, txt, (8, 24), 0, 0.7, (0, 0, 0), 4)
                    cv2.putText(img, txt, (8, 24), 0, 0.7, (255, 255, 255), 2)
                    quadros.append(img)
                folha = f"folhas/{mmss(t).replace(':', 'm')}.jpg"
                cv2.imwrite(str(pasta / folha), np.vstack([np.hstack(quadros[i:i + 3]) for i in (0, 3)]),
                            [cv2.IMWRITE_JPEG_QUALITY, 80])
            clipe = clipes.get(ident)
            w.writerow([mmss(t), f"{t:.2f}", forte, ident, str(clipe.relative_to(pasta)) if clipe else "",
                        folha, "", ""])
    return pasta / "anotacao.csv", len(apitos)


def main(argv=None):
    p = argparse.ArgumentParser(description="Avalia as saidas dos filtros contra um gabarito.")
    p.add_argument("alvo", help="pasta de uma execucao do pipeline ou de um filtro")
    p.add_argument("--gabarito", default=None)
    p.add_argument("--tolerancia", type=float, default=5.0)
    p.add_argument("--tipo", default="falta", help="tipo de lance procurado (padrao falta)")
    p.add_argument("--json", default=None, help="grava o resultado neste arquivo")
    p.add_argument("--anotar", default=None, help="pasta de filtro cujos lances vao para anotacao")
    p.add_argument("--video", default=None, help="video, para as folhas de anotacao")
    a = p.parse_args(argv)

    raiz, pastas = pastas_de(a.alvo)
    ini_fim = duracao_video(raiz)
    if a.anotar:
        video = a.video
        if not video and (raiz / "execucao.json").exists():
            video = json.loads((raiz / "execucao.json").read_text(encoding="utf-8")).get("video")
        arq, n = anotar(raiz, a.anotar, video)
        print(f"Anotacao: {n} apitos em {arq}" + ("" if video else " (sem video: sem folhas)"))
        print("  preencha a coluna 'tipo' de cada apito (falta, impedimento, lateral, escanteio,\n"
              "  tiro_de_meta, gol, inicio, fim, outro, ou deixe vazio se nao foi apito); uma falta sem\n"
              "  apito na lista vai numa linha nova, com 'tempo' (mm:ss) e 'tipo'. Linhas sem tipo nao\n"
              "  entram no gabarito.")
    if not a.gabarito:
        return 0
    gab = ler_gabarito(a.gabarito)
    if ini_fim is None:
        ini_fim = (0.0, max(t for t, _ in gab) + 60)
    ini, fim = ini_fim
    gab = [(t, tipo) for t, tipo in gab if ini <= t <= fim]
    tipos = {}
    for _, tipo in gab:
        tipos[tipo] = tipos.get(tipo, 0) + 1
    print(f"Gabarito: {', '.join(f'{v} {k}' for k, v in sorted(tipos.items()))}; tolerancia +/-{a.tolerancia:g} s")
    res = {}
    for pasta in pastas:
        lances = ler_lances(pasta)
        r = avaliar(lances, gab, a.tolerancia, ini, fim, a.tipo)
        res[pasta.name] = r
        print(f"  {pasta.name:16s} lances {r['lances']:4d}  revocacao {r['achadas']}/{r['faltas']} "
              f"(acaso {r['acaso']:.0%})  precisao {r['certos']}/{r['lances']} = {r['precisao']:.1%}  "
              f"F1 {r['f1']:.2f}")
        if r["perdidas"]:
            print(f"  {'':16s} perdidas: {', '.join(r['perdidas'])}")
        if len(tipos) > 1 and r["outros"]:
            print(f"  {'':16s} os outros lances: "
                  + ", ".join(f"{v} {k}" for k, v in sorted(r["outros"].items(), key=lambda x: -x[1])))
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
