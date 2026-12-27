#!/usr/bin/env python3
"""
Roda os filtros de lances de falta em ordem; cada etapa le a saida da anterior.

  etapa 1  filtro 1 · deteccao      video -> 1_contatos/deteccoes.npz   (YOLO, camera, apitos; GPU)
  etapa 2  filtro 1 · candidatos    deteccoes.npz -> 1_contatos/candidatos.csv   (regras de contato)
  etapa 3  filtro 2 · apito+parada  1_contatos -> 2_apito_parada/candidatos.csv  (+ eventos, apitos)
  etapa 4  filtro 3 · arbitragem    2_apito_parada -> 3_arbitragem/candidatos.csv  (+ eventos.csv)
  etapa 5  clipes (opcional, --clipes)  3_arbitragem -> 3_arbitragem/clipes/*.mp4
  etapa 6  avaliacao e anotacao     3_arbitragem/anotacao.csv + folhas/ (todos os apitos, para
                                    anotar o gabarito) e, com --gabarito, avaliacao.json

Cada execucao grava tudo numa pasta propria dentro de --saida:

  <video>_<AAAA-MM-DD_HHhMMmSS>_v<versao>/
    1_contatos/        deteccoes.npz, candidatos.csv
    2_apito_parada/    eventos.csv, candidatos.csv, apitos.csv
    3_arbitragem/      eventos.csv, candidatos.csv, anotacao.csv, folhas/ [, clipes/]
    avaliacao.json     com --gabarito: revocacao, precisao e F1 de cada filtro
    pipeline.log       tudo o que as etapas escreveram na tela
    execucao.json      versao (VERSION + commit do git), data e hora, comando, opcoes,
                       tempo e situacao de cada etapa, resumo e lista de arquivos gerados
    gabarito.*         copia do gabarito usado (com --gabarito)

A etapa 1 e a demorada: --reusar PASTA_OU_NPZ copia o deteccoes.npz de uma execucao anterior para
a pasta nova e pula a deteccao.

Exemplos:
  python pipeline.py ../original/cam_principal_1t.mp4
  python pipeline.py jogo.mp4 --inicio 10:00 --fim 25:00 --gabarito faltas.txt
  python pipeline.py jogo.mp4 --reusar output/jogo_2026-12-27_14h30m05_v1.0.0 --f2 "--parada-max 0.7"
  python pipeline.py jogo.mp4 --clipes --exportar "--max-clipes 30"
  python pipeline.py jogo.mp4 --reusar output/<execucao> --clipes --f3 "--quadros" --gabarito faltas.csv
"""
import argparse
import csv
import datetime as dt
import json
import os
import platform
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

AQUI = Path(__file__).resolve().parent
F1 = AQUI / "filtros" / "f1_detector_contatos.py"
F2 = AQUI / "filtros" / "f2_apito_parada.py"
F3 = AQUI / "filtros" / "f3_arbitragem.py"
AVALIAR = AQUI / "avaliar.py"


def versao():
    """Versao do arquivo VERSION e o commit do git (com '+alteracoes' se ha mudancas nao gravadas)."""
    v = (AQUI / "VERSION").read_text().strip() if (AQUI / "VERSION").exists() else "0.0.0"
    commit, sujo = None, None
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=AQUI, capture_output=True,
                                text=True, check=True).stdout.strip()
        st = subprocess.run(["git", "status", "--porcelain", "--", "."], cwd=AQUI, capture_output=True,
                            text=True, check=True).stdout
        sujo = bool(st.strip())
    except (OSError, subprocess.CalledProcessError):
        pass
    return v, commit, sujo


def duracao(s):
    s = int(round(s))
    return f"{s // 3600}h{s % 3600 // 60:02d}min" if s >= 3600 else f"{s // 60}min{s % 60:02d}s"


def contar_linhas(csv_path, cond=None):
    if not csv_path.exists():
        return None
    with open(csv_path, newline="", encoding="utf-8") as fp:
        return sum(1 for r in csv.DictReader(fp) if cond is None or cond(r))


class Log:
    """Escreve na tela e no pipeline.log ao mesmo tempo."""

    def __init__(self, caminho):
        self.fp = open(caminho, "ab")

    def __call__(self, texto=""):
        b = (texto + "\n").encode()
        sys.stdout.buffer.write(b)
        sys.stdout.flush()
        self.fp.write(b)
        self.fp.flush()

    def rodar(self, cmd, cwd):
        """Roda o comando repassando a saida (inclusive as linhas de progresso com \\r)."""
        p = subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        while True:
            b = os.read(p.stdout.fileno(), 4096)
            if not b:
                break
            sys.stdout.buffer.write(b)
            sys.stdout.flush()
            self.fp.write(b)
        self.fp.flush()
        return p.wait()


def arquivos(pasta):
    out = []
    for f in sorted(pasta.rglob("*")):
        if f.is_file():
            out.append({"arquivo": str(f.relative_to(pasta)), "bytes": f.stat().st_size})
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description="Roda os filtros em ordem, cada um sobre a saida do anterior.")
    p.add_argument("video")
    p.add_argument("--saida", default=str(AQUI / "output"),
                   help="pasta onde cada execucao cria a sua subpasta (padrao: referee/output)")
    p.add_argument("--nome", default=None, help="nome da execucao (padrao: <video>_<data_hora>_v<versao>)")
    p.add_argument("--reusar", default=None,
                   help="execucao anterior (pasta) ou deteccoes.npz: copia e pula a etapa 1")
    p.add_argument("--inicio", default=None, help="trecho do video (s ou mm:ss), etapa 1")
    p.add_argument("--fim", default=None)
    p.add_argument("--device", default=None, help="GPU/CPU da etapa 1 (0, cpu...)")
    p.add_argument("--gabarito", default=None,
                   help="instantes (mm:ss) das faltas, com tipo opcional, para avaliar cada filtro")
    p.add_argument("--tolerancia", type=float, default=5.0)
    p.add_argument("--clipes", action="store_true", help="exporta os clipes dos lances aprovados")
    p.add_argument("--ate", type=int, default=6, help="ultima etapa a rodar (1 a 6)")
    p.add_argument("--f1-detectar", default="", help='opcoes extras da etapa 1, ex.: "--imgsz 1920"')
    p.add_argument("--f1-candidatos", default="", help="opcoes extras da etapa 2")
    p.add_argument("--f2", default="", help='opcoes extras do filtro 2, ex.: "--parada-max 0.7"')
    p.add_argument("--f3", default="", help='opcoes extras do filtro 3, ex.: "--quadros"')
    p.add_argument("--exportar", default="", help="opcoes extras da exportacao de clipes")
    a = p.parse_args(argv)

    video = Path(a.video).resolve()
    if not video.exists():
        sys.exit(f"Video nao encontrado: {video}")
    npz_reuso = None
    if a.reusar:
        r = Path(a.reusar)
        for c in (r, r / "1_contatos" / "deteccoes.npz", r / "deteccoes.npz"):
            if c.is_file():
                npz_reuso = c
                break
        if npz_reuso is None:
            sys.exit(f"Nao achei deteccoes.npz em {r}.")
    if a.gabarito and not Path(a.gabarito).exists():
        sys.exit(f"Gabarito nao encontrado: {a.gabarito}")

    ver, commit, sujo = versao()
    inicio = dt.datetime.now()
    nome = a.nome or f"{video.stem}_{inicio:%Y-%m-%d_%Hh%Mm%Ss}_v{ver}"
    raiz = Path(a.saida) / nome
    if raiz.exists():
        sys.exit(f"A pasta da execucao ja existe: {raiz}")
    d1, d2, d3 = raiz / "1_contatos", raiz / "2_apito_parada", raiz / "3_arbitragem"
    npz = d1 / "deteccoes.npz"
    d1.mkdir(parents=True)
    log = Log(raiz / "pipeline.log")
    gabarito = None
    if a.gabarito:
        gabarito = raiz / ("gabarito" + Path(a.gabarito).suffix)
        shutil.copy2(a.gabarito, gabarito)

    py = [sys.executable, "-u"]
    trecho = (["--inicio", a.inicio] if a.inicio else []) + (["--fim", a.fim] if a.fim else [])
    etapas = [
        (1, "Filtro 1 · deteccao (YOLO, movimento da camera, apitos)",
         py + [str(F1), "detectar", str(video), "--saida", str(d1), *trecho,
               *(["--device", a.device] if a.device else []), *shlex.split(a.f1_detectar)],
         npz_reuso and f"deteccoes reaproveitadas de {npz_reuso}"),
        (2, "Filtro 1 · candidatos (regras de contato)",
         py + [str(F1), "candidatos", str(d1), *shlex.split(a.f1_candidatos)], None),
        (3, "Filtro 2 · apito + parada coletiva",
         py + [str(F2), str(d1), "--deteccoes", str(npz), "--destino", str(d2), "--video", str(video),
               *shlex.split(a.f2)], None),
        (4, "Filtro 3 · arbitro, assistentes e recomeco",
         py + [str(F3), str(d2), "--deteccoes", str(npz), "--destino", str(d3), "--video", str(video),
               *(["--device", a.device] if a.device else []), *shlex.split(a.f3)], None),
        (5, "Clipes dos lances aprovados",
         py + [str(F1), "exportar", str(d3), "--video", str(video), "--score-min", "0",
               *shlex.split(a.exportar)],
         not a.clipes and "sem --clipes"),
        (6, "Avaliacao e anotacao",
         py + [str(AVALIAR), str(raiz), "--anotar", str(d3), "--video", str(video),
               *(["--gabarito", str(gabarito), "--tolerancia", str(a.tolerancia),
                  "--json", str(raiz / "avaliacao.json")] if gabarito else [])], None),
    ]
    sel = [e for e in etapas if e[0] <= a.ate]

    registro = {
        "execucao": nome, "versao": ver, "git_commit": commit, "git_alteracoes_nao_gravadas": sujo,
        "inicio": inicio.isoformat(timespec="seconds"), "fim": None, "situacao": "rodando",
        "video": str(video), "comando": " ".join(shlex.quote(x) for x in [sys.executable, *sys.argv]),
        "opcoes": vars(a), "reuso_deteccoes": str(npz_reuso) if npz_reuso else None,
        "ambiente": {"python": platform.python_version(), "sistema": platform.platform(),
                     "maquina": platform.node()},
        "etapas": [], "resumo": {}, "arquivos": [],
    }

    def salvar_registro():
        registro["arquivos"] = arquivos(raiz)
        (raiz / "execucao.json").write_text(json.dumps(registro, indent=2, ensure_ascii=False), encoding="utf-8")

    log(f"Execucao: {nome}")
    log(f"Versao:   {ver}" + (f" (git {commit}{' + alteracoes nao gravadas' if sujo else ''})" if commit else ""))
    log(f"Inicio:   {inicio:%d/%m/%Y %H:%M:%S}")
    log(f"Video:    {video}")
    log(f"Saida:    {raiz.resolve()}\n")
    salvar_registro()

    t_total = time.time()
    falhou = None
    for k, (num, nome_et, cmd, pular) in enumerate(sel, 1):
        log(f"{'=' * 78}\n[{k}/{len(sel)}] etapa {num}: {nome_et}")
        et = {"etapa": num, "nome": nome_et, "comando": " ".join(shlex.quote(c) for c in cmd[1:]),
              "situacao": None, "segundos": 0.0}
        registro["etapas"].append(et)
        if pular:
            log(f"      pulada: {pular}\n")
            et["situacao"] = "pulada"
            if num == 1:
                shutil.copy2(npz_reuso, npz)
            salvar_registro()
            continue
        if num == 5:
            # a exportacao le as deteccoes da pasta que recebe
            if not (d3 / "deteccoes.npz").exists():
                (d3 / "deteccoes.npz").symlink_to(os.path.relpath(npz, d3))
        log(f"      $ {et['comando']}\n")
        t0 = time.time()
        rc = log.rodar(cmd, AQUI)
        et["segundos"] = round(time.time() - t0, 1)
        if rc != 0:
            et["situacao"] = f"falhou (codigo {rc})"
            log(f"\n[{k}/{len(sel)}] etapa {num} FALHOU (codigo {rc}) depois de {duracao(et['segundos'])}.")
            falhou = rc
            break
        et["situacao"] = "ok"
        restam = len(sel) - k
        log(f"\n[{k}/{len(sel)}] etapa {num} concluida em {duracao(et['segundos'])}"
            + (f" · faltam {restam} etapa(s)" if restam else "") + "\n")
        salvar_registro()

    n1 = contar_linhas(d1 / "candidatos.csv")
    n2 = contar_linhas(d2 / "candidatos.csv")
    ev = contar_linhas(d2 / "eventos.csv")
    ok = contar_linhas(d2 / "eventos.csv", lambda r: r["aprovado"] == "1")
    n3 = contar_linhas(d3 / "candidatos.csv")
    registro["resumo"] = {"candidatos_filtro1": n1, "eventos_filtro2": ev, "eventos_aprovados": ok,
                          "candidatos_filtro2": n2, "lances_filtro3": n3}
    if (raiz / "avaliacao.json").exists():
        registro["resumo"]["avaliacao"] = json.loads((raiz / "avaliacao.json").read_text(encoding="utf-8"))
    fim = dt.datetime.now()
    registro["fim"] = fim.isoformat(timespec="seconds")
    registro["situacao"] = "falhou" if falhou else "concluida"

    log(f"{'=' * 78}\nResumo ({duracao(time.time() - t_total)}, {registro['situacao']})")
    for et in registro["etapas"]:
        tempo = duracao(et["segundos"]) if et["situacao"] == "ok" else ""
        log(f"  etapa {et['etapa']}: {et['situacao']:8s} {tempo:>9s}  {et['nome']}")
    if n1 is not None:
        log(f"\n  filtro 1: {n1} lances")
    if n2 is not None:
        log(f"  filtro 2: {ok} de {ev} eventos aprovados ({n2} lances)")
    if n3 is not None:
        log(f"  filtro 3: {n3} de {n2} lances aprovados")
    for pasta, r in registro["resumo"].get("avaliacao", {}).items():
        log(f"  {pasta}: revocacao {r['achadas']}/{r['faltas']} (acaso {r['acaso']:.0%}), "
            f"precisao {r['precisao']:.1%}, F1 {r['f1']:.2f}")
    log(f"\n  tudo em {raiz.resolve()}")
    salvar_registro()
    return falhou or 0


if __name__ == "__main__":
    sys.exit(main())
