# Lances de falta em vídeo de transmissão

Filtros em cascata: cada filtro lê a saída do anterior e descarta parte dos candidatos.

```
referee/
  pipeline.py                  roda os filtros em ordem e mostra o andamento
  VERSION                      versão do sistema (vai no nome de cada execução)
  filtros/
    f1_detector_contatos.py    filtro 1: contatos entre atletas (YOLO, câmera, apitos), prioriza revocação
    f2_apito_parada.py         filtro 2: confirma o contato pelo apito e pela parada coletiva
    f3_arbitragem.py           filtro 3: árbitro, assistentes (bandeira) e recomeço
  avaliar.py                   avaliação contra o gabarito e material para anotar o gabarito
  requirements.txt
```

## Uso

```bash
pip install -r requirements.txt
python pipeline.py ../original/cam_principal_1t.mp4 --device 0 --clipes
```

O filtro 3 usa o `yolo11m-pose.pt`, baixado sozinho na primeira execução (como o `yolo11m.pt`).

Cada execução cria uma pasta própria em `--saida` (padrão `referee/output/`), com o nome do
vídeo, a data e hora da execução e a versão do sistema (arquivo `VERSION`):

```
output/cam_principal_1t_2026-12-27_15h43m29s_v1.4.0/
  1_contatos/        deteccoes.npz, candidatos.csv                    (filtro 1)
  2_apito_parada/    eventos.csv, candidatos.csv, apitos.csv          (filtro 2)
  3_arbitragem/      eventos.csv, candidatos.csv, clipes/, quadros/,  (filtro 3: os lances finais)
                     anotacao.csv, folhas/                            (para anotar o gabarito)
  avaliacao.json     revocação, precisão e F1 de cada filtro (com --gabarito)
  pipeline.log       tudo o que as etapas escreveram na tela
  execucao.json      versão, commit do git (e se havia alterações não gravadas), início e fim,
                     comando, opções, situação e tempo de cada etapa, resumo e lista de arquivos
  gabarito.*         cópia do gabarito usado (com --gabarito)
```

| etapa | filtro | entrada → saída |
|---|---|---|
| 1 | filtro 1 · detecção (GPU, a demorada) | vídeo → `1_contatos/deteccoes.npz` |
| 2 | filtro 1 · candidatos | `deteccoes.npz` → `1_contatos/candidatos.csv` |
| 3 | filtro 2 · apito + parada coletiva | `1_contatos/` → `2_apito_parada/{eventos,candidatos,apitos}.csv` |
| 4 | filtro 3 · árbitro, assistentes e recomeço | `2_apito_parada/` → `3_arbitragem/{eventos,candidatos}.csv` |
| 5 | clipes (só com `--clipes`) | `3_arbitragem/` → `3_arbitragem/clipes/` |
| 6 | avaliação e anotação | `3_arbitragem/anotacao.csv` e `folhas/`; com `--gabarito`, `avaliacao.json` |

O pipeline mostra `[k/n] etapa ...`, o comando de cada etapa, a saída dela e o tempo gasto, e no
fim um resumo com quantos candidatos sobraram em cada filtro. Se uma etapa falha, ele para; o
`execucao.json` registra a falha.

- `--reusar PASTA_OU_NPZ` copia o `deteccoes.npz` de uma execução anterior e pula a etapa 1. Serve
  para recalibrar os filtros sem a GPU, e a pasta nova continua completa.
- `--ate N` para depois da etapa N.
- `--inicio`/`--fim` limitam o trecho do vídeo, `--device` escolhe a GPU e `--nome` troca o nome
  da pasta.
- Opções extras de cada filtro: `--f1-detectar`, `--f1-candidatos`, `--f2`, `--f3` e `--exportar`.
  Quando o valor começa com `--`, use `=`: `--f3=--quadros` ou `--f2="--parada-max 0.7"`.
- `--gabarito faltas.csv` avalia cada filtro (ver "Gabarito e avaliação").
- Ao mudar os filtros, suba a versão em `VERSION`.

## Filtro 1: junção dos lances próximos

Última etapa de `candidatos`: os candidatos com score ≥ `--juntar-score-min` (0,6) que estão a até
`--juntar` (5) s um do outro viram um lance só. A junção se repete até nenhum lance ficar a 5 s ou
menos de outro, medindo do fim de um ao início do outro. Cada lance tem `inicio_s`, `fim_s` e
`candidatos` (quantos juntou) e `instantes` (os instantes dos candidatos de contato juntados). O instante, a caixa e as trilhas vêm do candidato de maior score,
o score é o maior do grupo e cada sinal fica com a maior força. Os clipes cobrem o lance inteiro,
mais a margem.

Juntar também os candidatos fracos não serve: no `cam_principal_1t`, com score ≥ 0 o tempo
inteiro vira 4 lances que cobrem 99% do jogo. Com ≥ 0,6 são 141 lances (mediana de 6 s, máximo de 71 s).

## Filtro 2: apito + parada coletiva

Agrupa os lances do filtro 1 com score ≥ 0,6 em eventos (a menos de 2 s um do outro). Cada evento
é dividido em **trechos**: os instantes dos candidatos que o filtro 1 juntou, agrupados a até 2 s
(`--agrupar`). O evento é aprovado se **qualquer** trecho tiver:

1. **apito** entre 2 s antes e 12 s depois. Valem os apitos do filtro 1 mais os achados pelo
   próprio filtro 2 no áudio (tom estreito e de frequência fixa na faixa do apito do jogo);
2. **parada coletiva:** a velocidade mediana dos atletas nos 2–8 s depois do trecho fica abaixo
   de 0,8 vez a dos 4 s antes dele (`--parada-max`). A velocidade é medida em alturas de caixa por
   segundo, descontando o movimento da câmera. Sem atletas suficientes para medir (corte de
   câmera), o evento passa, a menos que se use `--exigir-medida`.

Assim juntar candidatos só aumenta o lance: tudo o que seria aprovado sem a junção continua
dentro de um lance aprovado. Medir a apito e a parada no lance inteiro (v1.1.0) ou a parada a
partir do apito (v1.2.0) perdia a falta dos 8'.

`eventos.csv` traz todos os eventos com o trecho que decidiu (`trecho_inicio_s`, `trecho_fim_s`),
os sinais medidos e o motivo de cada reprovação.

**Qualidade do apito.** Cada apito é **forte** se há, a até 1 s, um tom plano na faixa do apito do
jogo com proeminência ≥ 20 dB (`--apito-forte-db`), e **fraco** se só o detector do filtro 1 o
achou ou o tom é torto. Na janela do trecho vale o 1º apito forte (senão o 1º). O apito fraco não
reprova aqui: o filtro 3 pede uma confirmação visual. `apitos.csv` traz a proeminência, a duração,
a oscilação e a qualidade de cada apito.

**Intervalo da decisão.** Nos lances aprovados, `inicio_s`/`fim_s` do `candidatos.csv` passam a ser
o intervalo da decisão: do trecho que decidiu até o apito. O lance inteiro do filtro 1 fica em
`lance_inicio_s`/`lance_fim_s`. Os clipes, o filtro 3 e a avaliação usam esse intervalo, mais curto,
e o acaso cai de cerca de 30% para cerca de 20% sem perder falta.

## Filtro 3: árbitro, assistentes e recomeço

Olha o vídeo de 5 s antes a 10 s depois do apito de cada lance aprovado pelo filtro 2:

1. **Árbitros:** camisa amarelo-limão com calção escuro (`--cor-camisa`, `--calcao-vmax`; o
   goleiro amarelo tem calcão amarelo e fica de fora). O **assistente** é o árbitro que fica na borda
   dos atletas da mesma faixa da imagem, porque corre na linha lateral. O outro é o **central**.
2. **Pose** (`yolo11m-pose`) de cada um: braço **erguido** (bandeira do assistente, braço do
   central) e braço **apontando** (estendido na horizontal). O recorte inclui bem acima da cabeça,
   porque a caixa do YOLO não pega o braço erguido.
3. **Recomeço:** quanto tempo a bola fica parada depois do apito (descontando a câmera) e a que
   distância do ponto do contato. No tiro livre, a bola é posta onde houve a falta.
4. Distância do central ao ponto do contato no apito e a menor depois. Esse sinal fica só
   registrado.

Decisão:

- **Assistente sinalizou:** bandeira erguida perto do apito (5 s antes a 3 s depois) **e** central de
  braço erguido depois. Lance reprovado: é impedimento ou saída de bola sinalizada. Nos dois casos
  que reprovou no 2º tempo, eram uma saída pela lateral (34:37) e uma pela linha de fundo (25:26).
  Desligue com `--sem-assistente`.
- **Apito fraco:** o lance só passa com confirmação visual: bola parada ≥ 1,5 s a até 4 alturas de
  caixa do contato (tiro livre), ou o central apontando. Desligue com `--sem-apito-fraco`.
- Os demais lances passam, e também os lances sem árbitro visível: na dúvida, o filtro não reprova.

`eventos.csv` traz todos os sinais e o motivo de cada reprovação. `--quadros` grava um quadro
anotado por lance (árbitros, pontos da pose e bola), útil para conferir a identificação.

O que foi medido e **não** entrou na decisão, porque nas 10 faltas não separou falta de outros lances:

- **Bola parada na borda dos atletas:** sem a geometria do campo, a borda da imagem não é a linha.
  Na falta dos 8' do 2º tempo, a bola estava no meio do campo, mas abaixo de todos os atletas na
  imagem.
- **Distância da bola parada ao contato:** usada só como confirmação do apito fraco.
- **Deslocamento do central até o contato:** quase nunca é medido nas faltas.

O assistente distante (~30 px) nem sempre é detectado pelo YOLO. No impedimento das 46:40 do 2º
tempo, a bandeira foi vista por 0,3 s e o lance passou.

## Gabarito e avaliação

`avaliar.py` avalia cada pasta de filtro: revocação, precisão, F1 e acaso (a revocação que
instantes sorteados teriam). Um lance acerta uma falta se ela está no intervalo dele, com
`--tolerancia` s de folga.

O gabarito tem um lance por linha, `instante [tipo]` (instante em s ou mm:ss; tipo padrão `falta`),
ou é um CSV com colunas `tempo` e `tipo`. Com outros tipos (impedimento, lateral, escanteio,
tiro_de_meta, gol...), a avaliação também diz a que correspondem os lances que não são falta. Um
gabarito só com minutos (`8 Falta Flamengo`) é recusado: com os lances do filtro 1 cobrindo boa
parte do jogo, o minuto não basta para medir.

**Anotar o gabarito completo.** A etapa 6 grava `3_arbitragem/anotacao.csv` com todos os apitos do
jogo, o lance final que cobre cada um e o clipe. Grava também `folhas/<mm>m<ss>.jpg`, com seis
quadros de 3 s antes a 9 s depois de cada apito. Toda falta é apitada, então basta preencher a
coluna `tipo` de cada apito. Uma falta que não estiver na lista entra numa linha nova, com `tempo`
e `tipo`. O próprio `anotacao.csv` preenchido serve de gabarito; linhas sem tipo ficam de fora:

```bash
python avaliar.py output/<execucao> --gabarito output/<execucao>/3_arbitragem/anotacao.csv
```

## Resultados

`cam_principal`, 5 faltas por tempo. Os instantes de referência são o apito mais próximo de cada
minuto do gabarito. Tolerância de ±5 s.

| v1.4.0 | 1º tempo: lances | revocação | acaso | precisão | F1 | 2º tempo: lances | revocação | acaso | precisão | F1 |
|---|---|---|---|---|---|---|---|---|---|---|
| filtro 1 | 141 | 5/5 | 93% | 4,3% | 0,08 | 151 | 5/5 | 95% | 3,3% | 0,06 |
| filtro 2 | 27 | 5/5 | 19% | 18,5% | 0,31 | 33 | 5/5 | 20% | 15,2% | 0,26 |
| filtro 3 | 18 | 5/5 | 12% | 27,8% | 0,43 | 24 | 5/5 | 14% | 20,8% | 0,34 |

Histórico no 1º tempo:

| | lances | revocação | acaso | precisão |
|---|---|---|---|---|
| filtro 1 sem junção (score ≥ 0,6) | 433 | 5/5 | 94% | 2,3% |
| filtro 2 sem junção (v1.0.0) | 41 | 5/5 | 16% | 14,6% |
| filtro 2 por trecho (v1.3.0) | 27 | 5/5 | 30% | 18,5% |

Cuidados ao ler esses números:

- Os limiares foram escolhidos nessas mesmas 10 faltas. Valide em outro jogo antes de apertá-los.
- A precisão conta só as faltas do gabarito. Faltas não anotadas, impedimentos e outras paradas
  apitadas contam como erro. O gabarito tem 5 faltas por tempo, e um tempo costuma ter 10 a 15.
- Os instantes de referência são aproximados. A referência dos 3' do 2º tempo (03:50) mostra um
  lance na boca do gol, não uma cobrança de falta. Com o gabarito completo e em mm:ss (ver acima),
  esses números ficam confiáveis.
