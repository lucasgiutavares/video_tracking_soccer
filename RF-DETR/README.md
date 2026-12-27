# Detecção de objetos em futebol — RF-DETR SoccerNet

Detecta **bola, jogadores, árbitros e goleiros** em vídeos usando o modelo
[julianzu9612/RFDETR-Soccernet](https://huggingface.co/julianzu9612/RFDETR-Soccernet)
(RF-DETR-Large, licença Apache-2.0).

## Instalação

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Os pesos (~1,4 GB) são baixados do Hugging Face na primeira execução e ficam em cache.
Se preferir, baixe o `.pth` manualmente e passe `--weights caminho/do/arquivo.pth`.
Também é necessário ter o `ffmpeg` instalado para gerar o vídeo em H.264; sem ele, o script grava com o OpenCV (mp4v).

## Uso

```bash
# vídeo inteiro, todos os quadros
python detect_soccer.py teste_corte23.mp4

# teste rápido: 1 a cada 5 quadros, primeiros 10 s
python detect_soccer.py teste_corte23.mp4 --frame-skip 5 --end 10

# 4K com câmera aberta: blocos 2x2 para achar jogadores pequenos (a bola já tem o recorte extra)
python detect_soccer.py teste_corte23.mp4 --tiles 2 --class-threshold player=0.6
```

Em GPU o detector roda em fp16 por padrão (~30% mais rápido, mesmas detecções; `--precision fp32`
volta ao anterior). `--optimize` ainda compila o modelo (ganho pequeno, demora para iniciar). A
leitura do vídeo roda numa thread e, com `--pitch`, o modelo do campo roda em paralelo com o
detector (`--no-parallel` desliga).

## Bola

Só existe uma bola em jogo, então ela é seguida entre os quadros (`BallTracker`, Kalman de
velocidade constante em px) em vez de escolhida quadro a quadro pela maior confiança:

1. **Janela da previsão:** vence a candidata perto da posição prevista. Ali basta confiança
   `--ball-low-conf` (0,1), porque a bola costuma estar lá com confiança baixa. Colada às pernas
   de um jogador (oclusão no pé), vale o meio-termo; isolada, o limiar da classe `ball`.
2. **Bola reserva / fora de jogo:** a mais de 1 m fora das linhas, a bola precisa do limiar da classe
   mesmo na janela (não se sustenta com detecções fracas) e, fora dela, limiar + 0,15.
3. **Troca de bola:** uma candidata forte fora da janela reinicia o track se for muito confiante,
   ou se repetir no quadro seguinte quando o track está fraco (sem detecção forte há 0,5 s) ou
   ela é bem mais confiante (+0,15) que a da janela.
4. **Tamanho:** o diâmetro esperado sai da altura dos atletas na mesma faixa da imagem
   (bola ≈ 0,12 × atleta); candidatas 3× maiores ou menores são descartadas.
5. **Previsão:** sem detecção, a posição é prevista por até `--ball-max-pred` s (0,5).
   No vídeo, a bola prevista é o triângulo vazado; no CSV, `ball_state = prevista` e confiança 0.
6. **Recorte extra:** quando a bola não é achada com confiança perto da previsão, o detector roda
   de novo num recorte de `--ball-roi` px (640) em volta dela, ou dos pés de quem estava com a
   bola. Em 4K o modelo reduz o quadro para 560 px e a bola some; o recorte a vê em resolução
   cheia. Custa uma inferência a mais (~15 ms), só nesses quadros.
7. **Posição no campo:** a bola é projetada pela base da caixa (ponto de contato) e, no pé de quem
   está com ela, passa a ser a posição dos pés dele. Bola no alto (aproximado: longe dos atletas,
   com trajetória em parábola compatível com a gravidade) sai com `ball_aerial = 1` e não entra
   nas métricas de pressão, zona e linhas de passe.

No `teste_corte23`: bola em 685 de 694 quadros (639 detectada, 46 prevista), contra 531 antes.
Onde a escolha antiga tinha uma bola forte (≥ 0,6) dentro do campo, a nova é a mesma em 97% dos
casos. As diferenças estão sobretudo nos quadros em que a antiga pulava para bolas reservas ao lado
do campo. `--no-ball-tracker` volta ao comportamento antigo (com `--single-ball`).

| opção | efeito |
|---|---|
| `--ball-low-conf 0.1` | confiança mínima de uma bola perto da posição prevista |
| `--ball-max-pred 0.5` | segundos de previsão sem detecção |
| `--ball-roi 640` | lado (px do quadro original) do recorte extra; 0 desliga |
| `--no-ball-tracker` | sem rastreamento (use `--single-ball` para manter uma bola por quadro) |

Saídas em `./saida/` (mude com `-o`):

| arquivo | conteúdo |
|---|---|
| `<nome>_annotated.mp4` | vídeo com caixas (bola marcada com triângulo), 1920 px de largura por padrão |
| `<nome>_detections.csv` | `frame, timestamp, class_id, class_name, confidence, x1, y1, x2, y2, width, height, center_x, center_y, area, team, ..., track_id, ball_state, ball_aerial, jersey_L, jersey_a, jersey_b` (coordenadas no quadro original; `jersey_*` = cor Lab do tronco a cada `--jersey-every` s (0,5), usada pelo `referee_report.py`; `team` = A/B para jogadores e goleiros; `ball_state` = detectada/prevista) |
| `<nome>_possession.csv` | por quadro analisado: `frame, timestamp, ball_detected, team_near_ball, possession_team, seconds_A, seconds_B, pct_A, pct_B` |

## Posse de bola

Segue a ideia do `analyze_ball_possession(df, distance_threshold=100)` do model card:
o jogador mais próximo da bola, até `--possession-distance` px, tem a posse.

1. **Equipes:** o modelo não distingue equipes. Antes do processamento, o script amostra
   `--team-calib-frames` quadros, extrai a cor do tronco de cada jogador (descartando grama) e
   separa as cores em 2 grupos (k-means). Equipe A = camisa mais clara. Árbitros ficam de fora.
   A equipe é votada por `track_id` (cada atleta é seguido pela caixa na imagem, com a posição dos
   pés prevista pela velocidade na imagem, que absorve também o giro da câmera, e associação ótima
   pelo método húngaro; em 1 min do `cam_principal_1t` a 10 q/s, 21% menos tracks e duração
   mediana de 1,2 s para 2,3 s em relação à associação gulosa sem movimento): média
   exponencial da margem de cor, que só troca de lado com folga. Um quadro com sombra ou oclusão
   não troca mais a equipe do jogador (no `teste_corte23`, de 74 trocas dentro de um track para 2).
   Goleiros: maioria dos votos do track. O voto de cada quadro é o lado da imagem onde estão os
   jogadores de cada equipe e, com `--pitch` e o sentido de ataque confirmado, o gol junto ao qual
   ele está (peso 3).
2. **Posse:** o jogador com a bola é o mais próximo dela. Com `--pitch` a distância é em metros,
   entre a bola e os pés (`--possession-distance-m`, 2 m); sem campo, em px até a caixa. Há
   histerese: quem está com a bola só a perde a 1,5× essa distância, o que evita alternar entre
   dois jogadores colados. A posse fica com a última equipe que teve a bola e só troca quando o
   modelo vê a outra equipe com ela por pelo menos `--possession-min-seconds` segundos seguidos
   (padrão 3).
   Enquanto a bola não é identificada (ou está longe de todos), a posse continua com a última
   equipe e a contagem da troca fica pausada. A contagem só zera quando a equipe com a posse
   volta a ser vista com a bola. O tempo antes da primeira posse não é contado.
3. **Vídeo:** caixas na cor de cada equipe, elipse vermelha no jogador com a bola e um painel no
   canto inferior esquerdo com o tempo (mm:ss), a % de cada equipe e uma barra proporcional.

| opção | efeito |
|---|---|
| `--possession-distance 100` | sem `--pitch`: distância máx. bola–caixa do jogador, em px de um quadro 1080p (escala com a resolução) |
| `--possession-distance-m 2` | com `--pitch`: distância máx. bola–pés (m); quem já tem a bola a perde só a 1,5× isso |
| `--possession-min-seconds 3` | segundos seguidos com a outra equipe para a posse trocar |
| `--team-calib-frames 10` | quadros extras analisados para aprender as cores |
| `--no-possession` | desativa equipes e posse |

A posse depende de achar a bola: veja a seção **Bola** acima.

## Campo e homografia (`--pitch`)

Usa o modelo de pontos-chave do campo [Soccana](https://huggingface.co/Adit-jain/Soccana_Keypoint)
(YOLO11n-pose treinado no SoccerNet-Calibration). Ele encontra até 29 pontos de referência:
cantos, áreas grande e pequena, vértice da meia-lua, linha do meio e círculo central. Com pelo
menos 4 pontos confiáveis e não alinhados, o script calcula a homografia que leva cada pixel para
metros num campo FIFA padrão de 105 × 68 m. Os pesos são baixados do Hugging Face na primeira execução.

A cada quadro analisado a homografia é estimada assim:

1. **Previsão pelo movimento da câmera:** fluxo óptico fora das caixas dos atletas estima como a
   imagem mudou desde o quadro anterior, e a homografia anterior é levada para o quadro atual.
2. **Observação:** ajuste nos pontos-chave (RANSAC + DLT ponderado pela confiança; tangentes do
   círculo e vértice da meia-lua pesam menos). Pontos colados na borda da imagem são descartados,
   porque o modelo prende ali, com confiança alta, pontos que estão fora do quadro.
3. **Validação:** a observação é descartada se o erro de reprojeção passar de `--pitch-max-reproj`,
   se for fisicamente impossível (horizonte dentro do gramado, imagem espelhada, área visível
   absurda, fora do campo) ou se diferir da previsão mais que `--pitch-max-jump` metros.
   Só o círculo central (linha do meio + um lado do círculo) deixa a homografia indeterminada
   e também é descartado (`pontos alinhados`).
4. **Fusão:** observação e previsão são combinadas (`--pitch-smooth`). Sem observação completa,
   os poucos pontos visíveis corrigem a previsão por translação/similaridade na imagem
   (`partial`); sem nenhum ponto, segue só o fluxo (`flow`), por até `--pitch-flow-max-age` s.

Para conferir, `--pitch-show-keypoints` desenha no vídeo as linhas do campo projetadas pela
homografia: verde = observada, ciano = corrigida por poucos pontos, amarelo = só fluxo,
vermelho = homografia antiga mantida.

```bash
pip install ultralytics
python detect_soccer.py teste_corte23.mp4 --pitch --pitch-show-keypoints

# pesos já baixados
python detect_soccer.py teste_corte23.mp4 --pitch --pitch-weights best.pt
```

Saídas com `--pitch`:

- `pitch_x, pitch_y` no `<nome>_detections.csv`: posição em metros no campo. Para pessoas é o ponto
  dos pés; para a bola, a base da caixa (ou os pés de quem está com ela). Uma bola no alto cai no
  gramado atrás dela (`ball_aerial = 1` quando detectado).
- Filtro de velocidade (jogadores, goleiros e árbitros): cada atleta é seguido de um quadro ao
  outro pela caixa na imagem (`track_id`, que existe mesmo sem `--pitch`). Se a posição pular mais rápido que `--max-speed`
  (11 m/s) em relação à última posição válida, ela é removida e substituída pela interpolação
  linear até a próxima posição válida (`pitch_flag = interpolado`). Se nenhuma posição válida
  chegar em `--max-gap` segundos, fica vazia (`pitch_flag = removido`). `pitch_x_raw, pitch_y_raw`
  guardam o valor original da homografia. O minimapa usa as posições já filtradas, por isso o
  vídeo e o CSV são gravados com um atraso de até `--max-gap` segundos.
- `<nome>_pitch.csv`: por quadro analisado, `frame, timestamp, keypoints, homography, fresh, source,
  inliers, reproj_m, jump_m, rejected, h11..h33`. `homography = 1` quando há homografia válida,
  `fresh = 1` quando a observação do quadro foi aceita, `source` diz a origem (`obs`, `fused`,
  `partial`, `flow`, `hold`, `none`) e `rejected` o motivo da rejeição da observação.
- Painel **POSICIONAMENTO** no canto inferior direito do vídeo: vista de cima do campo com a
  posição dos atletas. Jogadores são círculos na cor da equipe, goleiros são quadrados, árbitros
  são círculos pretos e a bola é amarela. O jogador com a bola tem contorno vermelho. Uma legenda
  fica abaixo do campo. Quando o campo não é identificado no quadro, o painel avisa. Posições
  corrigidas pelo filtro de velocidade (interpoladas) têm um halo branco, indicado como
  "Corrigido" à direita do título; posições removidas não aparecem.

| opção | efeito |
|---|---|
| `--pitch` | ativa a detecção do campo e a homografia |
| `--pitch-weights arq.pt` | pesos locais do modelo de campo (padrão: baixa do Hugging Face) |
| `--pitch-imgsz 640` | resolução de entrada do modelo de campo (a do treino) |
| `--pitch-kp-conf 0.5` | confiança mínima de cada ponto do campo |
| `--pitch-max-age 0.5` | segundos que a última homografia vale quando faltam pontos e o fluxo óptico falha |
| `--pitch-ransac-thr 2.0` | tolerância do RANSAC dos pontos do campo (m) |
| `--pitch-max-reproj 2.0` | erro médio de reprojeção máx. dos pontos usados (m) |
| `--pitch-max-jump 3.0` | diferença máx. (m) entre a homografia observada e a prevista pelo fluxo |
| `--pitch-smooth 0.5` | peso da previsão na fusão (0 = só observação; maior = mais estável, reage mais devagar) |
| `--pitch-flow-max-age 10` | segundos sem observação completa seguindo só fluxo/correções parciais |
| `--pitch-kp-every 1` | roda o modelo de pontos 1 a cada N quadros; nos demais segue o fluxo. Mais rápido, mas no `teste_corte23` com N = 2 a posição dos atletas difere em até 9,8 m (p99) da obtida com N = 1, nas viradas rápidas da câmera |
| `--no-pitch-flow` | desativa o fluxo óptico (volta a depender só dos pontos de cada quadro) |
| `--pitch-show-keypoints` | desenha os pontos detectados no vídeo, para conferir o modelo |
| `--no-radar` | não desenha o minimapa |
| `--max-speed 11` | velocidade máx. de um atleta (m/s); acima disso a posição é interpolada (0 desativa) |
| `--max-gap 1.0` | segundos máx. esperando a próxima posição válida para interpolar |
| `--track-match-dist 1.0` | distância máx. dos pés entre quadros analisados, em alturas de caixa, para ser o mesmo atleta |

Limitações: o campo de referência tem tamanho fixo, então as distâncias são aproximadas em campos
de outro tamanho. Em movimentos rápidos da câmera com só 2–3 pontos visíveis, a perspectiva longe
desses pontos pode ficar imprecisa por alguns segundos. Cortes de câmera (replays, planos fechados)
não são detectados explicitamente; a validação de salto costuma rejeitar a homografia antiga.

## Métricas de deslocamento e coletivas (com `--pitch` e posse ativa)

A cada quadro analisado, assim que as posições no campo ficam definitivas (depois do filtro de
velocidade), o script calcula métricas por jogador e por equipe usando só aquele quadro e o
passado (filtros causais e janelas deslizantes com somas incrementais). O cálculo roda em tempo
real: cerca de 2,5 ms por quadro.

**Limite importante:** com a câmera de transmissão só parte dos atletas aparece. As métricas
descrevem os jogadores **visíveis** (`A_n`, `B_n`) e a parte **visível** do campo
(`campo_visivel_m2`, calculada pela homografia).

Saídas:

- `<nome>_team_metrics.csv`: uma linha por quadro analisado, com os valores **suavizados** (os mesmos
  do painel; ver *Estabilidade* abaixo). Colunas `A_*` e `B_*` são de cada equipe; as demais são da
  interação entre as equipes.
- `<nome>_team_metrics_raw.csv`: as mesmas colunas, sem suavização. As médias do resumo usam estes
  valores.
- `<nome>_team_events.csv`: eventos (`frame, timestamp, evento, equipe, valor, detalhe`).
- `<nome>_player_metrics.csv`: uma linha por jogador por quadro (deslocamento acumulado até ali).
- `<nome>_player_summary.csv`: totais de cada track ao fim do vídeo.
- `<nome>_team_summary.csv`: totais de cada equipe (distâncias, passes, PPDA, posse por zona...).
- Painel **METRICAS COLETIVAS** acima do painel de posse e, no minimapa, a área ocupada por
  cada equipe (hull) e a linha de impedimento (tracejada).
- Resumo com as médias no terminal.

| grupo | colunas | como é calculado |
|---|---|---|
| forma | `centroide_x/y`, `comprimento`, `largura`, `area_hull`, `stretch_index` | jogadores de linha (sem goleiro) estáveis e os que saíram do quadro há pouco (ver *Estabilidade*): extensão em x/y, área do fecho convexo, distância média ao centroide; só com ≥ `--shape-min-players` (4) |
| bloco | `altura_linha_def` | distância do próprio gol ao último jogador de linha; só sai quando o campo entre ele e o gol está visível (senão pode haver defensores fora do quadro) |
| linhas | `linhas`, `formacao_janela`, `dist_def_meio`, `dist_meio_ata` | k-means 1D na profundidade (com ≥ 6 jogadores de linha visíveis); `formacao_janela` = a mais frequente nos últimos `--team-window` s |
| movimento | `vel_progressao`, `vel_media`, `polarizacao` | média das velocidades dos jogadores (por `track_id`, não pela derivada do centroide); progressão positiva = rumo ao gol adversário; polarização 0–1 = quanto os jogadores correm na mesma direção |
| sincronia | `sinc_vx_A_B`, `A/B_sinc_vx_bola` | correlação da velocidade em x (A × B e equipe × bola) na janela |
| espaço | `voronoi_pct`, `pitch_control_pct`, `voronoi_regiao_bola_pct`, `pitch_control_regiao_bola_pct`, `dist_adv_mais_prox`, `dist_centroides` | Voronoi numa grade de 1 m; pitch control por tempo de chegada (reação 0,7 s, 5 m/s, logística; na linha de Spearman 2017) a cada `--pc-every` s em grade de `--pc-step` m, com rampa linear entre um cálculo e outro; ambos só na parte visível. As versões `_regiao_bola` usam só um quadrado de 30 × 30 m em volta da bola, que varia menos com o enquadramento |
| ameaça | `controle_ponderado_ameaca`, `ameaca_bola`, `pitch_control_bola_posse` | controle do campo ponderado pela ameaça de cada ponto. Sem `--xt-grid`, a ameaça é um **proxy** (ângulo de visão do gol), não xT/EPV treinado |
| bola | `pressao_adv_5m`, `pressao_dist_adv`, `sup_local_bola`, `linhas_passe`, `linhas_passe_progressivas` | em torno da bola, para a equipe com a posse: adversários a 5 m, superioridade a 10 m, companheiros sem adversário no corredor do passe (2 m, alargando com a distância) |
| zonas | `sup_terco_*`, `sup_corredor*` | A − B por terço (x: esq/meio/dir) e corredor (y) |
| impedimento | `linha_impedimento_def_X_x`, `impedidos_contra_X` | penúltimo defensor (ou último jogador de linha, se o goleiro não aparece), limitado pela bola e pelo meio-campo; só com o campo atrás da linha visível |
| transição | `X_pressing_pos_perda` e eventos | após cada troca de posse do painel: jogadores de quem perdeu a 10 m da bola nos 5 s seguintes, velocidade de aproximação, se recuperou em 10 s, e progressão de quem ganhou |
| deslocamento | `dist_m_min`, `potencia_met_media`, `pct_alta_int_60s`, `indice_fadiga`, `dist_acum`, `dist_com_posse`, `dist_sem_posse`, `dist_conducao`, `sprints_acum`, `acel_intensas_acum`, `vel_lateral`, `sinc_jogadores`, `jog_rumo_bola` | somas dos jogadores visíveis (ver abaixo). Ritmo = velocidade média × 60; fadiga = alta intensidade por jogador-minuto nos últimos 5 min ÷ média do jogo (só depois de 5 min; < 1 = caindo); `vel_lateral` = basculação; `jog_rumo_bola` = jogadores a ≤ 15 m indo para a bola a ≥ 2 m/s |
| passes | `passes`, `passes_certos_pct`, `passes_progressivos`, `perdas`, `recuperacoes`, `ppda` | acumulados. Progressivo = avança ≥ 10 m rumo ao gol; certos = passes ÷ (passes + perdas); PPDA = passes do adversário no próprio 60% ÷ recuperações da equipe nessa área |
| bloco | `desalinhamento_def` | desvio-padrão da profundidade da linha de defesa (k-means acima) |
| bola | `zona_bola`, `pressao_vel_aproximacao` | zona da grade 6×3 (x1..x6, y1..y3); velocidade média com que os adversários a 5 m chegam na bola |
| qualidade | `correcao_comum_m` | deslocamento comum (erro da homografia) que está sendo descontado das posições do Kalman |
| eventos | `passe`, `perda_de_bola`, `recuperacao`, `troca_posse`, `pressao_pos_perda`, `transicao`, `sprint`, `aceleracao`, `desaceleracao`, `corrida_profundidade`, `contra_ataque`, `linha_desalinhada`, `superioridade_local`, `impedimento_no_passe` | ver abaixo |

### Deslocamento por jogador

Cada `track_id` passa por um filtro de Kalman de velocidade constante, que suaviza o tremor da
homografia antes de derivar. O ruído de medida é `--kin-sigma-pos` (0,5 m, coerente com o resíduo
medido no `teste_corte23`, RMS de 0,25 m) e é maior quando a homografia é `partial`/`flow`
(×2) ou a posição foi interpolada (×3). Três proteções contra erro de posição:

- medidas a mais de 3σ do previsto pesam menos (o degrau vira várias correções pequenas);
- se a mediana do desvio de ≥ 4 jogadores passar de 1 m num único quadro (impossível para
  atletas reais ao mesmo tempo), ela é tratada como erro da homografia e descontada de todos;
- saltos de mais de 5 m e acima de 12 m/s encerram o track (troca de identidade), assim como
  0,3 s seguidos com a medida fora dos 3σ (a posição mudou de verdade e o filtro recomeça nela);
  degraus menores ficam com a correção suave do primeiro item. Velocidades > 38 km/h ou
  acelerações > 9 m/s² não contam.

Colunas de `<nome>_player_metrics.csv` (e totais no resumo):

| coluna | definição |
|---|---|
| `x, y, vx, vy, vel_kmh, acel` | estado filtrado; aceleração = inclinação da velocidade escalar em 0,5 s |
| `dist`, `dist_andando/trote/corrida/alta_int/sprint` | distância (deslocamentos abaixo de 0,2 m/s não contam) por faixa: < 7, 7–14, 14–20, 20–25, > 25 km/h |
| `vel_max_kmh`, `sprints` | sprint = > 25 km/h por ≥ 1 s (termina abaixo de 22,5 km/h); evento com distância, vmax e direção (rumo ao gol adversário, ao próprio gol ou lateral) |
| `acel_2/3`, `desacel_2/3` | acelerações/desacelerações acima de 2 e 3 m/s² por ≥ 0,5 s; as de 3 m/s² viram eventos |
| `mud_direcao` | mudança de direção > 45° em até 0,5 s correndo a > 2 m/s |
| `carga` | Σ \|aceleração\| × dt (Player Load estimado por vídeo) |
| `pot_met`, `energia` | potência metabólica (W/kg) e energia (J/kg) pelo modelo de di Prampero/Osgnach (2010), com o custo da grama (1,29) |
| `dist_m_min`, `alta_int_m_min_5min`, `indice_fadiga` | ritmo do track; alta intensidade nos últimos 5 min; fadiga = esse ritmo ÷ a média do track (só após 5 min) |
| `vel_rumo_bola`, `dist_bola`, `espaco_livre` | componente da velocidade rumo à bola; distância à bola; distância ao adversário mais próximo |
| `sinc_equipe` | correlação (10 s) da velocidade em x do jogador com a da equipe |
| `com_bola`, `dist_conducao` | se é o dono da bola; metros conduzindo |

**Limites:** as métricas por jogador são por *track*, isto é, um trecho contínuo em que o atleta
foi seguido. Quando ele sai do quadro e volta, vira outro track (`segmento`), porque falta
reidentificação (aparência ou número da camisa). As distâncias contam só o tempo visível. Os
valores absolutos dependem da qualidade da homografia: no `teste_corte23` (um contra-ataque) o
ritmo médio dos jogadores visíveis sai em ~175 m/min e o p99 da velocidade em ~31 km/h. Antes de
usar os números para comparar atletas, valide contra GPS ou outra referência.

### Estabilidade das métricas em tempo real

As métricas coletivas são calculadas com o que é visível em cada quadro, então variavam muito de
um quadro para o outro. O que o script faz para estabilizá-las, sem olhar o futuro:

1. **Posição filtrada:** todas as métricas usam a posição do Kalman de cada jogador (já sem o erro
   comum da homografia), não a saída crua da homografia.
2. **Quem conta na forma:** só tracks estáveis (vistos há ≥ 0,3 s e em ≥ 60% dos quadros do último
   0,5 s; saem abaixo de 30%). Uma detecção que pisca, como um reserva na lateral ou um falso
   positivo, não mexe no bloco.
3. **Quem acabou de sair do quadro:** continua por até `--shape-persist` s (1) na posição prevista
   pelo Kalman, com peso no centroide que decai. Sem isso, a forma saltava sempre que alguém saía
   da imagem.
4. **Margem da lateral com histerese:** um atleta entra nas métricas a até 1 m fora das linhas e só
   sai além de 3 m.
5. **Histerese nas métricas discretas:** um jogador só muda de terço/corredor (`sup_terco_*`,
   `sup_corredor*`) depois de passar 1 m da fronteira; a bola só muda de `zona_bola` depois de
   entrar 1 m na nova; um adversário entra na pressão a 5 m e sai a 6 m (superioridade local:
   10/11 m).
6. **Suavização (CSV principal e painel):** média exponencial causal com constante de tempo por
   tipo de métrica: forma e bloco 1,5 s; espaço e ritmo 1 s; velocidades e pressão 0,4 s. A
   constante cresce com a qualidade da homografia (√2× com só fluxo ou pontos parciais). Lacunas
   mantêm o último valor por até 1 s. Com a homografia só mantida (`hold`), as métricas de área
   ficam congeladas. Contagens e rótulos (`linhas`, `pressao_adv_5m`, `sup_*`, `linhas_passe`...)
   só mudam quando o novo valor se mantém por 0,3 s. `--metric-smooth` multiplica as constantes
   (0 desliga); o `_team_metrics_raw.csv` é sempre bruto.
7. **Bola filtrada:** a posição e a velocidade da bola no campo vêm de um Kalman (a sincronia
   equipe × bola usa essa velocidade).

No `teste_corte23`, desvio-padrão da variação de um quadro para o outro (antes → bruto agora →
suavizado):

| métrica | antes | bruto | suavizado |
|---|---|---|---|
| `A_largura` (m) | 5,42 | 1,74 | 0,07 |
| `B_largura` (m) | 6,33 | 3,47 | 0,10 |
| `B_area_hull` (m²) | 85,4 | 57,4 | 3,2 |
| `A_voronoi_pct` (%) | 7,44 | 2,68 | 0,16 |
| `A_pitch_control_pct` (%) | 4,98 | 0,79 | 0,13 |
| `dist_centroides` (m) | 3,09 | 1,35 | 0,05 |
| `pressao_dist_adv` (m) | 7,42 | 3,98 | 0,52 |

Trocas de valor no trecho: `zona_bola` 141 → 39, `pressao_adv_5m` 148 → 11, `sup_local_bola`
219 → 9, `linhas_passe` 139 → 9.

O que ainda varia no bruto vem sobretudo de atletas entrando de verdade no quadro: com 4 a 8
jogadores visíveis, cada entrada muda a extensão de fato. Esse é o limite da câmera de transmissão.

| opção | efeito |
|---|---|
| `--metric-smooth 1` | escala das constantes de tempo da suavização (0 = valores brutos no CSV principal e no painel) |
| `--shape-persist 1` | segundos que quem saiu do quadro continua nas métricas de forma e espaço (0 desliga) |
| `--shape-min-players 4` | mínimo de jogadores de linha para comprimento, largura, hull e stretch |

### Eventos e alertas

| evento | quando |
|---|---|
| `passe` | a bola muda de dono (≤ 2 m, 2 quadros) na mesma equipe a ≥ 5 m; detalhe com origem, destino, `progressivo`, `adv_superados` (adversários entre a bola antes e depois) e `desloc_receptor_2s` (quanto o receptor se moveu para receber) |
| `perda_de_bola` / `recuperacao` | a bola muda de dono para a outra equipe; com local e zona |
| `pressao_pos_perda` | após cada troca de posse: jogadores a 10 m da bola nos 5 s seguintes, velocidade de aproximação, `t_pressao` (1º jogador a 5 m), `t_compactar` (área do hull cai 10%), metros em alta intensidade e se recuperou em 10 s |
| `transicao` | progressão da bola e da equipe que ganhou a posse em 5 s, e metros em alta intensidade |
| `contra_ataque` | a bola avança ≥ 20 m rumo ao gol em até 10 s após a troca de posse |
| `corrida_profundidade` | atacante cruza a linha de impedimento rumo ao gol a ≥ 20 km/h |
| `impedimento_no_passe` | o receptor estava à frente da linha de impedimento quando a bola saiu |
| `linha_desalinhada` | desalinhamento da defesa > 3 m por ≥ 1 s |
| `superioridade_local` | ≥ 3 atacantes e mais atacantes que defensores a 10 m da bola por ≥ 0,5 s |
| `sprint`, `aceleracao`, `desaceleracao` | ver tabela de deslocamento |

**Lado do campo:** várias métricas dependem de saber qual gol cada equipe defende. Use
`--defends-left A` (ou `B`). Sem a opção, o lado é inferido em tempo real pelos goleiros perto
do gol ou pelo avanço da equipe com a posse. Até essa inferência ser confirmada
(`lado_confirmado = 0`), as métricas direcionais ficam vazias. No `teste_corte23` a confirmação
sai aos 14,5 s. Os lados se invertem no intervalo: processe cada tempo separadamente.

| opção | efeito |
|---|---|
| `--defends-left A\|B` | equipe que defende o gol de x = 0 |
| `--xt-grid arq.csv` | grade xT (linhas = faixas de y, colunas = faixas de x rumo ao gol adversário) no lugar do proxy |
| `--team-window 10` | janela (s) de sincronia e formação |
| `--pc-every 0.2` / `--pc-step 2` | frequência (s) e célula (m) do pitch control |
| `--kin-sigma-pos 0.5` / `--kin-sigma-acc 3` | ruído de posição (m) e aceleração aleatória (m/s²) do Kalman: mais posição = mais suave; mais aceleração = reage mais rápido |
| `--no-team-panel` / `--no-team-metrics` | sem o painel / sem as métricas |

Para medir a qualidade da homografia de uma execução:

```bash
python avaliar_homografia.py teste_corte23.mp4 saida/teste_corte23_pitch.csv \
    --detections saida/teste_corte23_detections.csv
```

Mostra cobertura, origem e rejeições, a instabilidade (quanto o ponto do campo sob um pixel anda
entre quadros, já descontado o movimento da câmera) e a fração de posições de atletas corrigidas
pelo filtro de velocidade. A instabilidade sai no total e separada pela origem da homografia. Ela é
medida numa grade de pixels da metade de baixo da imagem. Só valem os pontos que continuam no quadro
e caem no gramado nas duas homografias. Os quadros `flow` ficam fora do total: neles a homografia é a
anterior propagada pelo próprio fluxo, então a instabilidade dá ~0 por construção.

## Indicadores coletivos (`team_metrics.py`)

Com `--pitch` e as equipes ativas, o script calcula indicadores por equipe a cada quadro analisado,
usando as posições já corrigidas pelo filtro de velocidade. Desative com `--no-team-metrics`.

**Sentido de ataque:** várias medidas são contadas a partir do próprio gol (`x_att`). O script
descobre o lado de cada equipe pela posição média dos jogadores e dos goleiros (média móvel de
60 s, então ele se ajusta à troca de lado no intervalo). Para fixar o lado, use `--team-a-attacks right|left`.

Saídas:

| arquivo | conteúdo |
|---|---|
| `<nome>_team_metrics.csv` | uma linha por quadro analisado, com as colunas abaixo prefixadas por `A_`/`B_` |
| `<nome>_team_events.csv` | eventos: `frame, timestamp, event, team, x, y, x_end, y_end, value, details` |
| `<nome>_team_summary.json` | médias e totais do trecho por equipe |

Colunas por equipe no `_team_metrics.csv`:

| coluna | significado |
|---|---|
| `n` | atletas visíveis (jogadores + goleiro) |
| `centroid_x/y` | centroide dos jogadores de linha (m, coordenadas do campo) |
| `length`, `width` | comprimento (no sentido do jogo) e largura do bloco |
| `hull_area`, `stretch` | área do convex hull (m²) e distância média ao centroide |
| `def_line`, `last_defender` | altura da linha defensiva (média) e do último defensor, a partir do próprio gol |
| `def_line_std` | desvio-padrão da linha defensiva (alinhamento) |
| `line_gap_dm`, `line_gap_ma` | distância defesa–meio e meio–ataque |
| `formation` | formação dinâmica (3 linhas cortadas nas 2 maiores folgas; precisa de 6 jogadores de linha) |
| `offside_line_x`, `opp_offside` | linha de impedimento que a equipe impõe (x no campo) e adversários além dela |
| `voronoi_pct`, `pitch_control_pct` | % da área visível controlada (Voronoi e pitch control de Spearman simplificado) |
| `free_space`, `free_players` | distância média ao adversário mais próximo e atletas com mais de 5 m livres |
| `press_n`, `press_dist`, `press_closing` | pressão sobre o portador adversário: marcadores no raio, menor distância e velocidade de aproximação (m/s) |
| `local_n` | atletas a até `--local-radius` m da bola |
| `sync` | sincronização interna: correlação média entre a velocidade de cada jogador e a do centroide (janela de 10 s) |

Também saem colunas gerais: `attack_A`, `view_area` (m² do campo que a câmera mostra), `ball_x/y`, `possession_team`,
`holder_team` e `sync_AB_x/y` (correlação entre as velocidades dos centroides das duas equipes).

Eventos (`_team_events.csv`):

- `passe`: troca de portador dentro da equipe. Registra o comprimento, se foi progressivo (avanço de 10 m ou mais), quantas linhas
  e quantos adversários o passe superou, e se o receptor estava em impedimento (também gera `impedimento_no_passe`).
- `perda` / `recuperacao`: troca de portador entre equipes, com o terço do campo.
- `reacao_pos_perda`: nos 5 s após a perda, o tempo até um atleta chegar a 3 m do portador, a variação da área do
  bloco e se a bola foi recuperada.
- `contra_ataque`: depois da recuperação, a bola avança 20 m em até 10 s sem perder a posse.
- `linha_desalinhada`: desvio da linha defensiva acima de 3 m por 1 s, com a equipe sem a bola.
- `superioridade_numerica`: a equipe com a bola tem mais atletas perto dela (por 1 s).

O resumo JSON traz médias das colunas e totais. Passes, % de acerto (passes ÷ passes + perdas), passes progressivos,
perdas e recuperações por terço, PPDA, contra-ataques, reação após a perda e a posse em 18 zonas (6 faixas a partir do
próprio gol × 3 corredores).

**Vídeo:** um painel **INDICADORES COLETIVOS** fica acima do minimapa (desative com `--no-metrics-panel`). O minimapa
passa a mostrar o contorno do bloco e o centroide (X) de cada equipe, e a linha de impedimento tracejada da equipe que defende.

| opção | efeito |
|---|---|
| `--no-team-metrics` | não calcula os indicadores coletivos |
| `--no-metrics-panel` | não desenha o painel no vídeo |
| `--team-a-attacks auto` | sentido de ataque da equipe A: `auto`, `right` (x crescente) ou `left` |
| `--metrics-grid 1.0` | lado da célula (m) da grade de Voronoi e pitch control |
| `--pressure-radius 5` | raio (m) em volta do portador para contar marcadores |
| `--local-radius 15` | raio (m) em volta da bola para a superioridade numérica |

Os demais limiares, como o avanço de um passe progressivo e as janelas de tempo, ficam em `MetricsConfig` no `team_metrics.py`.

Limitações:

- **Só entra quem a câmera mostra.** Comprimento, área, formação e linha de impedimento descrevem a parte visível
  de cada equipe. Voronoi e pitch control são calculados só na área visível (`view_area`).
- **Linha de impedimento sem o goleiro.** Quando o goleiro não aparece, o script supõe que ele está na linha do gol.
- **Passes e perdas vêm da troca do jogador mais próximo da bola.** Falhas na detecção da bola geram passes falsos
  ou perdidos. O PPDA só conta recuperações como ação defensiva, porque desarmes e faltas não são detectados.
- **Trocas de `track_id` afetam passes e sincronização.** Toques seguidos a menos de 2 m são tratados como o mesmo jogador.

## Relatório físico do árbitro (`referee_report.py`)

Gera um painel HTML (mesmo conteúdo do relatório de GPS do árbitro) a partir do vídeo:

```bash
python referee_report.py jogo.mp4 --pitch-weights best.pt \
    --half 0-47:30 --half 63:00-112:10 --clock-start 21:30:00 \
    --referee "Wilton Sampaio" --match "Corinthians x Botafogo" --date 14/11/2026
```

- Basta o vídeo: `python referee_report.py jogo.mp4`. Sem `saida/<nome>_detections.csv` (com
  `--pitch`), o script roda o `detect_soccer.py --pitch --no-video` (pesos baixados do Hugging Face
  na primeira vez) e resume o progresso numa linha: %, quadros/s, decorrido e tempo restante
  (`--verbose` mostra a saída inteira). Se o CSV já existe, é reaproveitado (`--redetect` refaz).
  Opções extras do detector vão no fim, depois de `--detect-args`. A detecção analisa 1 a cada
  `--frame-skip` 3 quadros (10 q/s em 30 fps, a taxa da grade cinemática): ~2,8× mais rápida que
  todos os quadros (46 min de 720p em ~27 min numa RTX PRO 4000 em vez de ~75 min).
- `--half INÍCIO-FIM` (s, mm:ss ou h:mm:ss no vídeo) marca cada tempo; sem ele o vídeo todo é o
  1º tempo e o painel do 2º fica vazio. `--clock-start` é o horário local no instante 0 do vídeo
  (coluna *Horário*); sem ele aparece o tempo do vídeo.
- **Quem é o árbitro:** o rótulo `referee` do modelo falha muito (no `teste_corte23` o árbitro
  nunca recebe esse rótulo e vários jogadores recebem), então o script usa a cor do tronco de cada
  track (colunas `jersey_*` gravadas pela detecção; em CSVs antigos, sem elas, lê o vídeo de novo,
  um quadro a cada `--color-every` s, com cache em `<nome>_track_colors.csv`) e escolhe
  os tracks com a cor do uniforme da arbitragem: `--referee-color` (`#rrggbb` ou nome) ou, por padrão,
  o uniforme fora das cores das duas equipes e longe das áreas (goleiros). Também valem os tracks
  que o modelo rotula `referee` em ≥ 50% de ≥ 10 detecções (`--label-ratio`, `--label-min`): no
  `cam_principal_1t` os dois sinais se completam. O filtro de grama da cor usa a faixa de matiz
  medida no gramado de cada quadro (`grass_hue_range`), não a faixa fixa 35–85, que apagava quase
  metade do tronco amarelo-limão do árbitro (matiz ~39).
  Saem da trajetória: goleiros (rotulados goleiro em ≥ 30% do track, ou com o track inteiro dentro
  da área junto ao gol, porque o goleiro pode usar a mesma cor), assistentes (detecções a menos de
  `--sideline` 1,5 m da lateral e tracks cuja mediana fica a menos de 3 m dela) e caixas cortadas
  pela borda de baixo da imagem (sem os pés, a posição no campo sai errada). Entre candidatos,
  vence a continuidade; um salto acima de `--max-jump` (1,5 m em 0,1 s) corta o trecho.
- Saídas: `<nome>_referee_report.html` (abre sem internet; botão para carregar outro JSON),
  `<nome>_referee.json` e `<nome>_referee_track.csv` (trajetória em 10 Hz: posição, velocidade,
  aceleração, `valid` e `src`, a origem da homografia).
- **Origem da homografia:** com os pontos do campo completos (`fused`) o árbitro mede ~112 m/min;
  com homografia estimada (`partial`, `flow`) ~145–165 m/min, diferença que não some suavizando
  mais. O painel mostra quanto da distância vem de cada origem. Com um relatório GPS do mesmo jogo,
  calibre com `--source-scale partial=0.72,flow=0.8` (fator de passo e velocidade por origem).

Métricas (por tempo e no jogo): distância por faixa (0–7, 7–15, 15–20, 20–25, 25–40 km/h, pela
velocidade suavizada em 1 s), V méd./máx., corridas ≥ 20 km/h por ≥ 1 s (`--min-run`), sprints
(corrida que passa de 25 km/h por ≥ 0,5 s), acelerações e desacelerações ≥ 3 m/s² por ≥ 0,5 s,
os 3 maiores picos de cada (`--peak-sep` 3 s entre eles), mapa de calor, deslocamentos de alta
intensidade, distância por minuto (total e ≥ 20 km/h) e pior janela de 3 min (`--worst-window`).

**Decisões e posicionamento** (`referee_decisions.py`, desligue com `--no-decisions`). A decisão é o
instante do apito: o script roda os passos do `foul_events.py` (apito no áudio, parada coletiva,
parada da bola, reinício, contato; opções extras em `--foul-args "..."`) e, para cada falta,
pênalti ou impedimento provável, mede no apito:

| indicador | como |
|---|---|
| distância árbitro–lance e faixa | até o ponto do contato (sem contato claro, a bola parada); 0–5, 5–10, 10–15, 15–20, > 20 m ou "não visível" |
| ângulo de visão | entre a linha árbitro→lance e a linha dos dois atletas do contato (sem o par, o sentido do jogo): ≥ 60° lateral, 30–60° diagonal, < 30° por trás/de frente |
| jogadores na linha de visão, visão bloqueada | atletas (discos de 0,3 m) entre o árbitro e o lance, vistos de cima; fração do lance coberta: < 15% livre, < 70% parcial, senão total |
| cobertura árbitro + assistente | ângulo árbitro–lance–assistente ≥ 90° = fechado |
| velocidade na decisão | parado < 3, trotando < 15, correndo < 25, sprint ≥ 25 km/h |
| posição do assistente | distância e ângulo ao lance; "do assistente?" = impedimento provável ou lance a ≤ 10 m da lateral dele |
| coordenadas por lance | `<nome>_referee_scenes.csv`: todos os atletas, bola, árbitro, assistente e lance no apito |

Ao longo do jogo: distância média à bola; posição relativa à linha da bola (à frente, ao lado ±3 m
`--lead-margin`, atrás, no sentido do ataque da equipe com a posse); dentro da diagonal (≤ 12 m
`--diagonal-width` da linha entre os cantos opostos aos assistentes); atraso nas transições
(distância à bola 3 e 5 s depois do 1º toque de quem recuperou a posse); zona do árbitro nas
cobranças de falta (laterais e a ≤ 30 m do gol), pênaltis e escanteios; área de cobertura (células de
2 m com 90% e 50% do tempo); tudo também por blocos de 15 min. Lances com contato e sem apito
(adversários a ≤ 1,2 m, bola a ≤ 3 m, queda ou aproximação ≥ 11 km/h) saem numa lista para revisar.

**Apitos sem falta registrada:** um apito do áudio com bola parada (≥ 1,5 s) entre 5 s antes e 12 s
depois dele (de preferência uma cobrança com cobrador), ou com parada coletiva, longe de uma falta já
registrada, também vira decisão (status "revisar"). Saem o apito do início do tempo, o do fim sem
cobrança depois e os com a bola a mais de 3 m fora do campo (junto à linha a homografia erra 1–2 m).
O tipo vem do reinício: tiro de meta ou bola com o goleiro = impedimento ou falta de ataque (provável;
o lance é a bola no apito), tiro livre = falta, saída de centro = gol, outros = interrupção. O
árbitro não apita tiro de meta, então esses apitos eram decisões perdidas.

**Instante da decisão:** o apito do áudio quando ele se destaca; senão o início da parada coletiva
e, sem ela, o início da interrupção (a tabela marca ≈c e ≈). Na transmissão do `cam_principal_1t`
são 21 decisões (18 no apito do áudio, 2 no início da parada coletiva, 1 estimada), nenhuma
"confirmada". Uma falta achada só pela parada coletiva vale só com um apito do áudio entre 5 s antes
e `--collective-whistle` 8 s depois (0 desliga; sem áudio não há filtro): sem ele a parada costuma
ser lateral, tiro de meta ou atendimento.

| gabarito | sem o filtro | com o filtro (padrão) |
|---|---|---|
| `cam_principal_1t` (5 faltas, pontapé em t = 0) | 30 decisões, P 10%, R 60%, F1 0,17 | 21 decisões, P 14%, R 60%, F1 0,23 |
| PSG x Barcelona 1º tempo (12 faltas, áudio de `psg_barca_tac.mp4`) | 34 decisões, P 32%, R 92%, F1 0,48 | 31 decisões, P 32%, R 83%, F1 0,47 |

No PSG o filtro perde a falta dos 8', cujo apito a transmissão encobre. Precisão contada só contra
faltas: impedimentos e outras paradas apitadas contam como erro.
- **Trajetória:** um track pode começar num jogador e passar para o árbitro num cruzamento. Uma
  detecção sem o rótulo `referee` cuja amostra de cor mais próxima no mesmo track (±0,6 s) é de uma
  equipe sai da trajetória (no `cam_principal_1t`, 896 detecções, todas de jogadores numa amostra
  de 24).

**Assistentes:** observados quando o uniforme da arbitragem aparece junto à lateral (sem o 4º árbitro);
a metade de cada um sai dessas observações (`--far-ar-half` se ninguém aparecer). Sem observação,
a posição é estimada na linha do penúltimo defensor (ou na bola, se mais perto do gol). O alinhamento
com o penúltimo defensor só é medido nos passes com impedimento (`impedimento_no_passe`) com o
assistente visível. Tabela por decisão: `<nome>_referee_decisions.csv`.

**Limites:** só conta o tempo em que o árbitro aparece no vídeo (o painel mostra a cobertura).
Lacunas acima de `--max-gap` (1 s) ficam fora, então a distância total fica abaixo da real quando a
câmera não o mostra. Por isso m/min e a pior janela usam o tempo visível, e só entram janelas com
o árbitro visível em ≥ 70% (`--worst-coverage`). As acelerações vêm da homografia, mais ruidosa
que o GPS.

## Opções principais

| opção | efeito |
|---|---|
| `--threshold 0.5` | confiança mínima geral (model card: 0.5 geral, ≥0.7 alta precisão) |
| `--class-threshold CLASSE=V` | limiar por classe (`ball`, `player`, `referee`, `goalkeeper`) |
| `--frame-skip N` | analisa 1 a cada N quadros; com `--reuse-detections` o vídeo mantém todos os quadros |
| `--tiles N` | divide o quadro em N×N blocos + quadro inteiro e une com NMS; custa N²+1 inferências |
| `--single-ball` | com `--no-ball-tracker`: mantém só a bola de maior confiança por quadro |
| `--device cuda` | GPU (em GPU o detector usa fp16; `--precision fp32` desliga) |
| `--optimize` | compila o detector (torchscript): um pouco mais rápido, demora para iniciar |
| `--no-parallel` | não roda o modelo do campo em paralelo com o detector |
| `--resolution 1280` | força a resolução de entrada (o model card usa 1280) |
| `--class-names a,b,c,d` | redefine os nomes se os rótulos saírem trocados |
| `--no-video` | só o CSV |

## Observações

- **Desempenho:** é um modelo de 128 M de parâmetros. Em GPU, roda em tempo próximo do real; em CPU, leva vários segundos por quadro. Para testar em CPU, use `--frame-skip` e `--end`.
- **Nomes das classes:** o script usa os nomes gravados no checkpoint. Se o checkpoint não os tiver, assume `ball, player, referee, goalkeeper` (IDs 0–3), porque o model card não mapeia cada ID. Na primeira execução, confira no vídeo anotado se os rótulos batem e, se não baterem, corrija com `--class-names`.
- **Carregamento:** o checkpoint é carregado com `trust_checkpoint=True`, que é necessário para arquivos salvos por versões antigas do `rfdetr`. Use somente com pesos de origem confiável.
