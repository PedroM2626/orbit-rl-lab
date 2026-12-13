# Pendências conhecidas do projeto

Atualizado em 12 de dezembro de 2026.

Esta é a lista consolidada: **há trabalho de implementação e validação em aberto**.
Uma funcionalidade só deve sair da lista quando houver implementação e evidência
adequadas. Tentativa de busca, caminho geométrico ou descoberta no arquivo de
exploração não contam como missão concluída nem como política de RL aprendida.

O escopo principal segue o [registro de conclusão](LEVEL_COMPLETION_PROGRESS.md):
Twisty Trials, TTC N64/DS, Center até a entrada de Bowser e os segredos de Sunshine.
A solicitação de 22 de novembro de 2026 inclui também as melhorias antes
opcionais e a expansão de níveis descrita abaixo. A luta original de Bowser
continua excluída. O inventário da seção 1 mantém o recorte original para
comparabilidade; ele não representa toda essa expansão autorizada.
Por decisão posterior do usuário, o repositório, os pacotes e a distribuição
de releases devem permanecer privados.

## 1. Objetivos e evidências que ainda faltam

Esta seção é gerada por `python tools/pending_work.py --write` e conferida no CI.
Os dados completos estão no [inventário](../benchmarks/pending_work.json).
As provas existentes valem para os personagens, sementes e bibliotecas registrados;
não demonstram conclusão com todos os personagens nem fidelidade ao jogo original.

<!-- pending-objectives:start -->
Há **126 objetivos com término definido** no escopo principal: **102** com gravação fixa verificada, **24** com planos distintos por semente e **0 ainda sem replay canônico verificado**.

### Cada objetivo ainda sem comprovação

Nenhum: cada um tem uma gravação fixa ou planos por semente.

### Variantes sem objetivo terminal

Estas variantes não entram na contagem de missões com estrela. A coleta exige todas as moedas ativas desde a entrada, sem morte, respawn ou sucesso terminal. Itens opcionais ficam fora desse critério.

| Arquivo | Variante | Tipo | Evidência |
| --- | --- | --- | --- |
| `sms_coro_ex6_original.json` | `collect` | Coleta sem Shine | Coleta verificada em 8 sementes |
| `sms_dolpic_ex3_original.json` | `collect` | Coleta sem Shine | Coleta verificada em 8 sementes |
| `sms_mam_ex1_original.json` | `collect` | Coleta sem Shine | Coleta verificada em 8 sementes |
| `tick_tock_clock_original.json` | `static_slow` | Inspeção de colisão | Inspeção nativa verificada em 8 sementes |
| `tick_tock_clock_original.json` | `static_fast` | Inspeção de colisão | Inspeção nativa verificada em 8 sementes |
| `tick_tock_clock_original.json` | `static_stopped` | Inspeção de colisão | Inspeção nativa verificada em 8 sementes |
| `tick_tock_clock_original.json` | `static_random` | Inspeção de colisão | Inspeção nativa verificada em 8 sementes |
<!-- pending-objectives:end -->

### Estado das gravações na máquina principal em 10 de dezembro

As evidências de seis rotas estavam presas a cópias antigas das fases locais e foram renovadas
em 10 de dezembro, com oito replays crus cada (só os comandos gravados, sem correção) na
biblioteca Windows GNU compilada no mesmo dia. `python tools/pending_work.py` não acusa mais
evidência desatualizada.

| Rotas | Fase local, igual à saída do importador atual | Resultado |
| --- | --- | --- |
| `twisty_spinning_spinning`, `twisty_double_time` | `import_galaxy.py` sem opções extras | 8/8 |
| `center_course_before_bowser` | com `--source-lava-rail --source-lava-fire` | 8/8 |
| `sunshine_sirena_ex0_main`, `_main_revisit`, `_red_coins` | `import_sunshine.py` | 8/8 |

- `sunshine_sirena_ex0_main` foi regravada: desde que os pisos escorregadios do Sunshine passaram
  a deslizar (3 de dezembro), ela só terminava com a correção do arquivo `.npz`, que continuava
  passando 8/8, e falhava no replay cru. Os comandos já corrigidos (323 de 7255 mudaram) agora
  estão gravados; o número de passos é o mesmo.
- O CI não detecta fases locais diferentes, porque não tem os discos. Depois de reimportar,
  rode `python tools/pending_work.py`.

As quatro variantes de inspeção de colisão do TTC N64 passaram em oito sementes.
O teste executou 120 controles neutros desde a entrada, mediu o chão por raio
e verificou a presença dos 58 mecanismos de cada variante. No relógio parado,
as poses ficaram fixas. No aleatório, as oito sementes geraram poses distintas.
[Evidência da inspeção](../benchmarks/nonterminal_inspections.json).

Ainda falta demonstrar robustez de uma única estratégia nos relógios aleatórios:
cada uma das sete missões verificadas no N64 usa oito planos pesquisados
separadamente. A estrela 4 DS
também usa oito planos por semente em cada relógio. A entrada única
testada passou em 1/8 das sementes no [rápido](../benchmarks/ttc_ds_thwomp_seed_plans_20261125.json)
e no [lento](../benchmarks/ttc_ds_thwomp_slow_seed_plans_20261125.json),
e em 3/8 no [parado](../benchmarks/ttc_ds_thwomp_stopped_seed_plans_20261126.json).
As missões verificadas continuam sujeitas à calibração e ao aprendizado
descritos abaixo.

A missão de 100 moedas do TTC N64 com relógio aleatório foi concluída em 28 de
novembro com uma rota por semente, entre 6.301 e 7.159 dos 7.200 controles. As
oito passam sem correção no Windows GNU. No Linux GNU, a semente 7 passa sem
correção e as outras sete com feedback limitado. A biblioteca MSVC arquivada
de `6641c86` também passou nas oito sementes. A compilação MSVC atual
repete os oito términos. A semente 2 usa 191 ajustes limitados.
[Planos por semente](../benchmarks/ttc_n64_random_hundred_seed_plans_20261128.json)
e [teste com MSVC atual](CI.md#local-windows-msvc-build-on-28-november-2026).

A missão de 100 moedas do TTC N64 com relógio lento passou nas oito sementes
dos três builds testados. A abertura da caixa final atingiu 100 moedas
e ativou a coleta da estrela no controle 7.189. Os dois builds Windows
repetiram os controles gravados. No Linux GNU, o replay ajustou 462 controles
e terminou no mesmo passo. [Evidência e percursos](../benchmarks/ttc_n64_hundred_coins_slow_20261126.json).

O relógio rápido também tem replay de 100 moedas desde a entrada, em 6.983
controles. Stomp on the Thwomp tem replays nos relógios lento, rápido e parado.
Em Dolpic Ex0, a caixa do Turbo e a porta foram abertas durante o percurso.
A oitava moeda chegou no controle 3.508 e o Shine no 3.919. Os novos percursos
passaram nas oito sementes dos três builds testados, com ajustes nos casos
registrados. [Registro de conclusão](LEVEL_COMPLETION_PROGRESS.md).

Dolpic Ex2 agora tem um replay desde a entrada com as oito moedas vermelhas
e o Shine em 2.239 controles. A descida lateral parte do prefixo preservado
de 2.112 controles. As tentativas anteriores e os replays nos dois ambientes
Windows estão no [registro da conclusão](../benchmarks/sunshine_dolpic_ex2_red_coins_20261125.json).

Em Coro Ex4, a gravação das moedas vermelhas de 25 de novembro (Shine no
controle 1.901) usava blocos que deveriam se mover e foi substituída em 28 de
novembro por um percurso de 1.692 controles. [Registro histórico](../benchmarks/sunshine_coro_ex4_red_coins_20261125.json)
e [regravação](../benchmarks/sunshine_wood_block_replays_20261128.json).

A correção do hover de 28 de novembro substituiu o percurso de 1.692 controles
(já ajustado para 1.698) por um de 1.589. [Rotas refeitas](../benchmarks/sunshine_hover_once_20261128.json).

Em Mam Ex0, a gravação das moedas vermelhas de 25 de novembro (controle 1.727)
dependia da areia parada e foi substituída em 28 de novembro por uma de 1.726
controles. [Registro histórico](../benchmarks/sunshine_mam_ex0_red_coins_20261125.json)
e [regravação](../benchmarks/sunshine_mam_ex0_sand_20261129.json).

Bia Ex1 chega ao Shine no controle 7.527. Em Coro Ex2, o Shine principal foi
coletado em 2.930 controles na primeira visita, sem FLUDD, e em 2.739 na revisita.
Cada percurso passou nas oito sementes das duas bibliotecas Windows testadas,
com saúde cheia e zero mortes. A variante de moedas de Coro Ex2 foi concluída em
28 de novembro: o diagnóstico antigo, de uma moeda pelo menos 2,88 m dentro do
bloco giratório, vinha da ordem de rotação errada no importador. [Registro de Bia Ex1](../benchmarks/sunshine_bia_ex1_main_20261126.json).
[Registros e diagnóstico de Coro Ex2](../benchmarks/sunshine_coro_ex2_visits_20261126.json).

A revisita de Sirena Ex0 chega ao Shine em 1.836 controles. O percurso completo
passou nas oito sementes de Windows GNU, Windows MSVC e Ubuntu no WSL, com
saúde cheia e zero mortes. A variante de moedas vermelhas ativa o botão no
controle 47, coleta a oitava moeda no 1.534 e alcança o Shine no 1.944. O mesmo
replay passou nas oito sementes dos três ambientes. Na primeira visita, Mario
atravessa o percurso sem FLUDD e chega ao Shine em 7.265 controles no Windows
GNU. Linux GNU repete o término no mesmo controle com correções de entrada.
Windows MSVC, também com correções, termina no controle 7.266. Os três builds
passaram nas oito sementes com saúde cheia e zero mortes.
[Primeira visita](../benchmarks/sunshine_sirena_ex0_first_visit_20261126.json),
[revisita](../benchmarks/sunshine_sirena_ex0_main_revisit_20261126.json)
e [moedas vermelhas](../benchmarks/sunshine_sirena_ex0_red_coins_20261126.json).

No Ubuntu, cinco gravações anteriores passaram com os comandos originais.
Coro Ex1 (moedas vermelhas) e Coro Ex2 (revisita) passaram com correções de
controle. As tentativas brutas que falharam foram preservadas. [Relatório de portabilidade](../benchmarks/sunshine_linux_replay_portability_20261126.json).

As [tentativas desta continuação](../benchmarks/pending_attempts_20261122.json)
registram dez reaplicações de controles sem sucesso e três etapas de busca da
estrela 2 do DS. A busca ativou o switch, mas não coletou a estrela, inclusive
com retomada e exploração de fronteiras. Os prefixos locais foram preservados
em `runs/verification/`; não são gravações aceitas de missão concluída.
Essas tentativas de 22 de novembro são históricas. As primeiras provas da
estrela 2 DS também eram de uma referência sem prazo e foram preservadas como
[histórico](../benchmarks/ttc_ds_star2_clocks_20261124.json). A [continuação com prazo nominal](../benchmarks/ds_star_switch_deadline_20261124.json)
aplica 300 controles e verifica caminhos novos nos três relógios fixos. Em 6 de
dezembro de 2026 a máquina de cinco estados de `daObjSwitch_c`
(`sm64ds_source/src/game/actors/d_a_obj_switch.cpp:117-461`: debounce de 5
quadros, animação de pressão/liberação de 3 quadros, raio `0x98` / 152 unidades
DS, bloqueio subaquático para não-Metal, `mTimeLimit` e rearme automático) foi
portada em `src/sim/ds_switch.rs` sob `Switch.ds_switch` (opt-in via
`tools/import_sm64ds.py --source-switches` para preservar as rotas existentes;
validada em `sim::ds_switch::tests` e na ROM real de TTC DS). Máscaras de pausa,
reset por clipping de área e áudio continuam fora.

As [tentativas posteriores de nuvens/TTC](../benchmarks/cloud_ttc_pending_probes_20261122.json)
também terminaram sem o objetivo solicitado. A retomada da estrela 2 N64 chegou
à plataforma acima da Cage; 144 candidatos de salto contra a parede não
alcançaram a estrela. A estrela incidental da Cage não foi contada como a missão
2, e nenhum desses prefixos reduz o inventário de objetivos sem comprovação.

Em 25 de novembro, [sete buscas adicionais das moedas vermelhas DS no relógio
lento](../benchmarks/ds_redcoin_native_probes_20261125.json) preservaram todos os
resultados e seus controles. Os sete prefixos foram reproduzidos independentemente
desde o spawn, sem dano ou morte; o melhor coleta quatro das oito moedas, mas
nenhum coleta a estrela. Os prefixos são continuação de busca privilegiada, não
políticas aprendidas nem dados de treino de RL. Essa etapa histórica foi superada
pela [continuação completa](../benchmarks/ds_redcoin_slow_completion_20261125.json):
uma entrada de 1.207 controles coleta as oito moedas e a estrela no relógio lento,
com oito replays GNU e oito MSVC, todos com vida cheia e sem mortes. O nível,
a física, a entrada e o limite de controles não mudaram. Naquela etapa, o relógio
rápido ainda precisava de prova; esta é busca offline, não uma política aprendida.
Uma [grade intermediária no relógio rápido](../benchmarks/ds_redcoin_fast_input_reuse_20261125.json)
reaplicou a nova entrada lenta com 55 esperas iniciais de 0 a 108 controles:
nenhuma concluiu, e a maior contagem no encerramento foi uma moeda. Todos os casos foram preservados;
isso não demonstra impossibilidade nem substitui uma busca própria desse relógio.
A [busca própria posterior](../benchmarks/ds_redcoin_fast_completion_20261125.json)
conclui em 4.315 controles: 8/8 replays GNU com oito moedas, a estrela, vida cheia
e nenhuma morte. A mesma entrada bruta faz 0/8 no MSVC; a regressão com correção
por realimentação faz 8/8 em ambos os binários, sem restaurar o mundo controlado.
As falhas MSVC e os 442 vetores de controle modificados foram preservados. Essa prova encerra
o replay desse objetivo no modelo, mantendo abertas a fidelidade aos jogos e as
políticas de RL robustas.

## O que o restante precisa

O inventário acima registra as provas de conclusão e as rotas ainda em aberto.
As seções seguintes também incluem tarefas de implementação, medição e pesquisa.

- **CI hospedado:** a falha de pagamento ou limite de gastos de 28 de novembro
  acabou. Em 3 de dezembro a validação do commit `fbcd869` passou no Linux, no
  Windows MSVC, no Windows GNU e no empacotamento do SDK.
- **Dependem de medições nos jogos originais:** calibração de física, câmeras,
  sensores e transferência. Discos e um Dolphin existem nesta máquina, mas a
  comparação precisa de uma campanha de medição própria.
- **Portes a partir das descompilações:** atores e estados ainda ausentes. Cada
  um pode ser feito separadamente e pode invalidar rotas gravadas, como o hover.
- **Pesquisa sem resultado garantido:** políticas de RL puro que concluam os cursos
  que faltam, de forma robusta e também por pixels.
- **Medições de desempenho:** exigem a máquina ociosa e com condições
  controladas.

## 2. Física, colisão e reprodução dos jogos

- Comparar trajetórias de corrida, salto simples/duplo/triplo, salto longo,
  cambalhota, salto de parede, queda e aterrissagem contra os jogos originais.
  O primeiro teste em TTC N64 estático mediu o salto parado usando `libsm64`.
  Um toque sobe 0,965 m em `libsm64` e 1,698 m no simulador. Segurar o botão
  por 15 controles sobe 2,420 m e 2,596 m, respectivamente.
  Com a soltura após o movimento habilitada, o toque passa a 0,853 m e
  retorna no controle 13, frente ao controle 12 em `libsm64`. Ainda falta
  calibrar o lançamento, a subida longa e os demais estados antes de ativar
  essa opção nos níveis importados.
  [Comparação de saltos](SM64_REFERENCE.md#standing-jumps-at-the-tick-tock-clock-entrance).
  Em 29 de novembro, a opção `jump_response` reproduziu os saltos parados no
  piso plano com erro abaixo de 1 mm. [Saltos comuns](SM64_REFERENCE.md#ordinary-jumps).
  A corrida com direção alinhada foi medida em dois eixos. Em 16 controles,
  o simulador percorreu 4,375 m e o libsm64 percorreu 2,390 m. A frenagem e
  a sequência de corrida, agachar e saltar também diferem.
  [Trajetórias alinhadas](SM64_REFERENCE.md#running-braking-and-jumps-with-aligned-headings).
- A prova com a tabela importada do TTC mediu 4,238 m nos primeiros 16
  controles e 2,388 m com a resposta de solo opcional, frente a 2,390 m em
  libsm64. Em piso plano, a opção também aproximou as curvas de 90° e 180°.
  A resposta aérea opcional do salto longo reduziu o erro horizontal de
  2,553 m para 0,010 m com o analógico à frente. O ápice e o controle de pouso
  coincidiram com a referência em 13 testes planos. A cambalhota opcional agora
  atinge 5,120 m nos cinco testes planos. O recuo de parede opcional reduziu o
  erro horizontal aéreo de 0,808 m para 0,034 m na entrada +X do TTC. A opção
  `jump_response` aplica as regras do código original aos saltos simples, duplo,
  triplo e lateral: o primeiro controle no chão coincidiu nos 19 saltos do
  piso plano, e no salto curto da entrada do TTC o erro vertical ficou abaixo
  de 1 mm. O disparo do salto lateral agora exige a meia-volta, como no
  original, e concordou em 1.478 de 1.480 apertos de A. Com
  `n64_turnaround_motion`, o movimento na meia-volta também segue o original:
  em 41 trajetórias, o erro horizontal mediano caiu de 21 cm para 3 mm, e o
  pior, de 3,47 m para 19 cm. Com `n64_touchdown_stop`, o salto para na
  horizontal onde toca o chão: nos 19 pousos dos saltos comuns, o erro no
  controle do toque ficou em até 4 mm, e o pior caso da meia-volta caiu para
  7,2 cm. Com `n64_landing_recovery`, o pouso dos saltos comuns e da
  cambalhota segue o original: em 33 manobras escritas depois do primeiro build,
  o erro mediano caiu de 27 cm para 4 mm, e o pior, de 2,60 m para 3 cm. A mesma
  opção cobre o pouso do salto longo: em 28 manobras escritas depois do primeiro
  build, o erro mediano depois do toque caiu de 67 cm para 6 mm, e o pior, de
  5,10 m para 6,9 cm. Com `n64_walking`, o andar em piso plano e firme segue o
  original, com a oscilação da velocidade, a freada e o recomeço: em 30 casos de
  corrida em piso plano escritos depois das correções, o erro ficou em até 8 mm,
  e o salto lateral concordou nos 1.480 apertos de A. A mesma opção agora faz o
  deslizamento agachado: 21 de 23 manobras novas coincidiram na primeira
  execução, e as outras 2 passaram depois de corrigir a janela do salto longo e
  o tempo para se levantar. Agachar parado e engatinhar também seguem o
  original: em 32 manobras novas, 20 coincidiram na primeira execução, e as
  outras 12 passaram depois de corrigir o A ignorado ao começar ou parar de
  engatinhar e o deslizamento quando o analógico é solto no mesmo controle do Z.
  A queda sem pulo também segue o original: Mario continua no chão em descidas de
  até 1 m e, além disso, cai com o controle no ar dos saltos. Em 34 quedas
  escritas depois das primeiras correções, 23 coincidiram na primeira execução;
  agora são 25, e o pior erro caiu de 2,85 m para 4,8 cm.
  As paredes também seguem o original: a colisão a 50 cm, a batida no ar com o
  ricochete e o salto de parede, o empurrão no chão e as derrubadas ao frear ou
  deslizar contra elas. Em 49 casos escritos depois da primeira matriz, 43
  ficaram em até 1 cm na primeira execução; agora são 47, e os outros dois são
  o pisão, portado depois, e um salto longo em ângulo, com 1,9 cm. O pisão
  também segue o original, inclusive com A e Z no mesmo controle: em 42 casos
  escritos depois da primeira matriz, 39 ficaram em até 1 cm na primeira
  execução, e agora são 40. Na colisão parada do TTC, com os comandos das rotas
  gravadas, o simulador passou a acompanhar o original por 180 controles na
  mediana (a 10 cm), em vez de 13. As bordas também seguem o original: agarrar
  nos pulos e quedas, pendurar-se, subir, soltar e descer ao andar devagar. Em
  46 casos escritos depois da primeira matriz, 45 ficaram em até 1 cm na
  primeira execução. Na colisão parada do TTC, a mediana subiu de 180 para 228
  controles.
  O dano de queda e o pouso forte também seguem o original, inclusive o Mario
  achatado depois de uma queda e o A no pouso, que não lê o agachar. Em 37 casos
  escritos antes de qualquer execução, 34 ficaram em até 1 cm e 35 terminaram
  com a mesma vida; agora são 37 nos dois. As quedas fortes que pareciam a maior
  diferença na fase parada eram pousos no plano de morte, que o libsm64 não
  trata como morte. A comparação nessa fase também foi corrigida: o original
  começava virado para outro lado e 5 mm adiante. As bordas de pisos feitos de
  triângulos também seguem o original: o lado da borda não levanta nem empurra
  mais o Mario. Em 19 casos escritos antes da mudança, 17 ficaram em até 1 cm na
  primeira execução; agora são 18, e o outro termina a 4 cm. A diagonal entre
  dois triângulos do mesmo piso também deixou de jogar o Mario para cima. Na fase
  parada, a mediana subiu de 228 para 240 controles a 10 cm; sem agachar, 22 das
  33 sequências nunca passam de 3 cm do original, 20 delas até o plano de morte.
  Faltam os tetos, o andar em rampas e pisos escorregadios, a entrada em alta
  velocidade, as superfícies especiais e a morte a partir de 20 m acima do plano
  de morte (o simulador só encerra no contato).
  [Comparação com a tabela do TTC](SM64_REFERENCE.md#optional-ground-response-on-flat-collision).
  [Matriz do salto longo](SM64_REFERENCE.md#optional-long-jump-response).
  [Saltos comuns](SM64_REFERENCE.md#ordinary-jumps).
  [Salto lateral](SM64_REFERENCE.md#side-flip-trigger).
  [Movimento na meia-volta](SM64_REFERENCE.md#turnaround-movement).
  [Toque no chão](SM64_REFERENCE.md#touchdown).
  [Recuperação do pouso](SM64_REFERENCE.md#landing-recovery).
  [Pouso do salto longo](SM64_REFERENCE.md#long-jump-landing).
  [Andar em piso plano](SM64_REFERENCE.md#walking-on-flat-ground).
  [Deslizamento agachado](SM64_REFERENCE.md#crouch-slide).
  [Agachar e engatinhar](SM64_REFERENCE.md#crouching-and-crawling).
  [Queda sem pulo](SM64_REFERENCE.md#walking-off-ledges).
  [Paredes e salto de parede](SM64_REFERENCE.md#walls-and-wall-kicks).
  [Pisão](SM64_REFERENCE.md#ground-pound).
  [Bordas](SM64_REFERENCE.md#ledge-grabs-and-landings).
  [Dano de queda](SM64_REFERENCE.md#fall-damage-and-hard-landings).
  [Bordas de triângulos](SM64_REFERENCE.md#edges-of-triangle-floors).
  Desde 1º de dezembro, o TTC N64 vem com todas essas opções ligadas, e só ele.
  As 77 rotas gravadas deixaram de funcionar e foram buscadas de novo desde o
  início, sem dano nem mortes. No total, as novas levam 226.016 controles, contra
  249.085 das antigas. As de 100 moedas ficaram 6% mais longas: seis das onze
  passam dos 7.200 controles de antes, e as quatro variantes dessa missão agora
  permitem 9.000.
  [TTC com as opções](IMPORT_SM64_DYNAMIC.md#source-player-responses-1-december-2026).
  No mesmo dia, as outras fases importadas do N64 passaram a vir com os valores
  do jogador lidos do código original, a gravidade de 36 m/s² e as mesmas
  opções: 20 cursos, três escorregadores e os dois arquivos da Rainbow Ride.
  Em sequências aleatórias contra o libsm64, 24 dos 25 arquivos acompanham o
  original por mais tempo em todas as 40 sequências. No Snowman's Land são 21
  de 40, mas o total dobra. Continuam em aberto o gelo e o piso muito
  escorregadio em rampas, o afundamento na areia movediça e a água; em 5 de
  dezembro o vento horizontal no ar (`check_horizontal_wind`) foi portado para
  `n64_walking`, reduzindo o erro do salto correndo em `SURFACE_HORIZONTAL_WIND@64`
  de 4,82 m (32/90 controles a até 0,5 m) para 0,47 m (90/90 controles a até
  0,5 m) ([comparação](../benchmarks/n64_horizontal_wind_20261205.json)). Essas
  fases estáticas não têm rotas gravadas.
  [Comparação por fase](IMPORT_COURSES.md#source-player-physics-1-december-2026).
  A mudança custa velocidade: em um núcleo, a mediana dos 25 arquivos faz 32%
  menos passos por segundo, de nenhuma perda a 42%.
  [Medida](BENCHMARKS.md#n64-courses-with-the-source-player-physics-on-1-december-2026).
  Ainda em 1º de dezembro, uma árvore de colisão com quatro ramos e uma lista
  das formas próximas do personagem, sem mudar nenhum resultado, recuperaram
  quase tudo: a mediana dos 25 arquivos ficou em 0,97 vez a velocidade de antes
  da física nova (de 0,77 a 1,08), com 1,36 vez o motor anterior. O tutorial
  perdeu 5%; DS e Sunshine ganharam de 6% a 19%; as fases do Galaxy medidas
  ficaram de 2% a 4% abaixo. Várias threads não foram medidas.
  [Rodada de velocidade](BENCHMARKS.md#collision-tree-and-nearby-shape-lists-on-1-december-2026).
  Galaxy, 2 de dezembro: 49 capturas novas no Dolphin (andar longo, giro no ar e
  no chão, pulo duplo, pulo correndo e pouso, cambalhota, salto longo, curvas).
  Entraram no simulador: a corrida que chega a 7,8 m/s (antes 10), o giro no ar
  que levanta uma vez por voo, o giro no chão que segura ou freia, o pulo duplo,
  o impulso do ápice e o pouso medidos. As rotas de Twisty Trials (duas), Sweet
  Sweet e o percurso do Center foram refeitas (Center: 8.373 controles em vez de
  10.662, oito sementes, todos os cinco feixes de luz e o lançador final). Dois
  obstáculos: a busca só creditava 22 m de percurso por vez, então feixes e
  lançador não contavam, e o lançador soltava o Mario com o centro do corpo no
  plano do chão, deixando-o preso sob a plataforma (agora um raio acima).
  Depois, com as mesmas capturas, entraram a partida atrasada da cambalhota e a
  queda da velocidade para trás, o controle de partida e o horizontal do salto
  longo, o pisão (queda de 18,4 cm no aperto, sete controles parado e a tabela de
  queda) e a curva em corrida, que gira o rumo sem perder velocidade; o que se
  chamava salto lateral é um pulo comum. As quatro rotas foram refeitas de novo
  (Center: 7.231 controles). As rotas Galaxy novas repetem no Linux GNU. A
  segunda variante do pisão, do ápice de um giro, segue pendente. As medições
  de agachamento e analógico parcial estão abaixo.
  [Dolphin](IMPORT_GALAXY.md#moves-measured-in-dolphin-2-december-2026).
  Galaxy: em 1º de dezembro as cinco fases importadas e a fase de busca da Sweet
  Sweet passaram a vir com os três ajustes medidos no Dolphin (andar e frear,
  pulo parado e pulo correndo). Só valem para o Mario. As quatro rotas gravadas
  foram regravadas e terminam desde o início. Continuam sem calibração: curvas,
  alavanca parcial, pulos duplo e triplo, os outros pulos, transformações,
  pisos escorregadios e gravidade que muda. Os treinos de aprendizado feitos na
  Sweet Sweet e no Center usaram o controle anterior e não foram repetidos.
  [Escopo e limites](IMPORT_GALAXY.md#measured-responses-in-the-imported-courses-1-december-2026).
  DS: em 1º de dezembro o andar, a corrida e os pulos do Mario foram medidos no
  próprio jogo, no emulador, quadro a quadro. Uma regra curta prevê 22 pulos com
  erro de até 0,034 unidade. Essas regras já estão no simulador como opções
  opções (`tools/ds_responses.py`): andar, correr, pulos, saltos e salto longo
  batem com o jogo (alturas exatas). A Tick Tock Clock DS importada as liga. Em 2
  de dezembro a fase passou a vir também com o pisão medido (erro de altura de 118
  unidades para menos de 0,1) e com o ponteiro, os cubos, os pêndulos e os
  êmbolos dos relógios lento e rápido rodando as máquinas de estado do código
  original, no lugar de médias e senoides. As rotas do Mario e as do Luigi nos
  relógios lento e rápido foram buscadas de novo. No Linux GNU, as rotas dos
  relógios fixos repetem com correção de controles; nove gravações do relógio
  aleatório divergem lá (nenhuma foi declarada no Linux). Faltam o pouso do salto longo,
  curvas, paredes, rampas, água e os outros personagens.
  [Pisão](IMPORT_DS.md#ground-pound-2-december-2026),
  [rotas](IMPORT_DS.md#routes-after-the-pound-and-the-source-clocks).
  [Medidas](IMPORT_DS.md#movement-measured-in-the-game-1-december-2026) e
  [opções](IMPORT_DS.md#ported-as-optional-responses-1-december-2026).
  Velocidade: a meta é fidelidade máxima sem perder passos por segundo. Depois
  da segunda rodada de otimização, com todas as opções do N64 ligadas o TTC faz
  54% mais passos por segundo que a versão de 29 de novembro com elas desligadas
  e o Rainbow Ride 9% mais; o tutorial (82%) e o TTC estático (66%) ainda estão
  mais lentos. Comparado com a própria versão com as opções desligadas, ligá-las
  custa 30% no TTC, 23% no Rainbow Ride, 17% no tutorial e 36% no TTC estático,
  por causa das consultas de colisão a mais em cada quarto de controle. Várias
  threads não foram medidas.
  [Velocidade](BENCHMARKS.md#second-speed-pass-on-30-november-2026).
  [Cambalhota e recuo](SM64_REFERENCE.md#backflip-and-wall-rebound).
- Completar os estados dos jogadores, aceleração/direção, soltura dos botões,
  contatos e formas de colisão. A esfera e os controladores atuais são adaptações.
- Validar unidades, taxas de atualização, fases e transformações dos atores.
  Parâmetros extraídos não provam uma reprodução da trajetória original.
- Resolver limitações de colisão discreta, objetos muito finos e mecanismos
  rápidos; colisão contínua não está implementada.
- Completar comportamentos de superfícies e volumes ainda só preservados como
  metadados, incluindo água corrente e vento vertical quando aplicáveis.
- Calibrar sensores e câmeras, orientação em gravidade local e movimentação em
  torno das singularidades do referencial de controle.
- Verificar revisões adicionais de ROM/disco e mais de uma trajetória humana.
  Os testes de importação usam conjuntos específicos de dados e exemplos sintéticos.

## 3. Galaxy 1/2

- A opção de arrancada e frenagem reduziu o erro projetado de 2,578 m para
  0,013 m em Sweet Sweet e de 1,955 m para 0,023 m no ensaio independente de
  Center. Nos dois cenários de Twisty Trials, o erro caiu de 2,357 m para
  0,111 m nos testes de arrancada e soltura de Galaxy 2. O replay do Center
  passou perto de 270 dos 274 marcos ordenados da
  rota original, usando um raio de 5 m. Faltam comparar o percurso com entradas
  pareadas, validar curvas e movimentos com analógico parcial em rampas e
  calibrar saltos em sequência, fases do lançador e contatos sob gravidade variável. No salto correndo para
  frente, a opção melhorou o erro horizontal em seis dos sete testes. O
  primeiro contato coincidiu em seis e o apoio sustentado coincidiu em cinco.
  Em Sweet Sweet, `--measured-sweet-running-jump` reduziu o erro longitudinal
  em sete capturas a 60 Hz. Um caso recuperou o primeiro contato na mesma
  amostra do Dolphin. O pouso longo com o direcional mantido ainda diverge.
  [Capturas e raios de piso](../benchmarks/sweet_sweet_running_jump_60hz_20261206.json).
  A opção `--source-sweet-entrance-rail` corrige 20 cm na posição lateral
  dos seis atores da entrada. Com as fases individuais medidas no Dolphin,
  o salto longo manteve o apoio no controle 70 em ambos e caiu no buraco no
  mesmo controle 89 (erro vertical de 0,1 cm; erro 3D de 3,8–13,2 cm nos
  controles 65–75). Em 6 de dezembro de 2026, `src/sim.rs` passou a soltar o
  apoio no retorno descontínuo de trilhos abertos com `path_loop` em vez de
  teleportar o personagem pelo comprimento do trilho
  (`tests/moving_mesh.rs::open_loop_rail_wrap_does_not_teleport_rider`), e a
  gravação opcional open-loop com `--source-sweet-entrance-rail` e
  `--measured-sweet-running-jump` (`examples/sequences/optional_galaxy/sweet_sweet_entrance_rail_running_jump.json`)
  passou em 8/8 sementes com vida cheia (8/8 HP) e zero mortes em 1.789 controles.
  Ainda falta verificar a fase inicial ao entrar na missão sem injeção da captura.
  [Medição dos seis atores](../benchmarks/sweet_sweet_entrance_rail_20261206.json).
  [Retorno de trilho e rotas opcionais](../benchmarks/galaxy_fidelity_wrap_and_routes_20261206.json).
  Center atrasou um controle. Com 16 controles de corrida em Sweet Sweet, o
  simulador tocou a borda e voltou a cair.
  [Capturas a 30 Hz](IMPORT_GALAXY.md#walking-and-braking-at-30-hz).
  [Salto parado](IMPORT_GALAXY.md#stationary-jump-at-60-hz).
  [Salto correndo](IMPORT_GALAXY.md#forward-running-jumps).
  [Center](IMPORT_GALAXY.md#center-course-without-the-fight).
- A caminhada agachada horizontal tem a opção `--measured-crawl`, conferida
  nas entradas de Center e Twisty Trials. Em 5 de dezembro de 2026 três novas
  capturas no Dolphin ([comparação](../benchmarks/galaxy_crawl_transitions_dolphin_20261205.json))
  mediram a curva de 90° agachado (`4,55°/controle` constante a `5,20 cm/controle`,
  calibrada em `src/sim/galaxy_crawl.rs`, reduzindo o erro 3D máximo em
  `twisty_crawl_turn_90deg` de `158,27 cm` para `4,88 cm` e erro final `1,09 cm`)
  e a transição ao soltar o agachamento andando (`twisty_crawl_release`: erro 3D
  máximo de `206,01 cm` para `39,08 cm`; em `center_crawl_release` o erro planar
  durante o agachamento caiu de `19,47 cm` para `0,14 cm`, mas a subida posterior
  da escadaria com rumo fixo diverge). `--measured-partial-crawl` calibra a
  velocidade horizontal sustentada em piso plano em Twisty Trials para cinco
  amplitudes parciais. Em 6 de dezembro de 2026 foram gravadas e verificadas em
  8/8 sementes open-loop as rotas opcionais com `--measured-crawl` para Double Time
  (`2.626` controles, `8/8 HP`, `0` mortes) e Center (`7.231` controles, `3/8 HP`,
  `0` mortes) ([evidência](../benchmarks/galaxy_fidelity_wrap_and_routes_20261206.json)).
  Faltam as rampas, a arrancada com analógico parcial e o movimento vertical ao
  soltar o agachamento. Em pé, a opção
  `--measured-partial-walk` reproduz as faixas de velocidade de Twisty Trials
  em piso plano, com erro planar médio de até 0,26 cm em oito amplitudes.
  [Medições](IMPORT_GALAXY.md#partial-stick-crawl-in-twisty-trials).
- Completar direção durante o lançamento, câmera/animação originais e mistura
  exata de matrizes/transformações.
- Em Double Time, `--measured-yoshi-flutter` calibra o salto montado e
  `--measured-yoshi-tongue` reproduz as três fases da ação sem alvo, no chão
  e no ar. A captura confirmou o ovo abrindo após o salto e registrou a
  desmontagem. `--reference-yoshi-panic` implementa a fuga após dano no
  simulador com duração e velocidade de referência. A língua já alcança inimigos,
  frutas e moedas e respeita obstáculos móveis no [laboratório](MUNDOS_JOGAVEIS.md).
  Faltam calibrar a fuga,
  os tempos de montar e desmontar, a trajetória horizontal e a mira e os
  efeitos da língua sobre alvos. [Capturas](../benchmarks/galaxy_offline_calibration_20261205.json).
- Comparar a transição para o apoio na nuvem e outras interações de Cloud Mario. A opção
  `--source-cloud-footprint` extrai a extensão da colisão original para a
  caixa do simulador. As duas rotas de Twisty Trials passaram 8/8 com a opção
  ativa. `--measured-cloud-timing` usa os 394 quadros até desaparecer, a
  transformação de 30 quadros e a subida de 1,6 m medidas no Dolphin.
  O salto parado medido a partir da nuvem teve ápice de 3,321 m, com
  32,4 m/s² na subida e 16,2 m/s² na descida. O sensor da flor ficou ativo
  durante o retorno. Ainda falta verificar a primeira coleta possível. [Medições e replay](../benchmarks/galaxy_offline_calibration_20261205.json).
- A opção `--measured-ground-pound` usa os tempos de 60 Hz medidos em Sweet
  Sweet e Twisty Trials. Nos oito replays pareados, o erro vertical máximo
  ficou abaixo de 1 cm no trecho aéreo, a partir da altura imediatamente
  anterior ao comando. Ainda faltam medições da colisão no pouso, das quedas
  longas e do limite exato da suspensão durante o giro. [Capturas e comparação](../benchmarks/galaxy_ground_pound_20261206.json).
- A opção `--source-lava-rail` reproduz a duração das quatro travessias de
  lava de Center observadas no Dolphin, com erro máximo de 1 cm na posição.
  O replay de Center passa em oito sementes com a opção ativa no MSVC. A captura
  também confirmou o reset e a desativação do sensor no clipping e mediu uma
  ocorrência de `FireDance` seguida de `FireRun`. A opção `--source-lava-fire`
  usa a reação de movimento de Galaxy 1, incluindo o salto na direção oposta à
  gravidade, novo dano ao cair na lava e recuperação em corrida. Cinco
  continuações no Dolphin confirmaram que o desfecho depende dos controles.
  Em 5 de dezembro de 2026 uma [comparação pareada de entradas](../benchmarks/galaxy_fire_paired_20261205.json)
  no plano inclinado da gravidade de impacto conferiu as cinco ramificações
  (`neutral` com erro vertical médio de `0,0901 m` nos 40 controles iniciais e
  reincidência em lava). `recorded` e `forward` voltaram ao movimento normal
  depois de `fire_run`, e `recorded` também passou pelo estado `recovery`.
  A ramificação `right` mostrou divergência entre o ensaio no plano local e o
  trajeto no planeta de Center. O erro planar cruza 10 cm no quadro 3714
  nas cinco ramificações com as duas convenções de entrada testadas. Com
  a velocidade de aproximação medida e a geometria importada, o erro inicial
  ficou abaixo de 1 mm e só cruzou 10 cm nos quadros 3783 a 3803. Faltam
  o alinhamento dos relógios dos atores, o clipping pela câmera, os efeitos,
  a câmera dinâmica e a verificação de sensores e
  prioridade de colisões por quadro. [Captura dos trilhos](../benchmarks/galaxy_lava_dolphin_20261205.json).
  A telemetria de contato localizou a primeira divergência ampla de `recorded`:
  o quique original ocorre em piso seguro no quadro 3802 e o simulador
  permanece no ar até alcançar piso de fogo no par encerrado em 3811.
  Dois deslocamentos experimentais dos relógios das plataformas giratórias
  recuperaram o quique no par esperado, com erro de posição de cerca de
  42 cm. Ainda falta sincronizar os relógios com o estado real de cada ator.
  [Amostras do contato](../benchmarks/galaxy_ground_pound_20261206.json).
  A fase do disco `KoopaVs3RotateStepD` foi medida diretamente (captura em
  `data/RMGE01.s03`, quadro de cena 3709, ângulo 229,392°, -0,2°/quadro) e
  aplicada no diagnóstico do replay via `GALAXY_FIRE_USE_DISK_ANGLE`. Ela
  recuperou o primeiro quique no par esperado e reduziu o erro de posição de
  1,17 m para 30 cm nesse ponto. O disco permanece clipping e congelado em 0°
  até o quadro de cena 3460, quando desclipa no meio de um salto e começa a
  girar; o gatilho é o clipping de frustum da câmera (Petari
  `initMapPartsClipping`, far-clip 10000), que a telemetria do harness não
  observa, então nenhuma distância/olhar/zona reproduz o quadro 3460. A ativação
  fica adiada como dependente da câmera (sem injeção de fase específica da
  rotação); o campo opcional `Motion.activation` existe como ponto de
  extensão para plataformas futuras. O início da rotação, o clipping e os
  contatos posteriores continuam pendentes.
  A revisão restaurou a colisão como condição de apoio e removeu o impulso
  tangencial extra, pois a mudança de pose já transporta o personagem.
  As três continuações com quique seguro no Dolphin mostram redução da
  velocidade lateral no primeiro quique. Os contatos e o dano após o quique
  divergiam antes da busca de piso sob o pé. Com essa busca, limitada a
  uma face real de plataforma giratória e alcance de 15 cm, o replay
  gravado recuperou o apoio em 3847 e a corrida em 3849. O personagem
  sobrevive ao trecho e a rota completa até Bowser continua em 8/8.
  O recorte por câmera e a trajetória após a corrida mantêm diferenças.
  [Medição e comparação do disco](../benchmarks/galaxy_center_disk_phase_20261206.json).
  [Comparação das reações](IMPORT_GALAXY.md#strong-fire-hit-response).
- `LavaProminenceTriple`: em 5 de dezembro de 2026 o sensor angular de três
  arcos (`sNoSensorTable`, raio `1900 * scale_y`, esfera `80 * scale_y`, rotação
  a 60 Hz em `mRotateVel / 100`, `appear_time` e `source_fire`) foi portado do
  Petari em `src/sim/lava_prominence.rs` e `tools/import_galaxy.py` (validado
  nos 3 objetos reais de `HellProminenceGalaxy` cenário 3 e em
  `tests/lava_prominence.rs`). O [ramo `LavaProminenceEnvironment`](https://github.com/SMGCommunity/Petari/blob/b135d455de9bb5ed32ceaa80ee49dfcbed0526c0/src/Game/MapObj/LavaProminenceTriple.cpp)
  não inicializa HitSensor; seus dois objetos de Center representam uma pendência
  visual/de efeitos, sem dano de contato original a implementar. Demais atores
  ainda sem adaptação seguem em aberto.
- Reproduzir clones com comportamento comprovado; o perseguidor atual é aproximado, assim como os
  atrasos da corrente de 10 clones de `--instant-inferno`.
- Purple Coins (SMG1 e SMG2): conferir no jogo o que o simulador mostra. No SMG1 só 71 das 150
  moedas têm chão embaixo, e as plataformas giratórias giram o tempo todo porque a condição que as
  move não foi portada. O simulador dá 8 de vida; o Galaxy dá 3 (6 com o cogumelo). Nenhuma das
  duas conclusões foi reproduzida no Dolphin.
- Completar pausa pelo star pointer, AnimScaleController e animações/efeitos do
  colapso; calibrar disparo e fronteiras de quadros no jogo. O
  [encolhimento nos eixos locais X/Z](../benchmarks/collapse_shrink_20261124.json)
  já está implementado em 218 plataformas, com colisão, raios e renderização.
- Dos cinco cursos importados, Center tem um reversor sem escritor na zona da
  luta, cujo sinal vem de um `DemoGroup` do cenário do Bowser. Toy Time tinha
  dois reversores sem escritor. `--source-screw-switches` conecta tanto
  `ScrewSwitch` (`ScrewSwitchOn.bck`, 34 quadros) quanto `ScrewSwitchReverse`
  (`ScrewSwitchReverseOn.bck`, 75 quadros, 4 atores em `MechanicKoopaZone`).
  Em 6 de dezembro de 2026 a auditoria direta dos dados de cena de `FactoryGalaxy`
  confirmou que: (i) em `CrossRingZone`, o reversor `SW_B: 50 -> SW_A: 51` está
  em `common`, mas seu escritor (`FlipPanelObserver`, `SW_A: 50`) e seus 12
  consumidores (`SideSpikeMoveStepA`, `SW_B: 51`) só existem nos cenários 2/4/6
  (ficando inerte no cenário 5, Luigi's Purple Coins) — o runtime de `FlipPanel`
  + `FlipPanelObserver` (`SMGCommunity/Petari FlipPanel.cpp:43-360`: alternância
  por contato no topo com normal alinhada, trava até sair no chão, atraso
  `mDemoDelay = Obj_arg0 + 40` e escrita de `SW_A`) foi portado em
  `src/sim/flip_panel.rs`, conectado em `tools/import_galaxy.py --source-flip-panels`
  e validado em `sim::flip_panel::tests` e `test_toy_time_flip_panels_wire_cross_ring_observer`; e (ii) em `MechanicKoopaZone`,
  os 10 `GlobalPlaneGravityInBox` leem `SW_SLEEP: 61`, cujo escritor
  (`MechaKoopaPartsHead`) só existe no cenário 1 (logo `MechanicKoopaZone:61`
  permanece `false` e os 10 campos ficam corretamente ativos no cenário 5).
  [Sinais e importação](IMPORT_GALAXY.md#wave-3-galaxy-12-ports-and-dolphin-comparisons-5-december-2026).
- `ElectricRail` (5 de dezembro de 2026): portados o empurrão `sendMsgPush` dos
  postes inativos após `SW_A` (opção `--electric-post-push` / `inactive_post_push`,
  passando 8/8 nas quatro rotas canônicas Galaxy em Windows GNU) e o fallback
  para campos de gravidade exclusivos `Shadow` no centro de clipping em
  `tools/import_galaxy.py` (`ElectricRail.cpp`). O
  [adaptador de gravidade inicial](../benchmarks/electric_rail_gravity_20261123.json)
  já importa `Obj_arg4` pelo centro de clipping e mantém as posições iniciais
  dos postes. A cobertura do modo congelado é sintética. Ainda faltam efeitos/fade,
  comparação de trajetórias no jogo e equivalência da curva usada na colisão do fio.
- **Comparação de acrobacias de Galaxy 2 no Dolphin (5 de dezembro de 2026, [galaxy_acrobatics_dolphin_20261205.json](../benchmarks/galaxy_acrobatics_dolphin_20261205.json)):** três novas capturas vivas em Twisty Trials (`SB4E01.s01`): (i) **Backflip** bate de perto (`585,0 cm` vs. `576,9 cm` de altura de pico, erro médio 3D de `6,77 cm`, final `10,19 cm`); (ii) **Long Jump + Spin** bate no pico vertical (`450,7 cm` vs. `446,7 cm`), mas expõe uma lacuna real de física: no jogo o spin aéreo cancela a velocidade horizontal preservada do salto longo (`932 cm` no Dolphin vs. `2.058 cm` no simulador); (iii) **Triple Jump** bate exatamente o primeiro pico (`307,7 cm`, erro `0,0 cm`) e diverge na janela de combo/contato com a borda da plataforma (`z = -1930,9 cm`). Também foi testado um ajuste de queda de velocidade ao soltar o agachamento (`StandUpRun`), mas ele piorou o erro em Twisty de `39,1 cm` para `70,8 cm` e foi descartado.
- Completar semânticas das superfícies, reações a dano, efeitos e atores de missão.
- Em 8 de dezembro foram portados inimigos ativos do Galaxy (`src/sim/galaxy_enemies.rs`);
  falta compará-los com o jogo.
- A vida do Mario no Galaxy é fixa em 8 (`src/sim.rs`), e o original usa 3 (6 com o cogumelo).
- As duas novas rotas de Twisty Trials com `--measured-long-jump-spin` passaram
  nas oito sementes testadas, em 1.865 e 2.828 controles. A opção calibra a
  perda de momento horizontal no início do giro. A opção direcional reduziu
  a divergência nas seis capturas, inclusive com a entrada diagonal. Os
  maiores erros planares finais foram 1,12 m à frente e 1,35 m na diagonal.
  Faltam calibrar o contato com bordas e os primeiros passos depois do pouso.
  O ensaio de salto triplo diverge primeiro
  no apoio do segundo salto, nos controles 70 a 71.
  [Comparação do spin](../benchmarks/galaxy_offline_calibration_20261205.json).
- Obter implementação ou medições adequadas para atores de Galaxy 2 ausentes no
  checkout incompleto de Garigari; nomes de símbolos não bastam como comportamento.

## 4. Sunshine

### Blocos móveis corrigidos em 28 de novembro

O [`MarNameRefGen_MapObj.cpp`](https://github.com/doldecomp/sms/blob/4b5027ad8dbde2b197cfdb9c5148e0ff94351c50/src/System/MarNameRefGen_MapObj.cpp)
cria `TWoodBlock`, subclasse de `TNormalLift`, para `WoodBlock` e `YoshiBlock`.
Os blocos com trilho nomeado de `coro_ex0`, `coro_ex1`, `coro_ex4` e
`sirena_ex1` agora se movem, e um elevador fica sem colisão durante o atraso de
reinício. As [12 gravações dessas cenas](../benchmarks/sunshine_wood_block_replays_20261128.json)
foram refeitas e passam em oito sementes no Windows GNU e no Linux GNU. Os
percursos ativos dessas cenas também passaram na varredura MSVC local.
Continuam em aberto:

- O esmaecimento de cor, as partículas e o estado exato do jogador sobre o
  `TWoodBlock` não foram portados.
- **Hover repetido no ar corrigido em 28 de novembro.** O simulador reiniciava o
  tempo de hover e a altura-alvo quando o jato era solto no ar. No jogo, soltar
  leva a `ROCKET_LANDING`, em que
  [`rocketCheck`](https://github.com/doldecomp/sms/blob/4b5027ad8dbde2b197cfdb9c5148e0ff94351c50/src/Player/MarioJump.cpp) e `checkPumpEnable` recusam o bico de hover até o
  pouso, e uma parede não inicia o deslize. Seis gravações dependiam do erro e
  [foram refeitas](../benchmarks/sunshine_hover_once_20261128.json). Um quique em
  inimigo, o arremesso de um Pianta, um poste ou a água liberam o hover de novo.
  A carga do gatilho antes de o bico ativar ainda não é simulada.

### Ordem de rotação dos objetos, 28 de novembro

O jogo monta a colisão com `MsMtxSetTRS` e `MsMtxSetXYZRPH`
(`Rz·Ry·Rx`, em
[`MathUtil.cpp`](https://github.com/doldecomp/sms/blob/4b5027ad8dbde2b197cfdb9c5148e0ff94351c50/src/MarioUtil/MathUtil.cpp));
o importador compunha na ordem inversa. A correção foi aplicada a sete cenas e
as [20 gravações delas](../benchmarks/sunshine_rotation_order_20261129.json)
passam em oito sementes no Windows GNU e no Linux GNU. Ela soltou a moeda de
Coro Ex2 que ficava dentro de um bloco giratório, e essa missão foi concluída.
O `RollBlockY` de Rico Ex0 em (-113, 1, -47) também foi corrigido. As duas
variantes concluem em 43 controles e oito sementes por variante. As 540
condições com checkpoints treinados e controles sem treino (8.640 episódios
por geometria) reproduzem os resultados arquivados. A auditoria exige a
prova completa e limita a revisão à orientação e ao eixo de rotação desse
ator. As duas gravações também passaram no build MSVC atual.
[Comparação da rotação de Rico Ex0](../benchmarks/rico_ex0_rotation_candidate_20261128.json).

### Tijolos e areia, 28 de novembro

- Os `BrickBlock` de `coro_ex5` e `sirena_ex1` agora quebram com cabeçada, como
  em `TBrickBlock::receiveMessage`. Isso concluiu a
  [primeira visita de Coro Ex5](../benchmarks/sunshine_coro_ex5_bricks_20261128.json)
  e exigiu [regravar a Sirena Ex1](../benchmarks/sunshine_sirena_ex1_bricks_20261128.json).
  Item largado, outros atacantes e renascimento não foram portados.
- **`SandBlock` portado em 28 de novembro.** Segue o
  [`MapObjBlock.cpp`](https://github.com/doldecomp/sms/blob/4b5027ad8dbde2b197cfdb9c5148e0ff94351c50/src/MoveBG/MapObjBlock.cpp):
  começa a desmoronar 40 quadros depois do primeiro pisão, encolhe com a
  colisão, some por 400 quadros e volta. As seis gravações de
  [Coro Ex5](../benchmarks/sunshine_coro_ex5_sand_20261129.json) e
  [Mam Ex0](../benchmarks/sunshine_mam_ex0_sand_20261129.json) foram refeitas ou
  revalidadas. Faltam partículas, som, a animação de volta, a checagem de
  distância do bloco encolhido e o registro de colisão limitado pelo sensor.

### Defeitos de importação confirmados em 27 de novembro
- **Monte Ex0: arremesso dos Piantas portado em 28 de novembro.** Velocidade,
  ângulo, a virada para quem conversa, os limites de conversa do
  `npcnormal.prm` e o voo de `thrownDowning` vêm da fonte e do disco, e a
  [primeira visita](../benchmarks/sunshine_monte_ex0_throws_20261129.json) foi
  concluída. A conversa é representada pelo botão de ação: faltam a caixa de
  diálogo, o ângulo de aceitação, a recusa, o tempo de virada, a colisão do
  corpo do NPC e os Piantas que não arremessam.
- **Rico Ex1: poste importado em 28 de novembro.** O `PoleNormal` em
  (-39, 47, -35) usa a altura de 16 m lida da cena e o raio de 0,1 m da tabela
  de colisão, e a [primeira visita](../benchmarks/sunshine_rico_ex1_pole_20261128.json)
  foi concluída. Por padrão, escalada, deslize e salto de saída mantêm o
  controlador de referência para preservar a rota verificada; em 6 de dezembro
  de 2026 a opção `--source-sunshine-pole` (`sunshine_pole: true`) portou
  `TMario::barWait` e `TMario::barClimb` de `doldecomp/sms` (`MarioSpecial.cpp:22-175`,
  `MarioInit.cpp:708-712`: subida a `mClimbSp=0,035` / `1,344 m/s`, rotação
  `mRotateSp=3,0`, salto automático no topo `MARIO_STATUS_JUMP`, descida
  acelerada `mStickV / 512` e soltura a `<= 1 m`, validado em
  `tests/sunshine_controls.rs`). Falta calibração no Dolphin e regravação de
  Rico Ex1 com a opção ativa.

### Demais lacunas

- Portar lamp traps, objetos de onda e os demais atores de jogabilidade
  ainda não implementados, conforme os diagnósticos de cada cena.
- Calibrar RideCloud no jogo original: o adaptador implementa crescimento por
  água, afundamento, colisão durante a descida e trilhos lineares/curvos; ainda
  usa o raio de spray de referência e o suporte do jogador do simulador.
  A perda de apoio ao caminhar em subida foi corrigida; o
  [diagnóstico de 24 controles candidatos](../benchmarks/cloud_support_probe_20261122.json)
  conseguiu crescer a primeira nuvem mantendo apoio, mas não concluiu a missão.
- Completar ramificações e splines das outras famílias de trilhos, filtragem de contato,
  culling, animações e transformação exata dos atores móveis.
- Completar IA dos inimigos, reações à água e estados restantes do jogador.
- Completar nado e braçadas, os modos de capacete e a animação de afogamento;
  calibrar a profundidade da cabeça e a temporização com o jogo original.
  O [adaptador de ar](../benchmarks/sunshine_air_20261123.json) já implementa
  consumo/recuperação, dano/coleta submersos e morte/respawn, usando o topo da
  esfera de colisão e os controles nativos de 30 Hz. Em 6 de dezembro de 2026 a
  opção `--source-sunshine-swim` (`sunshine_swim: true`) portou `TMario::checkSwimJump`,
  `swimPaddleStart` (`mPaddleSpeedUp=0,3`, `mPaddleJumpUp=1,0`) e `swimUp`
  (`mFloatUp=2,0`) de `doldecomp/sms` (`MarioSwim.cpp:95-282`), validados em
  `tests/sunshine_controls.rs`. Faltam modos de capacete, animação de afogamento
  e calibração no Dolphin.
- Reproduzir o gerenciador/partículas de água: emissão, quantidade de emissores,
  recorte, colisão e integração com os atores.
- Calibrar a conversão para 120 Hz, rocket, impulso/recuo, recarga, sequência de
  saltos, mergulho e deslizamento na parede com trajetórias do jogo.
- Completar desbloqueios dependentes do save, lançamento de itens, regeneração
  de caixas, animações de portas e estados de equipamento.
- Completar a sequência original de ativação das moedas vermelhas: animação do
  botão, atraso do evento e regras de imunidade/expiração dos itens. A
  [duração nominal](../benchmarks/sunshine_red_coin_timing_20261123.json) já está
  confirmada por fonte primária, incluindo o padrão de 10 s para valor zero.

Auditoria dos atores sem porte nas 20 cenas importadas (2 de dezembro de 2026, a partir de
`import_report.unmapped_actor_counts`). São só aparência, sem efeito no jogo: grama, câmera de espelho,
poluição, céu, passarinhos, efeitos de água e fogo, vapor, placas de NPC e modelos de sol e pôr do sol.
`WaterRecoverObj` consta da contagem, mas já é importado como ponto de recarga. Os que mexem na jogabilidade
e continuam fora, com a cena e a fonte (`doldecomp/sms`):

| Ator | Cenas | O que falta |
| --- | --- | --- |
| `HamukuriLauncher` e `HamuKuri` / `HaneHamuKuri` | Coro Ex4 (2), Monte Ex0 (4), cursos principais | portado em 5 de dezembro sob `--extra-actors` (`src/sim/sms_enemies.rs`, `doldecomp/sms` `launcher.cpp`/`hamukuri.cpp`: spawn periódico a 180 quadros até 3 ativos, destruição em 5 hits de água, perseguição em 8 m, `Jitabata` por 200 quadros sob FLUDD e derrota por pisão); faltam caminhos em grafo, moedas largadas, animações e calibração no Dolphin |
| `TobiPukuLaunchPad`, `MoePukuLaunchPad`, `TabePuku` e seus gerenciadores | Dolpic Ex0, Coro Ex6, Mare Ex0 | `TTobiPukuLaunchPad` / `MoePukuLaunchPad` / `TTobiPuku` e `TTabePuku` portados em 6 de dezembro sob `--extra-actors` (`src/sim/sms_enemies.rs`, `doldecomp/sms` `tobiPuku.cpp:67-336` e `TabePuku.cpp:49-530`: disparo periódico a 300 quadros, gravidade `0,2`, 3 quiques a `0,8×`, vida `200` quadros e derrota por FLUDD; perseguição de `TTabePuku` em território de `10 m` com atrito `0,95` e raio `1,3 m`, validados em `tobi_puku_pad_launches_bouncing_fish_and_tabe_puku_chases_within_territory`); faltam gerenciadores em grafo, animação de mordida/arrasto e calibração no Dolphin |
| `SamboHead`, `SamboFlowerManager`, `HanaSamboManager` | Dolpic Ex3, Coro Ex0 | `TSamboHead` e `THanaSambo` portados em 6 de dezembro sob `--extra-actors` (`src/sim/sms_enemies.rs`, `doldecomp/sms` `hanasambo.cpp:542-1545`: `Hide`/`Attack` a `8 m`/`10 m`, preparo de 20 quadros + salto de perseguição, investida de `THanaSambo` a `2 m` / 30 quadros + congelamento por FLUDD, arremesso `behaveToWater` e derrota ao colidir contra parede `TNerveSamboHeadHitWall`, validados em `sim::sms_enemies::tests`); faltam flores/moedas (`SamboFlowerManager`), animações e calibração no Dolphin |
| `Yumbo` | Dolpic Ex3 (2) | inimigo |
| `FishoidA` a `D`, `SurfGeso*` | Dolpic Ex0, Mare Ex0, Rico Ex0 | peixes e lulas de surfe |
| `MapObjFloatOnSea` | Dolpic Ex0, Mare Main (`mare0`) | portado em 5 de dezembro sob `--extra-actors` (`src/sim/float_on_sea.rs`, `doldecomp/sms` `MapObjFloat.cpp`/`MapObjBlock.cpp` `TLeanBlock`/`MapObjWave.cpp`: tabela de 11 modelos `param_table[]`, inclinação por peso fora do centro + retorno elástico, ondas `0,02`/`0,03` rad/quadro e afundamento no pouso); faltam fase inicial aleatória, partículas de onda e calibração no Dolphin |

Nenhum desses está nas rotas gravadas de hoje; em 5 de dezembro de 2026 a opção `--extra-actors` de `tools/import_sunshine.py` passou a usar os novos adaptadores nativos de fonte para `MapObjFloatOnSea` (`float_on_sea`, `TLeanBlock` + `TMapObjWave`), `HamuKuri`/`HaneHamuKuri` (`sms_hamukuri`) e `HamukuriLauncher` (`sms_hamukuri_launcher`), além de marcadores de referência para `SamboHead`, `Yumbo`, `TabePuku`, `TobiPukuLaunchPad` e `MoePukuLaunchPad` (desligada por padrão nos cursos secretos para preservar as 42 rotas verificadas; ativa nos 9 cursos principais `levels/sunshine_*_main.json`). Calibração em trajetórias reais de Sunshine no Dolphin segue aberta (sem savestates locais de Sunshine).

Os três barcos de fruta de Dolpic Ex0 foram portados em 3 de dezembro de 2026: ficam ancorados (o grafo é
`(null)`), seguem a inclinação do mar e balançam quando o Mario sobe ([regras](IMPORT_SUNSHINE.md#fruit-boats)).
Falta medir no jogo, sortear a fase das ondas (hoje começa em zero), o movimento de barcos em trilho real e as
boias.

O escorregão do Mario `sunshine` parado em rampas (0,08 m/s a 15 graus) e a corrida em rampas foram portados
em 3 de dezembro de 2026 pelas regras `waitProcess`, `walkProcess` e `doRunning` do código original: antes, a
gravidade segurava o Mario na subida (1,9 m/s a 30 graus, quase parado a 40). Depois vieram o deslizamento nos
pisos do tipo 1 e nos escorregadores, o mergulho e o deslize de barriga, o tombo na parede e a descida de até 1 m
em desníveis ([regras](IMPORT_SUNSHINE.md)), ligados em todas as fases do Sunshine, com as rotas que mudaram
refeitas ([relatório](../benchmarks/sunshine_moves_20261203.json)). O `squatSlipping` do código original não é
alcançável (nenhum caminho define o estado). A mudança custa velocidade no Sunshine: com controles
aleatórios, seis fases medidas dão de 1% a 10% menos passos por segundo, e as medidas de outros perfis não
mudaram além do ruído. Continuam diferentes do original: o choque com a parede correndo a
mais de 12 m/s (`running()`, condição não esclarecida), agarrar objetos com o mergulho, a beirada pendurada na
descida (`checkDescent`), a aceleração do tipo de piso 2, que nenhuma fase importada usa; e nada disso foi medido
no jogo. Os perfis `mario64`, `mario64_ds` e `galaxy` sem as respostas medidas também escorregam parados em rampas
(0,8 m/s a 15 graus).

Dolpic Ex4 coleta a oitava moeda vermelha no controle 1.620 e o Shine no
1.658. Em Dolpic Ex0, a centésima moeda chega no controle 5.881 e o Shine
no 6.472. Coro Ex6 e Mam Ex1 completaram a coleta de moedas desde a entrada
e permanecem jogáveis ao fim do replay. Os quatro percursos passaram nas
oito sementes de cada build testado, com saúde cheia e zero mortes.
[Rotas com FLUDD](../benchmarks/sunshine_aimed_spray_routes_20261126.json).
[Dolpic Ex0](../benchmarks/sunshine_dolpic_ex0_hundred_coins_20261126.json).

## 5. TTC do Nintendo DS

- Completar e validar os estados originais das estrelas prateadas. O salto seco
  nominal e o atraso de coleta já estão implementados; direção horizontal,
  colisão, coleta e recuperação usam adaptações de referência. Água, CLPS,
  marcadores, Yoshi, sensores, animações e save continuam incompletos; ver
  [limites do adaptador](IMPORT_DS.md#silver-star-runtime-adapter). Luigi
  coleta as cinco estrelas prateadas e a estrela final nos três relógios.
  No relógio rápido, são 5.390 controles no Windows GNU e 5.720 no Linux GNU,
  com gravações próprias. [Replay do relógio parado](../benchmarks/ttc_ds_luigi_star_7_stopped_20261126.json),
  [lento](../benchmarks/ttc_ds_luigi_star_7_slow_20261126.json) e
  [rápido](../benchmarks/ttc_ds_luigi_star_7_fast_20261126.json).
- Completar as interações do Thwomp: ovos de Yoshi, Mega, clipping/wake,
  esmagamento/dano e contato originais e efeitos (o ciclo e a ordem dele no RNG
  [batem com o jogo](IMPORT_DS.md#compared-with-the-game-4-december-2026)). A
  [malha própria e o ciclo nominal sem gatilho](../benchmarks/ds_thwomp_20261124.json)
  estão implementados, com apoio pela física de referência. A estrela 4
  tem oito provas condicionadas à semente em cada um dos três relógios.
  [Percursos com o relógio parado](../benchmarks/ttc_ds_thwomp_stopped_seed_plans_20261126.json).
- Os dois [Amps](IMPORT_DS.md#amps-4-december-2026) foram portados em 4 de dezembro
  (órbita, contato e choque, iguais ao jogo nas gravações) como opção
  `--amps` do importador, desligada na fase até as rotas serem refeitas.
- A [mira e os projéteis do Flame Chomp](IMPORT_DS.md#flame-chomp-4-december-2026)
  estão disponíveis com `--flame-chomp`. A corrida, o pulo e o dano da queimadura
  em piso plano foram conferidos em três gravações, incluindo a entrada sem
  pulo no piso de classe 1. Em 5 de dezembro a queimadura na rampa de 19,38° do
  TTC (subindo e descendo) também foi conferida no DeSmuME
  ([captura](../benchmarks/ds_slope_burn_ceiling_moving_20261205.json)),
  corrigindo o pouso atrasado em rampa (`ds_drive.rs`, 0/32 divergências de
  estado/vida e erro máximo de 1,75 unidade DS em Z). Faltam validar água rasa,
  dano sem boné, interação com Yoshi e Mega,
  recorte pela câmera e rotas com a opção ligada.
- O [Enemy Switch/Spawner reutilizável](IMPORT_DS.md#enemy-switch-and-spawner-4-december-2026)
  de TTC está disponível com `--enemy-spawners`. A gravação confirma disparo,
  contagem do pavio, detonação e rearme. Faltam calibrar terreno, dano,
  transporte, interações com Yoshi, recorte pela câmera e rotas com a opção ativa.
- A [patrulha, perseguição, o arremesso e a pausa do Heave-Ho](IMPORT_DS.md#heave-ho-throw-4-december-2026)
  estão disponíveis com `--heave-ho-motion`. Faltam calibrar o contato com o
  corpo do ator e com terreno irregular, o recorte feito pela câmera, a ordem
  global do RNG e as animações. A opção segue desligada na fase até as rotas
  serem verificadas.
- A [colisão da placa em repouso](IMPORT_DS.md#sign-post-collision-4-december-2026)
  foi comparada com o jogo e está disponível na opção `--signs`. Ainda faltam
  diálogo, pisão, transporte, quebra e reaparecimento, além da validação das
  rotas com o colisor ativo. Em 5 de dezembro de 2026 uma
  [auditoria pareada dos 21 percursos canônicos de relógio fixo](../benchmarks/ds_ttc_optin_actors_audit_20261205.json)
  (18 rotas independentes de semente em 4/4 sementes + 3 rotas de `star_4` na semente 0)
  mediu cada flag opt-in: `--enemy-spawners` passa **18/18** sem regressão, `--flame-chomp`
  passa **17/18** (apenas 1 rota diverge), `--signs` passa **1/18** (a placa na entrada
  intercepta a saída canônica), e `--amps`/`--heave-ho-motion`/combinado passam **0/18**
  por ativarem `ds_motion`.
- Relógio aleatório do DS: em 2 de dezembro o nível ganhou as variantes
  `star_N_random` e `hundred_coins_star_N_random`, com os oito mecanismos
  executando o método `Behavior` de cada ator a 30 Hz, conferidos contra um
  oráculo independente (230.400 comparações sem diferença). Em 4 de dezembro os
  mecanismos e o Thwomp foram [comparados com o jogo no emulador](IMPORT_DS.md#compared-with-the-game-4-december-2026)
  nas quatro configurações, atualização por atualização, e a opção
  `ds_measured_clock` passou a reproduzir a ordem dos atores no gerador e o
  arredondamento do êmbolo; ela está desligada em todas as fases até as rotas
  serem refeitas. Faltam o corte dos tapetes fora da tela (nenhum foi visto
  atualizando) e uma política única entre sementes. Em
  5 de dezembro as cinco missões restantes no relógio aleatório (estrelas 1, 2,
  4, 5 e 7, 40 trajetórias por semente com Luigi, vida 8/8 e zero mortes) foram
  buscadas e verificadas 8/8 sem ajuste no Windows GNU e 8/8 com realimentação
  no Windows MSVC
  ([Cage](../benchmarks/ttc_ds_random_cage_seed_plans_20261205.json),
  [Star 2](../benchmarks/ttc_ds_random_star2_seed_plans_20261205.json),
  [Thwomp](../benchmarks/ttc_ds_random_thwomp_seed_plans_20261205.json),
  [Bars](../benchmarks/ttc_ds_random_bars_seed_plans_20261205.json) e
  [Silver Stars](../benchmarks/ttc_ds_random_silver_seed_plans_20261205.json)),
  zerando os objetivos terminais sem replay canônico da Seção 1 (126/126).
  Em 12 de dezembro, após corrigir o arredondamento das rotações, as 112 rotas
  aleatórias e 24 fixas chegaram ao objetivo no passo gravado, sem realimentação,
  em Windows GNU e Ubuntu via WSL. Os registros normalizados de posição e
  velocidade coincidiram a cada passo. [Método e limites](MUNDOS_JOGAVEIS.md).
  [Relógio aleatório do DS](IMPORT_DS.md#random-clock-2-december-2026).
- Máquina de movimentação do DS: em 4 de dezembro o parado, andar, meia-volta,
  agachar e deslizar, rastejar, pulos, salto longo, cambalhotas, quedas, pousos,
  paredes (deslizar, pulo na parede, encostar e empurrar, e a trombada do salto
  longo com a queda e o levantar) e rampas (ganho e perda ao andar, escorregões
  sentado e de barriga, pulo cortado morro acima) foram portados para Mario, Luigi,
  Wario e Yoshi, com os fatores, o giro de Luigi, o pulo na parede de Wario e a
  agitação de pernas de Yoshi, e batem com o jogo em 32.480 controles gravados. A opção `ds_motion` está desligada em todas as fases,
  então as rotas não mudaram. Com ela ligada na Tick Tock Clock, as rotas do
  Mario deixam de terminar e precisam ser buscadas de novo. O importador
  oferece as [classes de piso](IMPORT_DS.md#floor-classes) da geometria estática
  e dos nove tipos de mecanismos com colisão, do Thwomp e da placa opcional.
  Em 5 de dezembro foram conferidos no DeSmuME o teto baixo (`HasLowCeiling`:
  mantém agachado em `<= 150,0` unidades DS e levanta em `>= 150,1`, batendo com
  `CEILING = 0x96000` em `ds_drive.rs`) e a classe de piso 1 em movimento na
  engrenagem `CT_MECHA06` e no cubo `CT_MECHA01`
  ([captura](../benchmarks/ds_slope_burn_ceiling_moving_20261205.json)). Faltam
  agarrar a borda pelas regras do jogo, o encaixe da classe 1
  (`func_ov002_020c231c`) e o piso das pistas de escorregar.
  [O que foi portado](IMPORT_DS.md#the-movement-states-ported-4-december-2026).
- Completar IA dos inimigos e os demais estados do jogador do DS.
- Completar estados de bonés, blocos e Power Flower, sensores e temporizadores;
  as interações disponíveis são de referência.
- Implementar parada de mãos nos postes e demais estados/animações originais.
- Completar CLPS: atrito, som, água, câmera e reações precisas a morte/queimadura.
- Comparar no DS a ativação e o contato dos mecanismos e as engrenagens,
  plataformas, tapetes e elevadores que os relógios fixos ainda movem por
  adaptadores. As máquinas de estado da mão, dos cubos, dos pêndulos e dos
  êmbolos já [batem com o jogo](IMPORT_DS.md#compared-with-the-game-4-december-2026)
  atualização por atualização. [Mecanismos](IMPORT_DS.md#routes-after-the-pound-and-the-source-clocks).
- Validar o lançamento, o pouso, a coleta da estrela de 100 moedas e os estados
  de câmera e save no jogo original. As 21 variantes de 100 moedas com
  relógio fixo passam em oito sementes por runtime testado. No Linux GNU, as rotas lentas e
  rápidas usam correção de controles.
  [Evidências de coleta](IMPORT_DS.md#objectives-and-mission-filters).
- A Princess's Secret Slide do DS (`levels/sm64ds_pss_slide_original.json`) foi resolvida em 5 de dezembro de 2026: `tools/import_sm64ds_slides.py` agora resolve IDs locais de arquivos NARC (`0xC000 | narc_file_id`), localizando o descritor em **Overlay 37** (`ARCHIVE/vs3.narc`), com entrada genuína (`grounded = true`) e todas as **50 moedas amarelas** (`star_filter == 1`). Faltam calibrar a física exata de escorregador DS e o destino decodificado da ROM.

## 6. TTC N64 e outros níveis importados

- Generalizar a estratégia de TTC aleatório para outras missões e medir uma
  tentativa única por semente. Em Roll into the Cage, o feedback com novas
  tentativas e esperas fixas permitiu 8/8 nas sementes 16–23, em 15 tentativas.
  [Resultados por semente](../benchmarks/ttc_n64_random_cage_held_out_20261128.json).
  A mesma estratégia passou 8/8 em The Pit and the Pendulums nas sementes
  24–31. Em Timed Jumps on Moving Bars, as oito sementes 24–31 têm replays
  completos com as duas estrelas, após busca guiada, esperas em estados de
  apoio ou feedback. Ainda falta validar um controlador em tentativa única
  e estender a cobertura para outros objetivos e sementes.
  [Resultados por missão](../benchmarks/ttc_n64_transfer_variants_20261128.json).
- Completar ordem de consumo do RNG, culling, inimigos e estados originais do
  jogador. O RNG atual cobre os mecanismos portados, não o jogo inteiro.
- Completar interações, loot, caixas, postes e atores ainda parciais.
- Lethal Lava Land: o interior do vulcão (estrelas 5 e 6) foi importado em 4 de
  dezembro com o salto de lava, os elevadores, a parede que cai, o bloco com
  barras de fogo e os lança-chamas. Em 5 de dezembro: (i) as rotas desde o início
  para ambas as estrelas foram buscadas e verificadas 8/8 sem ajuste no Windows
  GNU e 8/8 com 0 controles ajustados no Windows MSVC, com vida 8/8 e zero
  mortes (`star_05` em 1.175 controles e `star_06` em 1.266 controles passando
  pelos dois elevadores quadriculados, [relatório](../benchmarks/sm64_lll_volcano_routes_20261205.json));
  (ii) o contato com parede de lava (`lava_boost_on_wall`) foi conferido contra o
  `libsm64` em três casos de direção (`idle_after`, `away_after`, `into_after`)
  com erro 3D máximo de 0,000013 m (13 µm) em 45 controles aéreos após corrigir o
  arredondamento `f32` em `FAST = 9,6 m/s` ([comparação](../benchmarks/n64_volcano_lava_wall_20261205.json));
  (iii) os dois bullies pequenos (`bhvSmallBully`) e as duas bolas de fogo
  saltitantes (`bhvBouncingFireball`) foram portados sob `--enemies` no importador
  (`src/sim/sm64_enemies.rs`, desligados por padrão para preservar as rotas).
  Em 5 de dezembro (segunda onda): (iv) `n64_hurt_counter` (`0x880`, dreno em 12 quadros de `0x40` por controle, **0/16** divergências de vida bruta e fatias contra o `libsm64`), `n64_flame_burn` (`ACT_BURNING_JUMP`/`FALL`/`GROUND` para barras de fogo, lança-chamas e bolas de fogo) e `n64_slope_sliding` (`mario_floor_is_slippery` + `update_sliding`, `9,4356 m` vs `9,4447 m` em 30 controles alinhados numa rampa de 15° `SURFACE_VERY_SLIPPERY`, `max_downhill_diff_m = 0,0091 m` contra o `libsm64`, [comparação](../benchmarks/n64_slopes_and_hurt_20261205.json)) foram portados como opções em `PlayerPhysics`; (v) em 5 de dezembro (onda 4) a moeda amarela lançada pelos bullies ao cair na lava (`bully_spawn_coin` / `bhvMovingYellowCoin` de `bully.inc.c` e `moving_coin.inc.c`, coletável com +1 moeda e +1 vida) foi portada em `src/sim/sm64_enemies.rs` (`tests/lll_volcano.rs`), e a rota completa de `star_05` com `--enemies` foi buscada e verificada **8/8 sementes** com vida 8/8 e 0 mortes em 1.151 controles (`examples/sequences/sm64_lll_volcano_star_05_enemies.json`, junto de `star_06` 8/8 em 1.266 controles em [sm64_lll_volcano_enemies_routes_20261205.json](../benchmarks/sm64_lll_volcano_enemies_routes_20261205.json)). Continua em aberto a comparação do curso inteiro com atores móveis no jogo original. O salto de lava está ligado só nessa fase. Nos outros cursos do N64 a lava ainda causa o dano genérico.
  [Importação](IMPORT_COURSES.md#inside-the-volcano-of-lethal-lava-land-4-december-2026).
- Rainbow Ride: atores ausentes, incluindo Chuckya, Lakitus, Fly Guy, fire
  spitters, Amps, 1-ups e caixas. Em 8 de dezembro a busca nativa concluiu só a estrela 3
  (moedas vermelhas); as estrelas 1, 2, 4 e 5 seguem sem rota.
- Demais cursos N64: maquinaria específica, portas, warps, canhões, caixas de
  boné, estados de missão e comportamento original dos inimigos.
- Slides: calibrar a física. Em 8 de dezembro o explorador nativo (`mario-rl explore`)
  encontrou rota nos seis escorregadores, onde a busca genética de 28 de novembro achava três
  ([tabela de 8 de dezembro](TWO_TRACK_BENCHMARK.md#native-rust-mario-rl-explore-zero-route-sweep-twisty-trials-galaxy-all-6-n64ds-slides-rainbow-ride-n64-and-rainbow-cruise-ds),
  [tabela antiga](REACHABILITY.md)). São buscas, não políticas aprendidas.
- Importação generalizada de estágios DS e plataformas móveis de Rainbow Cruise (5 de dezembro de 2026): `tools/sm64ds_level_data.py` agora decodifica `path_node`/`path`, `levels/sm64ds_rainbow_cruise_original.json` importa **52 malhas dinâmicas** de plataformas/tapetes da ROM com adaptadores de movimento, e `tools/import_sm64ds_stages.py` descobre todos os **47 estágios soltos** da ROM e importou os **14 cursos principais restantes** (`levels/sm64ds_*_static.json`, 14/14 validados e apoiados em colisão/CLPS originais). Atores dinâmicos específicos de cada estágio e missões completas permanecem em aberto.
- Backend opcional libsm64: completar contratos ainda não suportados, incluindo
  transporte por esteira e regras próprias de eventos/coleção; ele não executa
  todos os scripts e atores do jogo nem fornece as físicas de DS/Galaxy/Sunshine.

O inventário registra **todos os arquivos de nível presentes**, suas variantes e
os diagnósticos disponíveis dos importadores. Esses diagnósticos precisam de
triagem: incluem efeitos visuais/metadados e podem conservar avisos de uma camada
de importação anterior a um adaptador posterior. Não são automaticamente uma
lista de atores de jogabilidade que ainda precisam ser implementados.

## 7. Aprendizado por reforço e transferência

Em Center, o PPO aprendeu a alcançar a chegada em 20/32 avaliações amostradas
a partir da escadaria final. O checkpoint dessa escadaria teve 0/16 a partir
da entrada com ou sem troca de 5% das ações gulosas. O treino separado desde
a entrada teve 0/4.099 conclusões de coleta e 0/8 na avaliação gulosa.
Um controlador híbrido usou 10.400 controles gravados desde a entrada
e deixou a chegada para a política amostrada, que concluiu 7/32.
[Protocolos e checkpoints](LEARNER_COMPARISON.md#center-of-the-universe-and-long-course-ppo-on-28-november-2026).
A continuação usa duas políticas para ativar o último lançador e chegar ao
alvo. Com início antes do voo, completou 9/16 no controle 8.425, 12/16 no
8.500 e 16/16 no 8.600. O treino BTR com exploração própria fez 0/16 na
avaliação desde a entrada. [Currículo e avaliação](LEARNER_COMPARISON.md#center-from-before-the-final-launch).
Em Sweet Sweet e Twisty Trials, PPO recorrente com estados exatos concluiu
16/16 avaliações gulosas a partir da última âncora dos percursos. As duas
políticas fizeram 0/16 desde a entrada em cada modo de avaliação.
[Resultados dos dois cursos](../benchmarks/galaxy_exact_anchor_ppo_20261128.json).

O [piloto de Rico Ex0 de 25 de novembro](../benchmarks/sunshine_rico_pure_rl_20261125.json)
já fornece conclusões aprendidas por PPO em uma cena importada curta: três
treinos do zero, 1.572.864 transições e avaliação dos três modelos finais.
No nível original, as decisões amostradas concluem 141/144 episódios nominais,
todos sem mortes, contra 21/144 das políticas iniciais sem treino. O modo guloso
faz 48/144: duas sementes de treino falham nessa condição. Com 10% de substituição
aleatória das ações, o modo amostrado faz 137/144. A grade completa tem 216 células
e 3.456 episódios, incluindo modelos sem treino e nível congelado/original.
O objetivo fica perto da entrada original, e as condições nominais podem se
repetir; os cursos longos, robustez entre treinos e transferência seguem abertos.
Esse objetivo já tinha replay canônico, portanto esse experimento não reduz os
objetivos sem comprovação. A melhoria aqui é a política aprendida.

O [controle BTR com orçamento igual](../benchmarks/sunshine_rico_btr_pure_rl_20261125.json)
também foi executado em três sementes, mantendo todos os modelos finais: 0/144
conclusões nominais no modo guloso. A [avaliação separada com NoisyNet](../benchmarks/sunshine_rico_btr_noisy_eval_20261125.json),
sem atualizar pesos nem aplicar epsilon de exploração uniforme, faz 54/144,
contra 16/144 dos modelos iniciais. A semente de treino 0 continua sem concluir.
As opções de avaliação desse modo foram implementadas e testadas; isso não
encerra a pendência de robustez nem o aprendizado dos cursos longos.

O [estudo de histórico do próprio comando](../benchmarks/rico_action_history_20261125.json)
acrescentou seis treinos PPO pareados, com 6.291.456 transições e os mesmos pesos
iniciais/tamanho de rede por semente. As entradas de histórico fazem 143/144
conclusões amostradas nominais contra 141/144 do controle com zeros; com 10% de
corrupção, 142/144 contra 137/144. No modo guloso o resultado é pior: 48/144 contra
96/144. A opção foi implementada e testada, mas permanece desativada por padrão.
Os 6.912 episódios incluem todos os modelos finais, baselines e falhas. Isso não
resolve a estabilidade determinística nem o aprendizado dos cursos longos.

A [comparação controlada de Twisty](../benchmarks/twisty_matched_20261122.json)
foi concluída: PPO/BTR, três sementes, um milhão de transições por execução,
mesmas tarefas/observações/ações/orçamentos e avaliação congelada. Todas as seis
políticas tiveram 0/16 conclusões gulosas. A [avaliação ampliada](../benchmarks/twisty_robustness_20261122.json)
teve zero conclusões nas 81 células testadas (1.296 episódios, incluindo PPO
amostrado e ruído de ações). Isso encerra esse experimento, não o aprendizado do
curso. Seus tempos de CPU incluem cargas concorrentes; não são comparação isolada
de hardware ou demonstração de superioridade de um algoritmo.

- Obter políticas de RL puro que concluam os cursos completos desde o spawn. Já há
  conclusões no simulador (abaixo), mas não em todos os cursos, nem com robustez medida entre
  sementes de treino, nem no jogo original.
- Fases secretas do Sunshine sem FLUDD: em 12 de dezembro, PPO sem rota humana conclui **as
  10** desde a entrada, em 100 episódios por fase, todas com o caminho achado pela própria política
  (13 de dezembro). Falta tornar robustas `coro_ex0` (47/100 sorteando), `sirena_ex0` (63/100) e
  `rico_ex1` (68/100), repetir com outras sementes e reavaliar com o simulador atual, que ganhou
  comportamento de inimigos depois das avaliações (`coro_ex5` tem inimigos).
  Em 12 de dezembro, o treinador ganhou a opção
  de manter o botão de pulo pressionado. Após 460.800 controles por fase com essa opção,
  os agentes de `rico_ex1` e `coro_ex4` tiveram zero vitórias em 32 episódios cada desde a entrada.
  [Registro](SUNSHINE_SECRET_PURE_RL.md).
- Chaos (SMG2) e Luigi's Purple Coins (SMG1) com o agente jogando sozinho, sem busca no simulador e
  sem copiar a partida achada pela busca. É o próximo objetivo pedido.
  Em 13 de dezembro, três rodadas de PPO no Chaos (cerca de 450 milhões de steps), sem busca nem
  demonstração, não completaram a fase. A melhor rede pegou 82 das 100 moedas usando a ação mais
  provável e 60 em média sorteando (16 episódios, limite de 120 s); no treino, partindo de estados
  salvos, chegou a 90. Dar mais recompensa às moedas que quase nenhuma partida pega não ajudou.
- Sweet Sweet: PPO com RND, sem restaurar estados, concluiu desde a entrada com 400 milhões de
  controles (64/64 guloso, que é uma trajetória repetida, e 95% amostrado), em uma semente.
  No Dolphin a política não passa dos primeiros metros: faltam calibrar saltos, queda e
  esteiras. [Registro](SWEET_SWEET_PURE_RL.md).
- Center, TTC N64 e Sweet Sweet têm clones GRU 16/16 gulosos de trajetórias achadas pelo próprio
  agente, mas 0/16 amostrado; isso é imitação da própria trajetória, não RL puro, e não é
  robusto ([seção 12.4](TWO_TRACK_BENCHMARK.md#124-two-phase-go-explore-solver-platformer54--sticky-random-phase-1-on-sweet-sweet--ttc-n64-7-december-2026)).
- Fases procedurais de moedas e estrela ([PROCEDURAL](PROCEDURAL.md)): um agente treinado em
  fases geradas, com plataformas móveis, blocos que somem, clones e estrela, pega 97% das moedas
  de fases inéditas e a estrela em 55 de 64 episódios, mas não conclui Chaos nem SMG1 (cerca de
  14 de 100 e 5 de 150 moedas). Falta: repetir com mais sementes (há um treino por política),
  obter uma política que conclua sem busca e testar a física variada no Dolphin (não testado).
  Com a busca, o agente especializado em variações do Chaos conclui o Chaos em 94,5 s e o SMG1,
  com a estrela, em 98,4 s (uma busca por caso, 12 de dezembro); o agente `full` conclui só o
  SMG1, e as paradas intermediárias não ajudaram. No [piloto de treino misto](../benchmarks/training_review_20261212.json),
  a média no Chaos passou de 26,28 para 25,81 moedas em 32 episódios por agente.
  Ainda falta demonstrar melhora de transferência.
- Luigi's Purple Coin Chaos: concluída desde o início em 102,47 s (limite de 120 s, 2 de dano)
  por uma política que anda até uma moeda mais uma busca no simulador que escolhe a ordem.
  Falta uma política que a conclua sem a busca: a rede que imita essa execução faz 1/1 gulosa e
  0/16 amostrada, e no SMG1 pega 0 moedas. Já o agente de alvo com a busca, sem treino novo,
  conclui o Purple Coins do SMG1 em 101,47 s (limite de 180 s, sem dano); a rodada não foi
  conferida no Dolphin. Os treinos anteriores com mapa viam um mapa errado
  (moedas sumiam a 1,55 m; o simulador coleta a 1,0 m, já corrigido).
  [Registro](TWO_TRACK_BENCHMARK.md#luigis-purple-coin-chaos-completed-go-to-coin-policy-and-simulator-search-11-december-2026).
- Obter conclusões do tutorial sem mortes de forma estável entre treinos e sob
  perturbações. O [novo piloto de RL puro](../benchmarks/tutorial_pure_rl_20261123.json)
  conclui `main` em 16/16 avaliações gulosas nominais sem mortes; `coin_route`
  também faz 16/16, com três respawns por episódio no arquivo original.
  A grade original soma 288/288 em `main` e 195/288 em `coin_route`, incluindo
  decisões amostradas e ruído de ações. Há uma semente de treino por tarefa;
  isso não resolve os cursos importados dos jogos nem estabelece robustez geral.
  A [comparação do campo de alvo](../benchmarks/tutorial_goal_contract_20261123.json)
  preserva essa avaliação padrão e verifica uma opção que fornece o destino final
  usado no treino: os mesmos checkpoints fazem 16/16 nominais gulosos, sem mortes,
  em ambas as tarefas. As falhas amostradas/com ruído permanecem; o adaptador
  depende de um alvo explícito conhecido, e não é percepção apenas por pixels.
  A [extensão para três sementes de treino por tarefa](../benchmarks/tutorial_training_seeds_20261123.json)
  foi concluída: todos os quatro novos checkpoints finais foram avaliados em
  144 células / 2.304 episódios, sem seleção da melhor semente. `coin_route`
  tem 16/16 nominais gulosos sem mortes nas três sementes com o alvo explícito,
  mas `main` na semente 2 usa nove respawns nessa condição; falhas com ruído e
  decisões amostradas continuam. Isso demonstra dependência da semente e não
  encerra a pendência de robustez.
  A [ablação de ruído no treino de 24 de novembro](../benchmarks/tutorial_action_noise_20261124.json)
  também foi concluída: seis novos modelos, 6.291.456 transições e 324 células /
  5.184 episódios, sem excluir checkpoints finais. Há melhora em algumas contagens
  amostradas com perturbação, mas piora gulosa nominal: as três políticas treinadas
  com 10% de substituição falham no nível congelado sem ruído. Respawns no mapa
  original podem recuperar a conclusão; o estudo não demonstra benefício uniforme
  nem resolve a estabilidade sem mortes.
- A reavaliação dos checkpoints históricos selecionados está registrada no
  [relatório](LEARNER_COMPARISON.md#historical-checkpoint-reevaluation): três
  vetoriais e três de pixels legíveis, todos sem conclusões desde o spawn. O
  arquivo antigo `btr_pixels_84_v2.pt` está truncado e não tem outra cópia,
  conforme informado pelo usuário; seus pesos ausentes não foram inventados.
- Ampliar os experimentos de aprendizado para currículos, recorrência, sensores
  e pixels em cursos completos; a comparação finita acima não os resolveu.
- Demonstrar utilidade dos currículos/recompensas ainda sem avaliação controlada.
  Em 5 de dezembro de 2026 uma [avaliação controlada de `AnchorCurriculum`](../benchmarks/anchor_curriculum_eval_20261205.json)
  (3 sementes PPO com vs. sem `AnchorCurriculum` em `tutorial.json`, avaliadas estritamente
  do spawn) elevou a conclusão amostrada nominal de `16/48` (`[0, 16, 0]`) para `48/48`
  (`[16, 16, 16]`), mas manteve `0/48` no modo guloso sem ruído e `85` mortes/respawns em 48 episódios;
  validação em cursos importados longos sem waypoints autorais continua aberta.
- Treinar e avaliar políticas de pixels em cursos completos. Tutorial curto
  resolvido não equivale a curso completo.
- Completar o adaptador de observações/câmera/controles do emulador e calibrar
  controles relativos à câmera; então testar transferência para o jogo original.
- Manter RL puro separado de demonstrações e imitação. Os resultados históricos
  de imitação são preservados, mas não constituem a entrega atual.

## 8. Métricas, engenharia e documentação

A [amostra de treinamento completo CPU/CUDA](../benchmarks/learner_device_workload_20261122.json)
foi executada: quatro treinos vetoriais, incluindo coleta, transferências,
inferência, replay/rollouts, atualizações e checkpoints. Cada um usou 65.536
transições e terminou com 0/16 conclusões gulosas. A máquina continuava ocupada;
esses tempos não isolam ganho do hardware nem medem treinamento de pixels.

- A rodada sob baixa carga de Center e Coro Ex5 foi medida após três amostras
  com CPU até 10% e GPU ociosa. O plano de energia e a temperatura da GPU
  foram registrados. Uma comparação que isole temperatura, frequência de
  CPU e carga de fundo ainda é necessária para atribuir ganhos ao hardware.
  [Tempos sob baixa carga](BENCHMARKS.md#measured-low-load-baseline).
- Simulação na GPU ([GPU](GPU.md)): o laço de PPO e o Python agora dominam o tempo de treino
  (ganho total de 2,5 a 3 vezes). CPU e GPU arredondam de forma diferente, então uma rota achada
  na GPU deve ser reproduzida na CPU. Em 12 de dezembro, as nove execuções no laboratório
  plano chegaram à meta de 80% nos dois modos de avaliação. Com 512 ambientes, as medianas
  foram 31,23 s na CPU, 12,96 s com a rede na GPU e 15,54 s com rede e simulação na GPU.
  Falta medir esse tempo em fases longas. [Método e limites](GPU.md#measuring-time-to-a-goal).
- Três treinos de 10 de dezembro caíram com "CUDA illegal memory access", com outro treino na
  mesma placa em pelo menos dois casos. As duas execuções monitoradas de Coro Ex4
  passaram dos pontos de falha com apenas um processo Python na GPU. A execução de
  Sirena Ex1 com 820 atualizações também terminou, mas dividiu a placa. Um teste separado
  nessa fase, com 4.096 ambientes na GPU, concluiu 54.001.664 controles sem outro processo
  Python detectado na placa. [Resultados](GPU.md#stress-test-results-on-12-december-2026). A causa histórica
  continua sem confirmação. Em caso de recorrência, preservar o registro do
  [monitor externo](GPU.md#diagnosing-a-training-crash) e o arquivo `cuda_trace.jsonl`.
- A restauração de 256 ambientes em 16 grupos na CPU caiu de 77,84 para 14,31 ms
  na mediana. Falta medir o impacto no tempo total da busca e do treino.
- Medir o custo restante das malhas móveis em cursos completos e durante treino.
  O cache da posição e da rotação dos blocos de areia acelerou os testes curtos
  de Mam Ex0 e Coro Ex5 em Windows GNU e Ubuntu GNU. Os replays das duas fases
  preservaram o comportamento de colisão e a conclusão nos casos testados.
  [Medições do cache e replays pareados](BENCHMARKS.md#sand-block-pose-cache-on-28-november-2026).
- A CI hospedada não passa desde 5 de dezembro: depois de duas falhas de teste nesse dia, as
  execuções conferidas nem começaram, por pagamento ou limite de gastos da conta do GitHub. Falta
  resolver a cobrança e rodar a verificação no código atual ([CI](CI.md#hosted-runs-since-5-december-2026)).
- Escolher threads e lote pela tarefa real; 32 threads não foi a melhor opção
  nas medições atuais.
- Ampliar cobertura com assets/revisões e trajetórias originais. Testes que
  precisam de ROMs locais continuam condicionais quando elas estão ausentes.
- Revisar manualmente afirmações narrativas e referências externas. O CI verifica
  estrutura e evidências selecionadas; não prova toda frase nem cada site.
- Atualizar este inventário, o roadmap e os fingerprints a cada nova conclusão.
  Não retirar pendências apenas porque uma tentativa foi executada.

## 9. Melhorias adicionais agora solicitadas

- Otimizar e medir rasterização na GPU em lote; texturas, sombras e câmeras
  originais continuam abertas. Em 5 de dezembro de 2026 foi adicionada a C ABI nativa
  `mrl_scene` (exportação paralela em Rust de triângulos já recortados no plano próximo e
  iluminados, sem JSON/Python) acoplada ao rasterizador CUDA por bins de tamanho
  `GpuBatchRenderer` (`python/mario_rl/gpu_scene.py`, paridade exata bit-a-bit no tutorial
  e >99% em ±2/255 nas demais cenas, `tests/test_gpu_scene.py`), integrado como
  `--pixel-backend cuda` (mantendo o antigo rasterizador via JSON como `cuda-reference`)
  em `BatchPixelSource`, `RLTask`, `train_ppo_pixels.py`, `train_btr_pixels.py` e
  `train_learner_comparison.py`. No
  [benchmark nativo vs. CUDA](../benchmarks/gpu_scene_raster_20261205.json) (`64×64` cinza,
  RTX 4070), o novo backend CUDA atinge `1.863–3.292 fps` em `n=64` e `5.654–11.556 fps`
  em `n=256` (**11,6× a 57,3× mais rápido** que `cuda-reference`), embora ainda abaixo do
  rasterizador CPU Rust paralelo (`19.118–68.970 fps`), razão pela qual `native` continua
  como padrão. Também foi corrigida e exposta a opção opt-in `--avatar-visuals` (chevron
  ciano de direção elevado acima do corpo em `src/sim/render.rs`, desligado por padrão para
  preservar checkpoints legados). Texturas, sombras e câmeras originais continuam abertas.
- Medir políticas recorrentes e randomização visual em cursos completos. Em 5 de dezembro
  de 2026 um [estudo multi-semente de PPO por pixels + randomização visual](../benchmarks/pixel_ppo_visual_rand_20261205.json)
  (6 treinos em `sms_rico_ex0_original`, 131.072 transições/semente, avaliados do spawn)
  obteve `21/48` amostrado nominal (`[6, 15, 0]`) e `14/48` amostrado randomizado no treino
  nominal, contra `16/48` guloso nominal (`[16, 0, 0]`) e `8/48` amostrado randomizado com
  `--visual-randomization`, evidenciando conclusões reais por visão pura mas alta variância
  entre sementes e ausência de ganho uniforme sob randomização nesse orçamento. Cursos
  longos, recorrência e perturbações mais amplas continuam abertos.
- Sensores geométricos por raios em lote (`--obs lidar`, 120 valores): em 5 de dezembro de
  2026 uma [ablação controlada 3×2 em `sms_rico_ex0_original`](../benchmarks/lidar_ablation_20261205.json)
  (262.144 transições/semente, 384 episódios congelados do spawn) obteve `16/48` guloso nominal
  e `29/48` amostrado nominal com `vector` contra `0/48` guloso nominal e `27/48` amostrado
  nominal com `lidar` (menor variância amostrada `[8, 10, 9]` vs. `[12, 1, 16]`, mas sem
  ganho agregado e ~18% mais lento). Medição em cursos longos segue aberta.
- As ferramentas visuais de água, clones e recompensas foram implementadas e
  verificadas em Play. Modelagem e visuais originais continuam separados abaixo.
- A modelagem básica de colisão está implementada: primitivas, vértices/faces,
  extrusão, escala, seleção e desfazer, com teste de colisão nativa. Modelos,
  texturas, rigging e animações originais no editor continuam pendentes.
- Cursos principais de Sunshine e expansão para estágios DS (5 de dezembro de 2026):
  `tools/import_sunshine.py --main-courses` agora importa os **9 mundos/hub principais**
  (`levels/sunshine_*_main.json`, 9/9 validados e apoiados em colisão original), e
  `tools/import_sm64ds_stages.py` descobre todos os **47 estágios soltos** da ROM DS e
  importou os **14 cursos principais restantes** (`levels/sm64ds_*_static.json`, 14/14
  validados e apoiados). Em 12 de dezembro o [gerador de mundos jogáveis](MUNDOS_JOGAVEIS.md)
  acrescentou 23 versões locais, com patrulhas, interruptores, mecanismos móveis,
  62 objetivos de fase e 42 desafios de treino. Em 13 de dezembro todos os 23
  mundos receberam IA ativa de inimigos (`143/143` inimigos: `124` via
  `src/sim/actor_ai.rs` + `19` integradores dedicados), a verificação full-start
  sem mortes subiu de 5 para **8 mundos** (novas rotas em `sm64ds_desert_land_play`
  `star_2`, `sm64ds_snow_mt_play` `star_6` e `sm64ds_water_city_play` `star_4`,
  registradas em [playable_worlds_explore_20261213.json](../benchmarks/playable_worlds_explore_20261213.json)),
  foi adicionado o modo opt-in de HP autêntico do Galaxy (`3` HP / `-1` dano / `6` HP
  com `life_up`, via `PlayerPhysics.max_health` e `tools/import_galaxy.py --galaxy-health`)
  e a validação de `enemy.galaxy_ai.behavior` em `Level::validate()` zerou os warnings
  de compilação Rust. Faltam atores específicos restantes, chefes, eventos de história,
  transições de área, calibração quadro-a-quadro de poses (`src/sim/pose.rs`),
  políticas únicas robustas de RL nos relógios aleatórios do TTC e comprovação das
  demais trajetórias.
- A [release privada v0.1.0-preview.1](SDK_PREVIEW_0_1_0.md) foi publicada com
  os SDKs Windows/Linux e checksums, sem alterar o acesso ao repositório. A
  distribuição pública foi excluída por escolha do usuário. O
  [estudo observacional dos caches](CI.md#observed-cache-costs) foi concluído em
  15 jobs; o benefício causal de cache frio/quente não foi medido.
- Pipeline na GPU: o simulador, os raios, as observações e as imagens já rodam na GPU desde 10
  de dezembro, a partir do mesmo código Rust ([GPU](GPU.md)). A CPU continua como referência.
  O [PPO acelerado](GPU.md#accelerated-ppo) mantém os dados de coleta na placa e reinicia
  episódios no kernel. Com [coleta agrupada](GPU.md#grouped-collection-and-recovery),
  o Rust controla o laço vetorial e o Python aciona os gráficos CUDA. As metas progressivas
  reduziram a mediana de controles até o objetivo no laboratório. Em Coro Ex4, os dois modos
  terminaram sem vitória. A integração direta com o arquivo de exploração e o currículo
  reverso ainda está pendente.
- O editor foi refeito em 9 de dezembro (executar, pausar, parar, edição em tempo real, estilos
  de visualização e rotas gravadas no viewport; [EDITOR](EDITOR.md)). Já é possível acompanhar
  treinos, saltar entre eventos e ver onde o agente passa mais tempo. Em 12 de dezembro,
  o editor recebeu personagens articulados com pesos por vértice, montaria, sombras
  de contato, materiais por superfície e câmera com desvio de obstáculos. As
  representações ainda precisam de calibração com as capturas dos jogos.

## 10. Fase composta: desafio supremo

Pedida em 10 de dezembro: uma fase que junta Sweet Sweet, Center of the Universe, TTC N64 com o
relógio rápido e `rico_ex1`, nessa ordem de dificuldade estimada. Há um rascunho montado por
[`tools/build_supreme_challenge.py`](../tools/build_supreme_challenge.py): carrega, cada trecho
começa em pé, as três ligações chegam e a estrela final encerra o episódio.

- Demonstrar que dá para concluir; ninguém percorreu os trechos.
- Escolher a física. A fase tem um só perfil, e o rascunho usa o Mario do Galaxy e gravidade
  28 m/s² em tudo, o que muda a TTC e a `rico_ex1`.
- Conferir os postes da `rico_ex1` e o movimento dos mecanismos do relógio nesse perfil.
- Treinar só depois que um agente concluir cada trecho separado.

A luta original de Bowser permanece fora da solicitação.

Código concluído, testes aprovados e documentação atualizada não tornam esses
experimentos e reproduções automaticamente concluídos. A lista acima reúne as
lacunas conhecidas; erros ainda desconhecidos só podem ser descobertos por novas
medições e testes.
