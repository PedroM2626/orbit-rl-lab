# Pendências conhecidas do projeto

Esta é a lista consolidada: **há trabalho de implementação e validação em aberto**.
Uma funcionalidade só deve sair da lista quando houver implementação e evidência
adequadas. Tentativa de busca, caminho geométrico ou descoberta no arquivo de
exploração não contam como missão concluída nem como política de RL aprendida.

O escopo principal segue o [registro de conclusão](LEVEL_COMPLETION_PROGRESS.md):
Twisty Trials, TTC N64/DS, Center até a entrada de Bowser e os segredos de Sunshine.
A solicitação de 22 de novembro de 2026 inclui também as melhorias antes
opcionais e a expansão de níveis descrita abaixo. A luta original de Bowser
continua excluída. O inventário de 112 objetivos mantém o recorte original para
comparabilidade; ele não representa toda essa expansão autorizada.
Por decisão posterior do usuário, o repositório, os pacotes e a distribuição
de releases devem permanecer privados.

## 1. Objetivos e evidências que ainda faltam

Esta seção é gerada por `python tools/pending_work.py --write` e conferida no CI.
Os dados completos estão no [inventário](../benchmarks/pending_work.json).
As provas existentes valem para os personagens, sementes e bibliotecas registrados;
não demonstram conclusão com todos os personagens nem fidelidade ao jogo original.

<!-- pending-objectives:start -->
Há **112 objetivos com término definido** no escopo principal: **49** com gravação fixa verificada, **3** com planos distintos por semente e **60 ainda sem replay canônico verificado**.

### Cada objetivo ainda sem comprovação

| Arquivo | Variante | Missão |
| --- | --- | --- |
| `sms_coro_ex0_original.json` | `main` | Main Shine |
| `sms_coro_ex0_original.json` | `red_coins` | Red Coin Shine |
| `sms_coro_ex0_original.json` | `main_revisit` | Main Shine (return visit) |
| `sms_coro_ex2_original.json` | `red_coins` | Red Coin Shine |
| `sms_coro_ex5_original.json` | `main` | Main Shine |
| `sms_coro_ex5_original.json` | `red_coins` | Red Coin Shine |
| `sms_coro_ex5_original.json` | `main_revisit` | Main Shine (return visit) |
| `sms_dolpic_ex0_original.json` | `red_coins` | Red Coin Shine |
| `sms_dolpic_ex0_original.json` | `hundred_coins` | 100-Coin Shine |
| `sms_dolpic_ex4_original.json` | `red_coins` | Red Coin Shine |
| `sms_monte_ex0_original.json` | `main` | Main Shine |
| `sms_monte_ex0_original.json` | `red_coins` | Red Coin Shine |
| `sms_monte_ex0_original.json` | `main_revisit` | Main Shine (return visit) |
| `sms_rico_ex1_original.json` | `main` | Main Shine |
| `sms_rico_ex1_original.json` | `red_coins` | Red Coin Shine |
| `sms_rico_ex1_original.json` | `main_revisit` | Main Shine (return visit) |
| `sms_sirena_ex0_original.json` | `main` | Main Shine |
| `sms_sirena_ex1_original.json` | `main` | Main Shine |
| `sms_sirena_ex1_original.json` | `red_coins` | Red Coin Shine |
| `tick_tock_clock_original.json` | `star_02_slow` | The Pit and the Pendulums · clock slow |
| `tick_tock_clock_original.json` | `star_02_fast` | The Pit and the Pendulums · clock fast |
| `tick_tock_clock_original.json` | `star_02_stopped` | The Pit and the Pendulums · clock stopped |
| `tick_tock_clock_original.json` | `star_02_random` | The Pit and the Pendulums · clock random |
| `tick_tock_clock_original.json` | `star_03_random` | Get a Hand · clock random |
| `tick_tock_clock_original.json` | `star_04_slow` | Stomp on the Thwomp · clock slow |
| `tick_tock_clock_original.json` | `star_04_fast` | Stomp on the Thwomp · clock fast |
| `tick_tock_clock_original.json` | `star_04_stopped` | Stomp on the Thwomp · clock stopped |
| `tick_tock_clock_original.json` | `star_04_random` | Stomp on the Thwomp · clock random |
| `tick_tock_clock_original.json` | `star_05_slow` | Timed Jumps on Moving Bars · clock slow |
| `tick_tock_clock_original.json` | `star_05_fast` | Timed Jumps on Moving Bars · clock fast |
| `tick_tock_clock_original.json` | `star_05_stopped` | Timed Jumps on Moving Bars · clock stopped |
| `tick_tock_clock_original.json` | `star_05_random` | Timed Jumps on Moving Bars · clock random |
| `tick_tock_clock_original.json` | `star_06_random` | Stop Time for Red Coins · clock random |
| `tick_tock_clock_original.json` | `hundred_coins_slow` | 100-Coin Star · clock slow |
| `tick_tock_clock_original.json` | `hundred_coins_fast` | 100-Coin Star · clock fast |
| `tick_tock_clock_original.json` | `hundred_coins_stopped` | 100-Coin Star · clock stopped |
| `tick_tock_clock_original.json` | `hundred_coins_random` | 100-Coin Star · clock random |
| `ttc_ds_original.json` | `star_4_stopped` | Star-ID filter 4, clock stopped |
| `ttc_ds_original.json` | `star_7_fast` | Star-ID filter 7, clock fast |
| `ttc_ds_original.json` | `hundred_coins_star_1_slow` | 100 coins · Star-ID filter 1, clock slow |
| `ttc_ds_original.json` | `hundred_coins_star_1_fast` | 100 coins · Star-ID filter 1, clock fast |
| `ttc_ds_original.json` | `hundred_coins_star_1_stopped` | 100 coins · Star-ID filter 1, clock stopped |
| `ttc_ds_original.json` | `hundred_coins_star_2_slow` | 100 coins · Star-ID filter 2, clock slow |
| `ttc_ds_original.json` | `hundred_coins_star_2_fast` | 100 coins · Star-ID filter 2, clock fast |
| `ttc_ds_original.json` | `hundred_coins_star_2_stopped` | 100 coins · Star-ID filter 2, clock stopped |
| `ttc_ds_original.json` | `hundred_coins_star_3_slow` | 100 coins · Star-ID filter 3, clock slow |
| `ttc_ds_original.json` | `hundred_coins_star_3_fast` | 100 coins · Star-ID filter 3, clock fast |
| `ttc_ds_original.json` | `hundred_coins_star_3_stopped` | 100 coins · Star-ID filter 3, clock stopped |
| `ttc_ds_original.json` | `hundred_coins_star_4_slow` | 100 coins · Star-ID filter 4, clock slow |
| `ttc_ds_original.json` | `hundred_coins_star_4_fast` | 100 coins · Star-ID filter 4, clock fast |
| `ttc_ds_original.json` | `hundred_coins_star_4_stopped` | 100 coins · Star-ID filter 4, clock stopped |
| `ttc_ds_original.json` | `hundred_coins_star_5_slow` | 100 coins · Star-ID filter 5, clock slow |
| `ttc_ds_original.json` | `hundred_coins_star_5_fast` | 100 coins · Star-ID filter 5, clock fast |
| `ttc_ds_original.json` | `hundred_coins_star_5_stopped` | 100 coins · Star-ID filter 5, clock stopped |
| `ttc_ds_original.json` | `hundred_coins_star_6_slow` | 100 coins · Star-ID filter 6, clock slow |
| `ttc_ds_original.json` | `hundred_coins_star_6_fast` | 100 coins · Star-ID filter 6, clock fast |
| `ttc_ds_original.json` | `hundred_coins_star_6_stopped` | 100 coins · Star-ID filter 6, clock stopped |
| `ttc_ds_original.json` | `hundred_coins_star_7_slow` | 100 coins · Star-ID filter 7, clock slow |
| `ttc_ds_original.json` | `hundred_coins_star_7_fast` | 100 coins · Star-ID filter 7, clock fast |
| `ttc_ds_original.json` | `hundred_coins_star_7_stopped` | 100 coins · Star-ID filter 7, clock stopped |

### Variantes sem objetivo terminal

Estas variantes não entram na contagem de missões com estrela. A coleta exige todas as moedas ativas desde a entrada, sem morte, respawn ou sucesso terminal. Itens opcionais ficam fora desse critério.

| Arquivo | Variante | Tipo | Evidência |
| --- | --- | --- | --- |
| `sms_coro_ex6_original.json` | `collect` | Coleta sem Shine | Pendente |
| `sms_dolpic_ex3_original.json` | `collect` | Coleta sem Shine | Coleta verificada em 8 sementes |
| `sms_mam_ex1_original.json` | `collect` | Coleta sem Shine | Pendente |
| `tick_tock_clock_original.json` | `static_slow` | Inspeção de colisão | Inspeção nativa verificada em 8 sementes |
| `tick_tock_clock_original.json` | `static_fast` | Inspeção de colisão | Inspeção nativa verificada em 8 sementes |
| `tick_tock_clock_original.json` | `static_stopped` | Inspeção de colisão | Inspeção nativa verificada em 8 sementes |
| `tick_tock_clock_original.json` | `static_random` | Inspeção de colisão | Inspeção nativa verificada em 8 sementes |
<!-- pending-objectives:end -->

As quatro variantes de inspeção de colisão do TTC N64 passaram em oito sementes.
O teste executou 120 controles neutros desde a entrada, mediu o chão por raio
e verificou a presença dos 58 mecanismos de cada variante. No relógio parado,
as poses ficaram fixas. No aleatório, as oito sementes geraram poses distintas.
[Evidência da inspeção](../benchmarks/nonterminal_inspections.json).

Ainda falta demonstrar robustez de uma única estratégia nos relógios aleatórios:
os oito planos da Cage N64 foram pesquisados separadamente. A estrela 4 DS nos
relógios [rápido](../benchmarks/ttc_ds_thwomp_seed_plans_20261125.json) e
[lento](../benchmarks/ttc_ds_thwomp_slow_seed_plans_20261125.json) também usa oito
planos distintos por semente em cada relógio. Uma única entrada testada em cada
relógio concluiu só 1/8 das sementes do RNG do Thwomp. Isso não implementa
o relógio aleatório do DS nem demonstra uma política aprendida robusta. As missões já
verificadas também continuam sujeitas à calibração e ao aprendizado descritos
abaixo. Ausência de replay não significa impossibilidade de completar a missão.

Dolpic Ex2 agora tem um replay desde a entrada com as oito moedas vermelhas
e o Shine em 2.239 controles. A descida lateral parte do prefixo preservado
de 2.112 controles. As tentativas anteriores e os replays nos dois ambientes
Windows estão no [registro da conclusão](../benchmarks/sunshine_dolpic_ex2_red_coins_20261125.json).

Em Coro Ex4, a oitava moeda foi coletada 1.749 controles após acionar o botão.
O Shine foi coletado no controle 1.901. O percurso completo passou em oito
sementes em cada biblioteca Windows testada. [Registro de Coro Ex4](../benchmarks/sunshine_coro_ex4_red_coins_20261125.json).

Em Mam Ex0, o botão foi acionado no controle 253 e a oitava moeda foi coletada
no 1.550. O percurso termina no controle 1.727 e passou nas oito sementes
testadas em cada biblioteca Windows. [Registro de Mam Ex0](../benchmarks/sunshine_mam_ex0_red_coins_20261125.json).

Bia Ex1 chega ao Shine no controle 7.527. Em Coro Ex2, o Shine principal foi
coletado em 2.930 controles na primeira visita, sem FLUDD, e em 2.739 na revisita.
Cada percurso passou nas oito sementes das duas bibliotecas Windows testadas,
com saúde cheia e zero mortes. A variante de moedas de Coro Ex2 segue pendente.
O percurso parcial coletou seis moedas e a seguinte fica pelo menos 2,88 m
dentro do bloco giratório durante toda a rotação. A distância de coleta do
simulador é 0,95 m. [Registro de Bia Ex1](../benchmarks/sunshine_bia_ex1_main_20261126.json).
[Registros e diagnóstico de Coro Ex2](../benchmarks/sunshine_coro_ex2_visits_20261126.json).

A revisita de Sirena Ex0 chega ao Shine em 1.836 controles. O percurso completo
passou nas oito sementes de Windows GNU, Windows MSVC e Ubuntu no WSL, com
saúde cheia e zero mortes. A variante de moedas vermelhas ativa o botão no
controle 47, coleta a oitava moeda no 1.534 e alcança o Shine no 1.944. O mesmo
replay passou nas oito sementes dos três ambientes. A primeira visita segue
pendente. [Revisita](../benchmarks/sunshine_sirena_ex0_main_revisit_20261126.json)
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
[histórico](../benchmarks/ttc_ds_star2_clocks_20261124.json). A
[continuação com prazo nominal](../benchmarks/ds_star_switch_deadline_20261124.json)
aplica 300 controles e verifica caminhos novos nos três relógios fixos. O sensor,
o debounce, a animação de ativação/liberação, as máscaras de pausa, o reset por
clipping e o rearme ainda não reproduzem o ator original completo.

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

## 2. Física, colisão e reprodução dos jogos

- Comparar trajetórias de corrida, salto simples/duplo/triplo, salto longo,
  cambalhota, salto de parede, queda e aterrissagem contra os jogos originais.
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

- Completar direção durante o lançamento, câmera/animação originais e mistura
  exata de matrizes/transformações.
- Completar língua, pânico, animações e movimentação original de Yoshi; calibrar
  montar/desmontar e flutter.
- Calibrar Cloud Mario, seus tempos, plataformas e interações.
- Calibrar `LavaProminence` no jogo: o adaptador já implementa suas fases,
  trilhos, sinais e sensor de dano em quatro atores de Center. Faltam recorte,
  reset por clipping, animações/efeitos e ordem exata dos sensores por quadro;
  o comprimento curvo ainda é amostrado e o dano usa a reação de referência.
- Portar o sensor angular de `LavaProminenceTriple` e os demais atores ainda sem
  adaptação. O [ramo `LavaProminenceEnvironment`](https://github.com/SMGCommunity/Petari/blob/b135d455de9bb5ed32ceaa80ee49dfcbed0526c0/src/Game/MapObj/LavaProminenceTriple.cpp)
  não inicializa HitSensor; seus dois objetos de Center representam uma pendência
  visual/de efeitos, sem dano de contato original a implementar.
- Reproduzir clones com comportamento comprovado; o perseguidor atual é aproximado.
- Completar pausa pelo star pointer, AnimScaleController e animações/efeitos do
  colapso; calibrar disparo e fronteiras de quadros no jogo. O
  [encolhimento nos eixos locais X/Z](../benchmarks/collapse_shrink_20261124.json)
  já está implementado em 218 plataformas, com colisão, raios e renderização.
- Completar casos de sinais sem escritor implementado.
- Completar o fallback de gravidade exclusiva de sombras e os efeitos/fade e
  empurrão dos postes inativos de ElectricRail. O
  [adaptador de gravidade inicial](../benchmarks/electric_rail_gravity_20261123.json)
  já importa `Obj_arg4` pelo centro de clipping e mantém as posições iniciais
  dos postes. A cobertura do novo modo é sintética; ainda faltam comparação
  de trajetórias no jogo e equivalência exata do comprimento das curvas.
- Completar semânticas das superfícies, reações a dano, efeitos e atores de missão.
- Obter implementação ou medições adequadas para atores de Galaxy 2 ausentes no
  checkout incompleto de Garigari; nomes de símbolos não bastam como comportamento.

## 4. Sunshine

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
  esfera de colisão e os controles nativos de 30 Hz.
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
- Verificar a coleta de todas as moedas ativas desde o spawn em `coro_ex6` e
  `mam_ex1`, sem morte/respawn; 1-ups e equipamentos opcionais ficam fora desse
  critério. `dolpic_ex3` já tem [coleta verificada](../benchmarks/nonterminal_collections.json)
  das duas moedas em oito sementes, sem inventar Shine ou sucesso terminal.
  As buscas diretas finitas nas outras duas cenas não coletaram todas as moedas.

## 5. TTC do Nintendo DS

- Completar e validar os estados originais das estrelas prateadas. O salto seco
  nominal e o atraso de coleta já estão implementados; direção horizontal,
  colisão, coleta e recuperação usam adaptações de referência. Água, CLPS,
  marcadores, Yoshi, sensores, animações e save continuam incompletos; ver
  [limites do adaptador](IMPORT_DS.md#silver-star-runtime-adapter). Luigi já
  conclui a missão 7 no relógio parado com as cinco estrelas prateadas e a
  estrela final em 2.779 controles. No relógio lento, o percurso completo leva
  5.139 controles. O relógio rápido continua em aberto.
  [Replay do relógio parado](../benchmarks/ttc_ds_luigi_star_7_stopped_20261126.json)
  e [replay do relógio lento](../benchmarks/ttc_ds_luigi_star_7_slow_20261126.json).
- Completar as interações do Thwomp: ovos de Yoshi, Mega, clipping/wake,
  esmagamento/dano e contato originais, efeitos e consumo global do RNG. A
  [malha própria e o ciclo nominal sem gatilho](../benchmarks/ds_thwomp_20261124.json)
  estão implementados; o apoio usa a física de referência. A estrela 4 nos modos
  rápido e lento tem oito provas condicionadas à semente em cada modo; o relógio
  parado continua sem replay canônico verificado.
- Portar Amps, Flame Chomp, Heave-Ho, placas e Enemy Switch/Spawner.
- Completar o relógio aleatório do DS e sua integração com o gerador/atores.
- Completar IA dos inimigos e a máquina de movimentação original dos personagens.
- Completar estados de bonés, blocos e Power Flower, sensores e temporizadores;
  as interações disponíveis são de referência.
- Implementar parada de mãos nos postes e demais estados/animações originais.
- Completar CLPS: atrito, som, água, câmera e reações precisas a morte/queimadura.
- Substituir aproximações da mão, cubos, pêndulos e plungers por comportamento
  equivalente e verificado.
- Validar o lançamento/pouso e coleta da estrela de 100 moedas, além dos estados
  de câmera/save e dos percursos completos de coleta.
- Resolver o descritor e a entrada inferida da Princess's Secret Slide do DS;
  ela ainda não tem moedas importadas.

## 6. TTC N64 e outros níveis importados

- Completar ordem de consumo do RNG, culling, inimigos e estados originais do
  jogador. O RNG atual cobre os mecanismos portados, não o jogo inteiro.
- Completar interações, loot, caixas, postes e atores ainda parciais.
- Rainbow Ride: atores ausentes, incluindo Chuckya, Lakitus, Fly Guy, fire
  spitters, Amps, 1-ups e caixas; comprovar rotas completas das estrelas.
- Demais cursos N64: maquinaria específica, portas, warps, canhões, caixas de
  boné, estados de missão e comportamento original dos inimigos.
- Slides: calibrar a física e revalidar os antigos resultados de busca na
  biblioteca atual; testes de importação não comprovam todos os percursos.
- Generalizar importação de estágios DS e importar plataformas móveis de Rainbow
  Cruise; o arquivo atual não contém a missão completa.
- Backend opcional libsm64: completar contratos ainda não suportados, incluindo
  transporte por esteira e regras próprias de eventos/coleção; ele não executa
  todos os scripts e atores do jogo nem fornece as físicas de DS/Galaxy/Sunshine.

O inventário registra **todos os arquivos de nível presentes**, suas variantes e
os diagnósticos disponíveis dos importadores. Esses diagnósticos precisam de
triagem: incluem efeitos visuais/metadados e podem conservar avisos de uma camada
de importação anterior a um adaptador posterior. Não são automaticamente uma
lista de atores de jogabilidade que ainda precisam ser implementados.

## 7. Aprendizado por reforço e transferência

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
resolve a estabilidade determinística, os cursos longos ou os objetivos sem
replay canônico listados acima.

A [comparação controlada de Twisty](../benchmarks/twisty_matched_20261122.json)
foi concluída: PPO/BTR, três sementes, um milhão de transições por execução,
mesmas tarefas/observações/ações/orçamentos e avaliação congelada. Todas as seis
políticas tiveram 0/16 conclusões gulosas. A [avaliação ampliada](../benchmarks/twisty_robustness_20261122.json)
teve zero conclusões nas 81 células testadas (1.296 episódios, incluindo PPO
amostrado e ruído de ações). Isso encerra esse experimento, não o aprendizado do
curso. Seus tempos de CPU incluem cargas concorrentes; não são comparação isolada
de hardware ou demonstração de superioridade de um algoritmo.

- Obter políticas de RL puro que concluam os cursos completos desde o spawn;
  os resultados históricos de exploração não estabelecem isso.
- Sweet Sweet: resolver a conclusão desde o início por uma política robusta.
  Os experimentos históricos de RL puro relatados tiveram 0/64 conclusões desde
  o spawn; encontrar a estrela a partir do arquivo de exploração é outro critério.
  Veja o [histórico de aprendizado](SWEET_SWEET_AGENT.md).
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
  O currículo retroativo específico de BTR já foi experimentado; isso não valida
  automaticamente o wrapper genérico `AnchorCurriculum`.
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

- Medir novamente em máquina ociosa, com condições de energia/temperatura e
  versões controladas, antes de atribuir ganhos ao hardware.
- Escolher threads e lote pela tarefa real; 32 threads não foi a melhor opção
  nas medições atuais.
- Ampliar cobertura com assets/revisões e trajetórias originais. Testes que
  precisam de ROMs locais continuam condicionais quando elas estão ausentes.
- Revisar manualmente afirmações narrativas e referências externas. O CI verifica
  estrutura e evidências selecionadas; não prova toda frase nem cada site.
- Restabelecer a disponibilidade dos runners do GitHub após resolver o problema
  de cobrança/limite de gastos indicado em 25 de novembro e executar novamente
  a validação da versão atual. O [registro de CI](CI.md) distingue a execução
  bloqueada dos testes locais aprovados e da última versão validada nos três alvos.
- Atualizar este inventário, o roadmap e os fingerprints a cada nova conclusão.
  Não retirar pendências apenas porque uma tentativa foi executada.

## 9. Melhorias adicionais agora solicitadas

- Otimizar e medir rasterização na GPU em lote; texturas, sombras e câmeras
  originais continuam abertas. O backend CUDA de referência já aceita
  `PixelRenderer(backend="cuda").render_batch(states)` e tem uma
  [comparação finita em lotes de 1/4/16](../benchmarks/tutorial_cuda_batch_20261124.json),
  com testes na GPU local. Extração da cena, câmera e recorte próximo continuam
  na CPU; a medição não inclui simulação ou treino e não substitui a comparação
  em máquina ociosa. Os coletores PPO/BTR continuam usando pixels nativos na CPU.
- Medir políticas recorrentes e randomização visual em cursos completos. PPO
  com GRU, resets de memória e treino por sequências está implementado e tem
  testes de integração; a randomização visual por episódio também. Os
  [pilotos finitos](../benchmarks/recurrent_pixel_pilots_20261122.json) foram
  executados: 65.536 transições recorrentes e 16.384 de pixels, ambos sem
  conclusões. As grades congeladas tiveram 0/144 e 0/288. Ainda faltam políticas
  que concluam cursos, experimentos com orçamento maior, ablações e outras
  perturbações de domínio.
- Sensores geométricos por raios em lote foram implementados, com `--obs lidar`
  de 120 valores nos controles PPO/BTR. Falta medir seu benefício no aprendizado
  de cursos completos; não representam sensores dos jogos originais.
- As ferramentas visuais de água, clones e recompensas foram implementadas e
  verificadas em Play. Modelagem e visuais originais continuam separados abaixo.
- A modelagem básica de colisão está implementada: primitivas, vértices/faces,
  extrusão, escala, seleção e desfazer, com teste de colisão nativa. Modelos,
  texturas, rigging e animações originais no editor continuam pendentes.
- Cursos principais completos de Sunshine e expansão para todos os estágios DS.
- A [release privada v0.1.0-preview.1](SDK_PREVIEW_0_1_0.md) foi publicada com
  os SDKs Windows/Linux e checksums, sem alterar o acesso ao repositório. A
  distribuição pública foi excluída por escolha do usuário. O
  [estudo observacional dos caches](CI.md#observed-cache-costs) foi concluído em
  15 jobs; o benefício causal de cache frio/quente não foi medido.

A luta original de Bowser permanece fora da solicitação.

Código concluído, testes aprovados e documentação atualizada não tornam esses
experimentos e reproduções automaticamente concluídos. A lista acima reúne as
lacunas conhecidas; erros ainda desconhecidos só podem ser descobertos por novas
medições e testes.
