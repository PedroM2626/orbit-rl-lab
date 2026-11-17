# Conteúdo implementado e limites de fidelidade

O projeto oferece um simulador de RL executável, treinamento/avaliação, arquivos
de fases e editor. Os dados originais importados e o comportamento do jogo são
camadas distintas: preservar uma malha ou uma posição não equivale a portar o
ator que a movimenta, seus eventos ou a lógica da missão.

## Fases com dados originais disponíveis

| Arquivo | Dados originais incorporados | Comportamento disponível e limites |
| --- | --- | --- |
| `tick_tock_clock_original.json` | Colisão estática e 58 instâncias de colisão móvel, posições de estrelas/objetos e presets de moedas | 3 ajustes determinísticos do relógio; rotação, pêndulos, elevadores, barras e esteiras usam adaptadores de referência. Switch de moedas azuis (temporizado, 240 passos), caixas por ground pound (pacotes de moedas) e estrela de 100 moedas gerada no jogador estão portados como regras de referência. Sem relógio aleatório, todos os scripts e inimigos originais. |
| `ttc_ds_static.json` | 1.102 triângulos da colisão estática extraída da ROM de DS | Só inspeção da malha, sem objetos. O conteúdo das missões está em `ttc_ds_original.json`. |
| `ttc_ds_original.json` | Colisão estática, entrada original, 45 coletáveis, 150 malhas de mecanismos (50 mecanismos × 3 ajustes de relógio), CLPS e tabelas dos overlays | 21 variantes `star_N_<relógio>` (N = 1–7; lento, rápido, parado) com meta de estrela, interruptores, blocos e inimigos. Engrenagens, plataformas, esteiras e elevadores usam os valores exatos da ROM; ponteiro, cubos, pêndulos e êmbolos são aproximações declaradas. Sem relógio aleatório; inimigos parados; Amps, Flame Chomp, Heave-Ho, blocos de power-up, bonés, placa e postes ficam só como registros; efeitos dos CLPS (atrito, som, água, câmera) não são aplicados. Detalhes em [IMPORT_DS](IMPORT_DS.md). |
| `twisty_trials_original.json` | 2.290 triângulos, colocações, máscaras de cenário, estrelas e parâmetros de rotação/trilhos das duas missões | As missões usam seus próprios objetos e velocidades; Double Time altera também o layout. Os registros locais não usam pausas, aceleração nem switches nos trilhos (movimento constante é a regra do jogo); Yoshi (um `YoshiEgg` sem dados) não foi portado. |
| `sweet_sweet_original.json` | 14.716 triângulos, 42 malhas, trilhos/posições e objetivo | Transporte em trilhos e colisões funcionam. Seus 6 `ElectricRail`, temporizadores e vários atores originais permanecem descritos no relatório, sem runtime. Não há FireBars nesta fase; elas estão em Center. |
| `center_of_the_universe_original.json` | 16.823 triângulos, 188 malhas, 32 campos de gravidade, objetos, inimigos e Grand Star | Regiões, prioridade, mistura de campos, inversão, gravidade radial/segmento/fio, trilhos e dano são simulados. **Áreas de switch (35), lógica de sinais (2 reverses e 1 timer), 10 campos de gravidade seguidores de `GravityLightA` e FireBars (42)** têm runtime: as 24 barras de BZone dormem até o jogador entrar na área do switch 1; as outras 18 giram sempre, com fase absoluta aproximada porque o jogo não atualiza atores recortados. Os 3 campos de gravidade de BossZone ligados à batalha, as 55 plataformas que montam por proximidade (`AssemblyBlockPartsTimerA`), a sequência real da luta contra Bowser (15 estados, demos), transições/cenas e efeitos ainda não foram portados. O chefe nativo usa um substituto de pisões. |

Cada JSON conserva procedência, arquivos/hashes, variantes e os registros de
origem necessários para ampliar a importação. Galaxy preserva também as tabelas
BCSV de posicionamento, caminhos e cenário e um relatório de atores não mapeados.
Os dados extraídos e ROMs permanecem locais em `local_assets/` e `roms/`.

## Luigi's Purple Coins, Chaos e fases secretas de Sunshine

`luigis_purple_coins_original.json` (Toy Time, cenário 5), `luigis_purple_coin_chaos_original.json` (Mario Squared, cenário 2) e 20 fases `sms_*_ex*_original.json` usam dados originais de colisão e colocação, com as regras explícitas descritas em [IMPORT_GALAXY](IMPORT_GALAXY.md#luigis-purple-coins-e-luigis-purple-coin-chaos) e [IMPORT_SUNSHINE](IMPORT_SUNSHINE.md). Pisos que somem, veneno, perseguidores, FLUDD, água e objetos móveis não são simulados.

## Mapas de currículo

Os arquivos sem sufixo `_original` (`tick_tock_clock.json`,
`tick_tock_clock_ds.json`, `twisty_trials.json`, `sweet_sweet.json` e
`center_of_the_universe.json`) são percursos autorais com geometria analítica,
inspirados nas mecânicas pedidas. Servem como currículo e exemplos editáveis,
não como reconstruções geométricas dos jogos. `tutorial.json` é uma fase original
cuja conclusão foi verificada por controlador determinístico.

## Física

O backend Rust usa uma física própria inspirada em Mario, com passo fixo,
colisão de esfera, malhas, gravidade local e movimentos de plataforma. Ele é o
backend rápido em lote. Não existe validação de equivalência de suas trajetórias
com nenhum dos jogos.

O backend opcional `sm64`, baseado em uma compilação local de libsm64, executa
o controlador portado da decompilação de Mario 64 com a ROM US do usuário.
Ele usa um mundo por processo, chamadas serializadas e observações próprias.
As regras de coleta do adaptador Python são simplificadas; isso também não é
uma execução completa do jogo original. Veja [a referência SM64](SM64_REFERENCE.md).

## O que foi verificado

Há testes de colisão, malhas móveis, transporte por esteiras, caminhos,
gravidade regional e mistura, dano, coleta condicionada, reset por máscara,
determinismo no mesmo build e fim de episódio. Os quatro inícios das missões
originais de Galaxy permanecem sustentados pelas colisões após 120 ações sem
movimento. O tutorial foi concluído nas duas missões. O controlador de libsm64
executou trajetórias reais de repouso, salto e aterrissagem usando a ROM local.

O ciclo PPO gera gradientes finitos, métricas e checkpoints, e a avaliação
recarrega as políticas. Isso valida a integração. Não há uma política treinada
e demonstrada resolvendo todas as fases, nem validação da travessia de todas as
missões originais importadas.
