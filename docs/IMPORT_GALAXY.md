# Importação de fases de Galaxy a partir dos seus discos

O importador lê os arquivos extraídos localmente de Super Mario Galaxy 1 e 2. Ele reconstrói a colisão KCL original e aplica posições, rotações, escalas, hierarquia de zonas e seleção de camadas de cada cenário. O simulador mantém física e comportamentos próprios; importar dados do disco não porta automaticamente o código do jogo.

As extrações usadas nesta sessão ficam em `local_assets/smg1` e `local_assets/smg2`. O importador descobre `StageData` e `ObjectData` recursivamente, incluindo o caminho `DATA/files` produzido pelo DolphinTool. Os arquivos de entrada são lidos sem alteração.

Arquivos de saída existentes são preservados. Para regenerar um arquivo após editar o importador, acrescente `--force` ao comando correspondente. A publicação do JSON é atômica: uma falha de serialização não substitui o arquivo anterior.

```powershell
python tools/import_galaxy.py --root local_assets/smg1 --galaxy BeltConveyerExGalaxy --output levels/sweet_sweet_original.json
python tools/import_galaxy.py --root local_assets/smg2 --galaxy SecretAthleticGalaxy --output levels/twisty_trials_original.json
python tools/import_galaxy.py --root local_assets/smg1 --galaxy KoopaBattleVs3Galaxy --output levels/center_of_the_universe_original.json
```

Os identificadores internos correspondem a Sweet Sweet Galaxy, Twisty Trials Galaxy e Bowser's Galaxy Reactor, a fase do Center of the Universe. A associação foi conferida na [lista de galáxias do Whitehole Neo](https://github.com/SMGCommunity/Whitehole-Neo/blob/master/data/galaxies.json) e nas listas [Galaxy 1](https://github.com/magcius/noclip.website/blob/main/src/SuperMarioGalaxy/Scenes_SuperMarioGalaxy1.ts) e [Galaxy 2](https://github.com/magcius/noclip.website/blob/main/src/SuperMarioGalaxy/Scenes_SuperMarioGalaxy2.ts) do noclip.website.

| Arquivo gerado | Variantes | Dados importados nesta extração |
| --- | --- | --- |
| `sweet_sweet_original.json` | `scenario_1` | 42 malhas, 14.716 triângulos, 10 moedas, uma estrela, três áreas de morte e uma gravidade planar. |
| `twisty_trials_original.json` | `spinning_spinning`, `double_time` | 32 malhas e 2.290 triângulos no conjunto das variantes; 11 plataformas rotatórias na primeira missão e 15 na segunda, com duas estrelas de objetivo distintas. |
| `center_of_the_universe_original.json` | `scenario_1` | 188 malhas, 16.823 triângulos, 21 moedas, Grand Star, KoopaVs3, dois Dossun, 32 campos de gravidade (um sobre trilho), 35 áreas `SwitchCube/Cylinder/Sphere` e 42 `FireBar` (24 dormem até o switch 1 de BZone; 18 não têm `SW_SLEEP`). |

As contagens descrevem os registros de colisão/entidades efetivamente mapeados. Não incluem efeitos visuais, Star Bits, NPCs e todos os comportamentos de objetos presentes nos jogos. O arquivo contém uma lista completa do que não foi mapeado.

## Cenários e transformações

`ZoneList` determina as zonas disponíveis. `ScenarioData` fornece uma máscara de camadas por zona: Common permanece ativa, e os bits de 0 a 15 selecionam LayerA a LayerP. As transformações de `StageObjInfo` são aplicadas antes das transformações do objeto. A convenção de rotação dos dados é X, depois Y e Z sobre vetores coluna; a conversão para Euler XYZ do simulador é feita quando necessária. Essas convenções foram verificadas no [GalaxyArchive](https://github.com/SMGCommunity/Whitehole-Neo/blob/master/src/whitehole/smg/GalaxyArchive.java) e no carregamento de [StageDataHolder](https://github.com/magcius/noclip.website/blob/main/src/SuperMarioGalaxy/Main.ts).

O padrão converte 100 unidades do jogo em um metro (`--scale 0.01`). O ponto inicial usa o `StartInfo` ativo de Mario com `MarioNo=0`, quando presente. Acrescenta-se 0,55 m no eixo vertical local para acomodar o corpo do simulador; o registro original permanece preservado. As moedas recebem o deslocamento do sensor acima da origem de colocação. Raios e volumes de personagens são aproximações do simulador.

Em Twisty Trials, as duas missões usam os registros reais de LayerA e LayerB. A segunda possui plataformas, velocidades e extensão próprias; o importador mantém `time_scale=1` e as velocidades de cada objeto. Em Galaxy 2, `PowerStarId` do cenário é uma máscara de bits, enquanto `Obj_arg0` da estrela é o identificador individual. Isso é considerado ao escolher o objetivo. Green Stars ficam preservadas nos registros originais; as duas missões normais solicitadas não as tornam objetivos ativos.

Para outros cenários use `--scenarios 1 2` ou `--all-scenarios`. Importar todas as missões de uma fase ainda depende dos comportamentos que elas exigem.

## Movimento e gravidade

As malhas móveis mantêm seus vértices de colisão locais, centro e eixo de rotação no mundo. A velocidade normal de `MapPartsRotator` é `RotateSpeed × 0,01` graus por quadro a 60 Hz, convertida para radianos por segundo. Para o tipo de rotação por tempo, usa-se ângulo dividido pelo tempo. A regra vem de [MapPartsRotator::initRotateSpeed](https://github.com/SMGCommunity/Petari/blob/master/src/Game/MapObj/MapPartsRotator.cpp) e do leitor de [MapPartsUtil](https://github.com/SMGCommunity/Petari/blob/master/src/Game/Util/MapPartsUtil.cpp).

Os trilhos preservam os pontos e controles Bézier originais, amostrados em 16 segmentos por intervalo. O movimento usa distância percorrida, fase e deslocamento inicial da plataforma em relação ao trilho. Laços abertos de transportadores podem retornar ao início; trilhos de ida e volta usam percurso espelhado. Pausas, acelerações, velocidades diferentes por trecho e ativação por switches ainda são aproximações, identificadas no relatório.

O importador mapeia gravidade planar, planar em caixa/cilindro, pontual, por segmento e por trilho. Preserva prioridade, inversão, regiões e parâmetros de distância. Os vetores de maior prioridade são combinados com peso de distância; a aceleração final usa a magnitude do perfil do simulador. Os campos do Center of the Universe podem depender de switches e anexos a objetos móveis: os registros são preservados, mas esses estados não são integralmente executados. Evidência local: só 3 campos pontuais de BossZone têm `SW_A` (3, 10 e 11, escritos por `KoopaVs3`/`KoopaSwitchKeeper`) e 10 campos de cilindro seguem as peças `GravityLightA` por `MapParts_ID`; a regra do jogo (`GlobalGravityObj`) é: ativo = A ligado (se existir) e B desligado (se existir). Falta portar esses escritores e o mover de trilho das peças antes de usar essa regra. As referências primárias são [GravityCreator](https://github.com/SMGCommunity/Petari/blob/master/src/Game/Gravity/GravityCreator.cpp), [ParallelGravity](https://github.com/SMGCommunity/Petari/blob/master/src/Game/Gravity/ParallelGravity.cpp) e [PlanetGravityManager](https://github.com/SMGCommunity/Petari/blob/master/src/Game/Gravity/PlanetGravityManager.cpp).

## Switches, áreas e FireBars

Regra **implementada** (lida em `FireBar.cpp`, `SwitchArea.cpp`, `AreaForm.cpp`, `StageSwitch.cpp` e `SleepControllerHolder.cpp` do [Petari](https://github.com/SMGCommunity/Petari); o repositório não está copiado localmente):

- Switches de id < 1000 são **por zona** e os de 1000 em diante são globais (`id-1000`); o importador converte cada `SW_*` para o nome de sinal `Zona:n`/`global:n`.
- `SwitchCube` (origem na base, ±500·escala em x/z e 1000·escala_y de altura), `SwitchCylinder` (raio 500·escala_x, altura 500·escala_y) e `SwitchSphere` (raio 500·escala_x) viram `switch_areas`. `Obj_arg0 = -1` é trava; `≠ -1` mantém enquanto o jogador está dentro; `Obj_arg2 ≠ -1` exige chão; `SW_B` vira `enable_signal`. Registros com `Obj_arg1 ≠ -1` (modo de limpar) ou sem `SW_A` ficam em `unmapped_actor_counts`.
- Uma área cujo `SW_B` não tem nenhuma área escritora portada **não é importada** (`SwitchArea:enable_signal_without_ported_writer`): aproximá-la ligaria o que o jogo mantém desligado. Em Center isso atinge uma área de BossZone cujo `SW_B` vem de um `SwitchSynchronizerReverse`.
- `FireBar`: velocidade `0,1·Obj_arg1` grau/quadro a 60 Hz (padrão −0,1), `Obj_arg0` bolas por haste (5), `Obj_arg5` distância inicial (140), `Obj_arg7` hastes (1); `-1` mantém o padrão, como `getJMapInfoArgNoInit`. Bolas a cada 100 unidades, 50 acima do centro; sensor de fogo de raio 30 no ponto de qualquer haste mais próximo do jogador. `SW_SLEEP` liga/desliga a barra e congela o ângulo enquanto ela dorme. Uma barra cujo `SW_SLEEP` não tem escritor portado **não é importada** (`FireBar:sleep_signal_without_ported_writer`), em vez de ficar eternamente dormindo.
- `SwitchSynchronizerReverse` (A = não B) e `TimerSwitch` (`Obj_arg0` quadros; B liga → A liga e o ator morre) viram `signal_logic`, ordenados por dependência. Um nó cujo `SW_B` não tem escritor portado (ex.: alimentado por `DemoGroup`) não é importado (`SignalLogic:input_without_ported_writer`); um `TimerSwitch` com limite não positivo nunca dispara no jogo e fica em `TimerSwitch:never_fires`. Em Center: 2 reverses + 1 timer.
- Campos de gravidade (`GlobalGravityObj`): `SW_A` → `require_signal`, `SW_B` → `block_signal`, `SW_SLEEP` → `sleep_signal`, quando o sinal tem escritor portado. `MapParts_ID` aponta o `l_id` de uma peça `mappartsinfo` da mesma zona (os 10 cilindros de StartZone → `GravityLightA`); sua rota vira `follow.motion`, o `SW_B` da peça vira `run_signal` (a peça só anda com o switch ligado). Os 3 campos pontuais de BossZone com `SW_A` 3/10/11 dependem de `KoopaVs3`/`KoopaSwitchKeeper`, sem escritor portado: permanecem **iniciando ativos** (aproximação; o jogo os desliga até a batalha).
- Trilhos de peças móveis (`MapPartsRailMover`): `point_arg5` (parada em quadros) vira `path_pauses` em trilhos de ida e volta. Os avisos agora listam só o que o registro realmente usa e não está portado (velocidades por ponto, tempo de aceleração `point_arg1`, `MoveStopType` 0/3, `RailInitPosType` 1/2, `SW_*` de início, paradas em trilho circular). Nos dados locais: Sweet Sweet (41 peças) e Twisty Trials (6 `RotateCrossStep`) **não usam** pausas, aceleração nem switches, então seu movimento de velocidade constante já é a regra do jogo (o aviso antigo "aproxima pausas/aceleração" era impreciso); o `point_arg2` de Twisty (±60/±120) é a rotação em ponto de trilho (`getMapPartsArgRailRotateSpeed`), que só age se o hospedeiro responder à mensagem de rotação, e não foi verificado.
- `import_report.stage_signal_consumers_not_ported` conta os demais atores que leem sinais agora simulados (por exemplo `AssemblyBlockPartsTimerA`: 55) mas cujo próprio comportamento de aparecer/dormir **não** foi portado.

**Aproximações e limites** (não são regras do jogo):

- Dano, impulso e a reação de queimadura de Mario usam o dano genérico do simulador; o sensor compara com o raio de corpo do simulador (0,45 m), não com o sensor real de Mario. A posição do jogador numa área é o centro do corpo menos o raio de colisão.
- O jogo **não atualiza atores fora do volume de recorte** (`ClippingGroupId`): a fase de cada barra no original depende de há quanto tempo ela está visível. O simulador integra o ângulo continuamente enquanto a barra está acordada, então a fase absoluta não reproduz o jogo; só a velocidade, o alcance e o gate são fiéis.
- Várias áreas no mesmo sinal usam OU; no jogo o último escritor vence no quadro.
- As 55 plataformas `AssemblyBlockPartsTimerA` do mesmo switch (`SW_SLEEP` de BZone) continuam sempre sólidas, apesar de só montarem no jogo com o switch ligado. A política não observa as barras (o layout das 64 observações não mudou).
- Não portados, com a evidência já levantada:
  - **Bowser (`KoopaVs3`)**: `KoopaSequencerVs3` é uma máquina de 15 estados (escadas, demos, `KoopaBattleVs3Lv1/Lv2`, `KoopaBattleMain`, quedas de planeta, poder final) distribuída por dezenas de arquivos e cenas; o `KoopaSwitchKeeper` só repassa switches (A=10, B=11, aparecer=12, morrer=13). Sem esses estados não há escritores para os switches 3/10/11/12/13, e a Grand Star continua ligada à aproximação de uma derrota.
  - **`AssemblyBlockPartsTimerA` (55 peças de BZone, `SW_SLEEP=1`)**: o ator (`AssemblyBlock.cpp`) flutua num ponto "casa" (padrão +1000 em Y e Z), monta em 10 quadros quando o jogador chega a `Obj_arg0` unidades (900/600/800), fica sólido e some para sempre `Obj_arg1` quadros depois (`Obj_arg7 = 0`). Exige pose de colisão dependente do jogador; hoje as peças ficam sempre sólidas na posição final.
  - **`ElectricRail` (Sweet Sweet, 6)**: o Petari tem o ator, mas as constantes de raio do trilho e do sensor estão comentadas (`cRailRadius`, `cPointSensorRadius`...), então a geometria do dano não é verificável.
  - **Yoshi (Twisty)**: o registro só tem um `YoshiEgg` (`SW_APPEAR=55`) sem argumentos; o ator Yoshi, língua e voo não têm dados portáveis.
  - `LavaGeyser`, `LavaProminence`, `HomingKiller`, `MagnumKiller`, `Karon`, `NeedlePlant` e demais atores listados em `unmapped_actor_counts`.

## Informações preservadas e limites

Cada arquivo inclui:

- `source_tables`: todos os registros BCSV/JMP lidos nas zonas, inclusive câmeras, posições, caminhos, demos e parâmetros não utilizados pelo simulador.
- `source_objects`: registros de colocação ativos, transformação no mundo e variantes em que aparecem.
- `source_meshes`: correspondência entre malha, arquivo KCL, grupos por triângulo e atributos PA originais.
- `source_scenario_data`, `source_zone_list` e `source_archives`: cenários originais, zonas e arquivos lidos com SHA-256.
- `import_report`: contagens, atores sem implementação, aproximações e avisos por entidade.

O campo `provenance` identifica estes arquivos como importados de dados locais e declara `exact_original_runtime=false`. Os arquivos autorais anteriores continuam identificados como aproximações procedurais.

Os códigos PA são identificados a partir de [CollisionCode.hpp](https://github.com/SMGCommunity/Petari/blob/master/include/Game/Map/CollisionCode.hpp): morte (1), dano normal (4), fogo (10), FireDance (12), eletricidade (15) e espinhos (24). Morte encerra o episódio; os outros códigos mapeados usam o dano, impulso e invulnerabilidade genéricos do simulador. FireDance não reproduz a reação original. Os atributos de afundamento/morte (25 e 31) permanecem registrados, com aviso de comportamento ausente. A física de dano, afundamento, transportadores e colisões especiais precisa ser conferida contra o jogo original; a presença do atributo no JSON não comprova que toda a sua semântica foi portada.

A batalha original de Bowser, transições, Launch Stars, Electric Rails, power-ups e scripts de missão não foram integralmente portados por este importador; switches de área e Fire Bars estão descritos na seção acima, com seus limites. Koopa e inimigos mapeados usam os comportamentos simplificados existentes. A aparição da Grand Star foi aproximada por uma exigência de uma derrota de inimigo; isso não reproduz a batalha e a sequência cinematográfica originais. Use `import_report` para avaliar a adequação de cada fase ao seu experimento.

## Verificação

```powershell
python -m unittest discover -s tests -p test_import_galaxy.py -v
```

Os testes independem de dados de jogos: usam arquivos RARC/BCSV/KCL autorais para verificar máscaras de cenário, hierarquia e transformação de zonas, colisões, movimento em trilho, velocidades, spawn e seleção de estrelas. `StageSignalTests` cobre as áreas de switch (formas, escopo de zona/global, modos, `SW_B`) e as FireBars (padrões `NoInit`, velocidade, `SW_SLEEP` e a recusa de barras/áreas sem escritor portado); `RailAndFollowerTests` cobre paradas de trilho, seguidores e portadores sem escritor. `cargo test --test galaxy_switches --test rail_stops` cobre o runtime Rust (sinais, lógica, gravidade condicionada/seguidora e paradas), inclusive a fase real de Center quando `levels/center_of_the_universe_original.json` existe. Um teste adicional confere as três fases reais quando as extrações locais estão disponíveis. Isso valida o caminho de importação e os dados exportados; não é uma comparação de trajetórias ou comportamento com o jogo original.

Na verificação local com o backend nativo final, as quatro variantes permaneceram vivas e apoiadas durante 120 passos sem ação. Em seguida, 4.096 transições aleatórias por variante produziram observações e recompensas finitas. Um smoke de PPO sobre a Twisty importada executou uma atualização de 128 transições e gerou um checkpoint com parâmetros e momentos de gradiente finitos. Isso comprova a integração para treinamento; não demonstra uma política capaz de resolver a missão.

```powershell
python examples/train_ppo.py --level levels/twisty_trials_original.json --variant spinning_spinning --num-envs 128 --checkpoint runs/twisty.pt
python examples/evaluate.py --checkpoint runs/twisty.pt --episodes 20
```

## Luigi's Purple Coins e Luigi's Purple Coin Chaos

```powershell
python tools/import_galaxy.py --root local_assets/smg1 --galaxy FactoryGalaxy --output levels/luigis_purple_coins_original.json
python tools/import_galaxy.py --root local_assets/smg2 --galaxy MarioOnMarioGalaxy --output levels/luigis_purple_coin_chaos_original.json
```

| Arquivo | Origem | Dados |
| --- | --- | --- |
| `luigis_purple_coins_original.json` | Toy Time Galaxy (`FactoryGalaxy`), cenário 5 (`パープルコイン オン ルイージ`, cometa roxo) | 337 malhas, 150 `PurpleCoin` e 7 `Coin`, estrela `PowerStar` com `Obj_arg0 = 5` |
| `luigis_purple_coin_chaos_original.json` | Mario Squared Galaxy (`MarioOnMarioGalaxy`), cenário 2 (`パープルコイン ・ オン ・ ルイージ`, `Comet = Purple`) | 187 malhas, 100 `PurpleCoin`, estrela `PowerStar` do cenário |

Regras **implementadas** a partir dos dados:

- `PurpleCoin` vira `kind: "purple_coin"`, com contador próprio (`purple_coins`) que **não** soma às moedas.
- A estrela do objetivo só surge ao atingir **100** moedas roxas (`PurpleCoinHolder::declarePowerStarCoin100` no [Petari](https://github.com/SMGCommunity/Petari/blob/master/src/Game/MapObj/PurpleCoinHolder.cpp)): `requires.purple_coins = 100` e `spawn = {trigger: requirements, at: authored}`.
- O limite de tempo vira `max_steps` da variação (30 passos por segundo). Em Galaxy 2 o valor vem de `CometLimitTimer` do `ScenarioData` (**120 s**, 3.600 passos). O `ScenarioData` de Galaxy 1 não guarda esse valor: os **180 s** (5.400 passos) de Toy Time vêm da [página da missão na Super Mario Wiki](https://www.mariowiki.com/Luigi's_Purple_Coins), não do disco, e isso fica registrado em `variants[*].time_limit.source`. O original mata Mario ao zerar; aqui o episódio é truncado.

**Limites:** o Chaos usa 73 `LuigiOnMarioParts` (o piso verde que some ao pisar), `InstantInferno`/`SuperDreamer`/`GhostAttackGhost` (veneno e perseguidores) e `PurpleCoinCompleteWatcher`. Os atores de Galaxy 2 não estão no Petari e **não** foram portados: as peças `LuigiOnMarioParts` entram como colisão estática (nunca somem) e `InstantInferno`, `SuperDreamer`, `GhostAttackGhost` e `PurpleCoinCompleteWatcher` ficam em `unmapped_actor_counts`, sem veneno nem perseguidores. A posição da estrela é a do `PowerStar` colocado, que a wiki descreve como a plataforma inicial. A física de Luigi não é simulada.
