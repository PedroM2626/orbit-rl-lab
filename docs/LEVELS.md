# Arquivos de fases

Cada arquivo em `levels/` descreve uma fase completa em JSON UTF-8. O simulador
carrega a geometria uma vez e compartilha seus dados entre as instâncias de RL.
Os exemplos usam metros, segundos, eixo vertical `+Y` e ângulos em radianos.

Os seis mapas gerados por `tools/generate_levels.py` são **aproximações
originais com primitivas analíticas**, inspiradas nas mecânicas das fases
pedidas. Não são as malhas originais, uma extração dos jogos ou uma reprodução
validada da movimentação original. Há ainda um arquivo separado com a colisão
estática pública de TTC, descrito abaixo e em [IMPORT.md](IMPORT.md). A
procedência e os limites ficam em `provenance` e `metadata` de cada arquivo.

| Arquivo | Conteúdo disponível | Limitações específicas |
| --- | --- | --- |
| `tutorial.json` | Percurso curto com salto, plataforma móvel, 10 moedas e 2 objetivos | Fase original para testar integração e políticas |
| `tick_tock_clock.json` | Torre, blocos giratórios, elevador, pêndulos, ponteiros, barras móveis, inimigos, 144 moedas amarelas, 8 vermelhas, 7 missões | Coordenadas e geometria novas; relógio com velocidades fixas |
| `tick_tock_clock_ds.json` | Torre e 8 missões, incluindo percurso das 5 estrelas prateadas | Sem troca de personagens ou invisibilidade de Luigi; objetivo do interruptor representado por travessia |
| `twisty_trials.json` | Plataformas giratórias, ilhas de descanso, moedas; `spinning_spinning` e `double_time` | Sem Yoshi e sem malha original; Double Time usa velocidade 2 |
| `sweet_sweet.json` | Plataformas de doces, pontes móveis, espinhos, moedas, inimigos; `rocky_road` e `speedster` | Layout novo; plataformas que desaparecem e scripts originais ausentes |
| `center_of_the_universe.json` | Percurso inicial, três planetas, gravidade radial, arena, lava e chefe | Chefe de três pisões; sem fases, ataques e cenas originais de Bowser |
| `ttc_sm64_static.json` | Colisão estática importada de SM64 e posições reconhecidas de moedas, estrelas e inimigos | Caminhos incompletos: faltam colisão e comportamento dos mecanismos móveis; dados derivados do jogo fora da licença MIT |

Os arquivos `*_original.json` (dados importados dos jogos) não estão nesta tabela:
veja a matriz em [STATUS.md](STATUS.md) e os guias de importação.

## Estrutura

Campos de identificação: `schema_version`, `id`, `name`, `game`, `description`,
`physics_profile`, `provenance` e `metadata`.

- `spawn.position`: centro do personagem; para piso em Y=0, use Y=0.55.
  `spawn.yaw` é a direção inicial.
- `bounds.min` e `bounds.max`: limites do episódio.
- `max_steps`: limite de duração do episódio.
- `default_variant`: ID da variação usada por padrão.
- `variants`: lista de `{id, name, time_scale, spawn, spawn_waypoint, goal_star, max_steps}`.
  `time_scale` altera mecanismos e patrulhas; a gravidade e a física do personagem
  mantêm seu ritmo. `spawn_waypoint` escolhe um waypoint de início da variação. `max_steps` (opcional, positivo) substitui o da fase nessa variação.
- `platforms`: caixas orientadas e esferas sólidas.
- `meshes`: malhas triangulares estáticas, com `vertices`, `triangles` e rótulos
  opcionais `surfaces` por triângulo, como na importação estática de TTC.
- `waypoints`: bônus, rota ordenada, pontos de início e checkpoints de respawn.
- `collectibles`: moedas (`coin`), vermelhas (`red_coin`), roxas (`purple_coin`), azuis (`blue_coin`) e estrelas (`star`, `grand_star`); podem ter uma regra `spawn`.
- `switches` e `breakables`: gatilhos de ground pound que liberam colecionáveis (veja [Eventos dinâmicos](#eventos-dinâmicos)).
- `switch_areas`: áreas que escrevem um sinal de fase conforme a posição do jogador (veja [Sinais de fase e FireBars](#sinais-de-fase-e-firebars)).
- `enemies`: posição, patrulha, velocidade, raio, vida e possibilidade de pisão.
- `hazards`: volumes de dano ou morte (`lava`, `kill`, `spike`) e barras de fogo rotativas (`fire_bar`).
- `gravity`: gravidade uniforme de fundo.
- `gravity_fields`: campos locais de gravidade.
- `goals`: descrições dos objetivos por `star_id`.

IDs de entidades devem ser únicos em toda a fase. Use IDs estáveis ao editar uma
fase para conservar referências de objetivos e variações.

Uma plataforma estática:

```json
{
  "id": "landing",
  "shape": "box",
  "position": [8, -0.5, 0],
  "size": [6, 1, 4],
  "rotation": [0, 0, 0],
  "material": "stone"
}
```

`size` é a dimensão inteira da caixa, e `position` é o centro. A rotação usa
Euler XYZ em radianos. `material` serve à aparência. Para uma esfera, use
`shape: "sphere"`, `position` e `radius`.

Para girar a plataforma, acrescente:

```json
"motion": {"kind": "rotate", "axis": [1, 0, 0], "speed": 0.6, "phase": 0}
```

Para uma oscilação linear senoidal:

```json
"motion": {"kind": "ping_pong", "axis": [0, 1, 0], "amplitude": 2, "speed": 0.8, "phase": 0}
```

`axis` indica o eixo do mecanismo, `speed` sua frequência angular em
radianos por segundo e `phase` sua fase inicial. Em `ping_pong`, `amplitude`
é a distância máxima em cada direção a partir da posição central.

Uma estrela associada a uma missão:

```json
{
  "id": "red_coins_star",
  "kind": "star",
  "position": [0, 0.9, 0],
  "radius": 0.55,
  "value": 1,
  "variants": ["red_coins"],
  "requires": {"red_coins": 8}
}
```

`variants`, quando presente, limita uma entidade às variações indicadas. Sem
esse campo, ela faz parte de todas as variações. `requires` pode exigir
contadores `coins`, `red_coins`, `purple_coins`, `blue_coins`, `stars`, `enemy_kills` e `waypoints`. A estrela
indicada por `goal_star` encerra o episódio com sucesso; outras estrelas
incrementam o contador. As cinco estrelas prateadas do exemplo DS usam esse
mecanismo, com isolamento à variação `silver_stars`.

## Eventos dinâmicos

Por padrão um colecionável existe desde o início do episódio (estrelas bloqueadas
continuam visíveis). Com `spawn`, ele fica dormente — invisível na observação,
sem coleta — até a regra disparar. Fases sem esses campos mantêm o
comportamento anterior.

```json
{"switches":   [{"id": "sw", "kind": "ground_pound", "position": [0, 0.4, 0], "radius": 0.45}],
 "breakables": [{"id": "box", "kind": "box", "position": [5, 0.3, 0], "size": [0.8, 0.6, 0.8]}],
 "collectibles": [
   {"id": "blue", "kind": "coin", "position": [8, 0.5, 0], "value": 5,
    "spawn": {"trigger": "switch", "source": "sw", "at": "authored", "lifetime_steps": 240}},
   {"id": "loot", "kind": "coin", "position": [0, 0, 0], "value": 3,
    "spawn": {"trigger": "breakable", "source": "box", "at": "source"}},
   {"id": "star", "kind": "star", "position": [0, 1, 0], "requires": {"coins": 100},
    "spawn": {"trigger": "requirements", "at": "player"}}]}
```

| `trigger` | Dispara quando | `at` permitido | `lifetime_steps` |
| --- | --- | --- | --- |
| `requirements` | `requires` passa a ser satisfeito | `authored`, `player` | não |
| `switch` | o `source` (switch) é ativado | `authored`, `source` | opcional |
| `breakable` | o `source` (caixa) é quebrada | `authored`, `source` | não |

- **Switch** (`kind: "ground_pound"`): ativa uma vez por episódio quando o
  jogador *aterrissa* de um ground pound a até `BODY_RADIUS + radius` do ponto.
  Mergulhar pelo alcance sem aterrissar não ativa.
- **Breakable** (`kind: "box"`, `size` em metros, não sólida): quebra uma vez,
  por contato com o volume durante o mergulho ou a aterrissagem do ground pound.
- **`at`**: `authored` usa `position`; `source` usa a posição do switch/caixa;
  `player` usa a posição do jogador no momento do disparo.
- **`lifetime_steps`** conta passos a partir do disparo; um colecionável não
  coletado some definitivamente (`expired_collectibles`).
- A referência `source` precisa existir e estar ativa em toda variação em que o
  colecionável está ativo; combinações inválidas de `at`/`lifetime_steps` são
  rejeitadas pela validação.

Snapshots incluem `spawned_collectibles`, `collectible_positions`,
`expired_collectibles`, `activated_switches` e `broken_breakables`. Reset e reset
por máscara restauram todos esses estados. O layout das 64 observações não muda:
apenas colecionáveis já surgidos contam para o alvo e para a contagem de itens.

## Sinais de fase e FireBars

Galaxy coordena atores por *bits de switch*. O simulador os chama de **sinais**:
strings livres, desligadas no início de cada episódio. O importador usa
`"<Zona>:<n>"` para ids de switch abaixo de 1000 (cada zona tem seus bits) e
`"global:<n-1000>"` para ids a partir de 1000, como em `StageSwitch.cpp` do
Petari. Os sinais são escritos por `switch_areas` e por `signal_logic` (abaixo): a
validação rejeita qualquer sinal lido (`sleep_signal`, `enable_signal`, `input`,
`require_signal`, `block_signal`, `run_signal`) que ninguém escreva.

```json
{"switch_areas": [
   {"id": "gate", "signal": "KoopaBattleVs3BZone:1", "shape": "box",
    "position": [289.9, 130.0, 1378.9], "rotation": [-3.01, -0.42, -0.17],
    "size": [86.2, 62.3, 19.2], "mode": "hold"}],
 "hazards": [
   {"id": "bar", "kind": "fire_bar", "position": [275.2, 92.6, 1381.9],
    "rotation": [-1.72, 0.55, 0.50], "size": [1, 1, 1],
    "sleep_signal": "KoopaBattleVs3BZone:1",
    "fire_bar": {"balls": 5, "sticks": 1, "angular_speed": 1.047,
                 "stick_distance": 1.4, "ball_spacing": 1.0, "lift": 0.5,
                 "sensor_radius": 0.3, "phase": 0.0}}]}
```

**`switch_areas`** (`SwitchArea` do jogo). `shape` é `box`, `cylinder` ou
`sphere`. `box` e `cylinder` têm a **origem na base** (`position`) e crescem em
+Y local; `box` usa `size` como dimensões completas (x e z centrados), o
cilindro usa `radius` e `size.y` (altura) e a esfera usa `radius` com centro em
`position`. `rotation` é Euler XYZ em radianos. Teste de pertencimento: caixa e
cilindro semiabertos em `[0, altura)`, esfera com raio estrito; a posição testada
é a dos pés do personagem (centro menos o raio de colisão).

| Campo | Efeito |
| --- | --- |
| `mode: "hold"` | O sinal fica ligado só enquanto o jogador está dentro (`Obj_arg0 ≠ -1` no jogo) |
| `mode: "latch"` | Liga na primeira entrada e permanece ligado no episódio (`Obj_arg0 = -1`) |
| `ground_only` | Só atualiza com o jogador no chão (`Obj_arg2 ≠ -1`) |
| `enable_signal` | A área fica inerte enquanto este sinal estiver desligado (`SW_B`) |

Várias áreas podem escrever o mesmo sinal: o valor é o OU delas (aproximação;
no jogo, o último escritor do quadro vence). Um sinal lido por `enable_signal`
usa o valor do subpasso anterior.

**`hazards` com `kind: "fire_bar"`** (`FireBar` do jogo) exigem o objeto
`fire_bar` e não são volumes: `position`/`rotation` descrevem o ator (o eixo de
giro é o +Y local; a haste começa em +Z local) e `size` serve só à visualização.
Cada uma das `sticks` hastes tem `balls` bolas espaçadas por `ball_spacing`,
começando a `stick_distance` do centro e `lift` acima dele; as hastes ficam
igualmente espaçadas em torno do eixo. `angular_speed` é rad/s (negativo inverte).
Enquanto o jogador estiver a menos de `BODY_RADIUS + sensor_radius` do ponto
mais próximo de **qualquer** haste (segmento do centro da primeira à última
bola), ele recebe o dano genérico do simulador (−2 de vida, impulso e
invulnerabilidade), nunca morte instantânea. `phase` é o ângulo inicial e
`time_scale` multiplica a velocidade.

`sleep_signal` (só em `fire_bar`) é o `SW_SLEEP` do jogo: a barra só existe
enquanto o sinal estiver ligado; dormindo, não gira nem machuca, e o ângulo
acumulado se conserva (retoma de onde parou). Sem `sleep_signal` a barra está
sempre acordada.

**`signal_logic`** (nós lógicos puros, sem posição). Executam depois das áreas, na
ordem do arquivo, a cada subpasso; a validação exige que `input` venha de uma área
ou de um nó **anterior** (o que também proíbe ciclos). O resultado é combinado por
OU no sinal `output`.

| `kind` | Regra | Origem no jogo |
| --- | --- | --- |
| `reverse` | `output` está ligado enquanto `input` está desligado | `SwitchSynchronizerReverse` (A = não B) |
| `follow` | `output` espelha `input` | (sem registro nas três fases; usado em testes) |
| `timer` | `duration` segundos depois de `input` ligar pela primeira vez, `output` liga e permanece; `sleep_signal` congela a contagem | `TimerSwitch` (`Obj_arg0` quadros a 60 Hz) |

```json
{"signal_logic": [
   {"id": "inv", "kind": "reverse", "output": "KoopaBattleVs3BossZone:5", "input": "KoopaBattleVs3BossZone:4"},
   {"id": "t", "kind": "timer", "output": "KoopaBattleVs3DZone:2", "input": "KoopaBattleVs3DZone:1",
    "duration": 1.5, "sleep_signal": "KoopaBattleVs3DZone:100"}]}
```

**Campos de gravidade com sinais e seguidores.** `gravity_fields[]` aceitam, além
dos campos antigos: `require_signal` (ativo só com o sinal ligado, `SW_A`),
`block_signal` (inativo enquanto ligado, `SW_B`), `sleep_signal` (o campo só existe
com o sinal ligado, `SW_SLEEP`) e `follow: {"motion": {...}, "run_signal": "..."}`.
Uma `follow.motion` usa o mesmo objeto `Motion` com `path`; só a **translação** do
trilho é aplicada ao campo (o campo avaliado em `p - deslocamento` move toda a
sua geometria). O portador anda enquanto `run_signal` estiver ligado (sempre, se
omitido), recomeça da posição original em cada borda de subida e congela onde está
quando o sinal cai, como `MapPartsRailMover::start/end`. As ativações usam os
sinais do subpasso anterior.

**Paradas em trilhos.** `Motion.path_pauses: [{"distance": m, "seconds": s}]`
(só em trilhos que não repetem, `path_loop=false`) faz a plataforma parar `s`
segundos ao chegar a `distance` metros do início, nos dois sentidos; paradas em 0 e
no comprimento total são as paradas das pontas (`MapPartsRailMover::exeStopAtEnd`).
A primeira perna não para na própria posição inicial. O cronograma é pré-calculado
em `prepare`; sem `path_pauses` vale o ping-pong de velocidade constante de antes.
`validate` rejeita pausas em trilhos que repetem.

Reset e reset por máscara zeram os sinais, o estado das áreas, dos nós lógicos
(contagens de timer), os ângulos (`phase`), o relógio e o deslocamento dos
seguidores. O snapshot passa a incluir `active_signals`, `active_switch_areas` e
`awake_fire_bars` (`State::gravity_here` expõe a gravidade sob campos ativos e móveis); o layout das 64 observações **não** muda, portanto a
política não vê as barras. Fases sem `switch_areas` nem `fire_bar` mantêm o
comportamento anterior.

## Waypoints, recompensas e checkpoints

```json
{
  "id": "route_landing",
  "position": [13, 0.65, 0],
  "radius": 1,
  "reward": 0.2,
  "yaw": 0,
  "spawn": true,
  "respawn": true,
  "ordered": true,
  "variants": []
}
```

O contato usa a soma de `radius` com o raio do personagem. Cada waypoint é
visitado no máximo uma vez por episódio e concede `reward` somente nessa visita;
recompensa zero cria apenas um marcador/checkpoint. Pontos com `ordered: false`
são bônus independentes. Pontos ordenados seguem a ordem do array `waypoints`:
somente o próximo pode ser ativado, e os índices 18–21 da observação apontam
para ele antes de apontar para a estrela de objetivo. O requisito
`requires.waypoints` conta todos os waypoints visitados, ordenados ou não.

`spawn: true` permite que uma variação use `"spawn_waypoint": "route_landing"`.
`spawn` e `spawn_waypoint` na mesma variação são rejeitados como configuração
ambígua; sem `spawn_waypoint`, vale `variant.spawn` ou o início da fase. Ao
começar em um waypoint ordenado, ele e seus antecessores são considerados
visitados **sem conceder recompensas**, e a rota continua no ponto seguinte.
Não há seleção aleatória implícita de spawns.

Ao ser atingido, um waypoint com `respawn: true` vira o checkpoint atual. Morte,
perigo ou saída dos limites restaura posição/orientação e vida 8, mantém moedas,
estrelas, inimigos, progresso de rota e tempo, incrementa `deaths` e aplica a
penalidade de morte -5. Sem checkpoint alcançado, esses eventos continuam
encerrando o episódio. O limite `max_steps` sempre continua avançando.

O tutorial inclui uma rota ordenada e a variação `segment_landing`, que começa
em `route_landing`. Snapshots expõem `waypoints`, `next_waypoint`,
`respawn_waypoint` e `deaths`. O CLI genérico aceita, por exemplo:

```powershell
.\target\release\mario-rl.exe add levels\tutorial.json waypoints '{"id":"bonus","position":[4,1,0],"radius":1,"reward":0.5}'
```

## Gravidade de Galaxy

O vetor de fundo fica em:

```json
"gravity": {"mode": "uniform", "vector": [0, -25, 0]}
```

Um planeta combina uma plataforma esférica com um campo independente:

```json
{
  "id": "planet_gravity",
  "kind": "point",
  "center": [38, -4.5, 0],
  "radius": 12,
  "strength": 25,
  "priority": 10
}
```

Dentro da esfera de influência `radius`, a aceleração aponta para `center`,
com magnitude constante `strength`. Não é um campo newtoniano de intensidade
inversamente proporcional à distância. Se vários campos se sobrepõem, vence
o de maior `priority`. Fora deles vale a gravidade de fundo.

Campos `kind: "uniform"` usam a mesma esfera de influência, mas aceleram no
seu `vector`. O exemplo Center of the Universe usa essa transição para
estabilizar a orientação da arena depois do percurso planetário.

## Regeneração dos exemplos

As fases são arquivos independentes e podem ser editadas diretamente. O
gerador é opcional e usa somente a biblioteca padrão de Python:

```powershell
python tools/generate_levels.py --output levels_generated
```

Sem `--output`, ele sobrescreve os seis exemplos de `levels/`. Use outro
diretório para comparar mudanças antes de substituir arquivos editados.

## Referências e caminho para fidelidade

As referências servem para estudar estrutura e mecânicas; o gerador não
transcreve seus mapas nem depende delas durante a execução:

- [Super Mario 64, diretório TTC](https://github.com/n64decomp/sm64/tree/master/levels/ttc)
- [Definições das missões de SM64](https://github.com/n64decomp/sm64/blob/master/text/us/courses.h)
- [Decompilação de SM64 DS](https://github.com/tangosdev/sm64ds-decomp)
- [Petari, Super Mario Galaxy](https://github.com/SMGCommunity/Petari)
- [Garigari, Super Mario Galaxy 2](https://github.com/SMGCommunity/Garigari)

Os projetos de decompilação e seus dados de jogo são questões distintas:
seus READMEs explicam a necessidade de uma cópia do jogo para obter os assets.
Para uma fase fiel, é preciso converter colisão, objetos, cenários e scripts
extraídos localmente e validar a física contra trajetórias do jogo. Esta
versão fornece uma base editável para esse trabalho, com seus limites
registrados em cada arquivo.

## Moedas roxas e azuis, e limite de tempo por variação

- `kind: "purple_coin"` (Galaxy) e `kind: "blue_coin"` (Sunshine) incrementam contadores próprios (`purple_coins`, `blue_coins`) e **não** somam a `coins`. `requires` aceita `purple_coins` e `blue_coins`, por exemplo para uma estrela que só surge com 100 moedas roxas.
- Uma variação pode ter `max_steps` próprio (limite de cometa ou de missão). Sem ele vale o `max_steps` da fase. O valor precisa ser positivo e o episódio é truncado ao atingi-lo.
- A observação de 64 valores não muda: itens roxos e azuis aparecem na lista de colecionáveis próximos com tipos próprios (0,35 e 0,4).
