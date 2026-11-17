# Tick Tock Clock: colisão original e movimento de referência

```powershell
python tools/import_sm64_dynamic.py `
  --source local_assets/sm64_source `
  --output levels/tick_tock_clock_original.json `
  --rom roms/baserom.us.z64 `
  --force
```

O importador lê um checkout local de `n64decomp/sm64`. Reutiliza o parser de
`tools/import_sm64.py` para os arrays `COL_VERTEX` / `COL_TRI`, posições do
script e objetos macro; não executa C ou código do jogo e não baixa recursos.
O argumento opcional `--rom` registra nome, tamanho e SHA-256 para rastreabilidade.
A geometria vem do checkout, e a correspondência entre o ROM e esse checkout
não é validada por este importador. Nenhum ROM é necessário no treinamento.

`--output` também aceita o alias `--out`. `--force` substitui atomicamente um
arquivo existente. Sem ele, a publicação recusa sobrescrita. `--scale` é a
conversão de unidades do SM64 para metros, com padrão `0.01`.

`--base-level caminho.json` permite acrescentar a geometria dinâmica a um
TTC estático já importado, preservando campos adicionais do documento. Sem esse
argumento, a parte estática e as posições selecionadas são importadas novamente
dos arquivos locais. `--origin-url` acrescenta links de origem aos registros de
arquivos; use um prefixo de URL fixado a um commit, por exemplo o prefixo
`https://github.com/n64decomp/sm64/blob/<commit>`.

## O que é original

O documento preserva vértices, índices de triângulos e rótulos de superfícies
dos arquivos `levels/ttc/*/collision.inc.c`, em metros, e as posições, yaw,
parâmetros e linhas de `levels/ttc/areas/1/macro.inc.c`. Cada malha registra
esses campos em `source`. A origem inclui SHA-256 dos arquivos lidos e o commit
Git local, quando disponível.

A referência local inicial usada no desenvolvimento foi o commit `9921382`.
O importador não depende desse commit específico e registra a revisão que
realmente foi lida. A lista de modelos / comportamentos é conferível em
`include/macro_presets.inc.c`; os parâmetros dos mecanismos vêm de
`src/game/behaviors/ttc_*.inc.c`, `include/object_constants.h` e
`src/game/obj_behaviors_2.c`.

No checkout de referência, o resultado contém 58 posições de objetos com
colisão, 12 modelos de colisão dinâmica, o terreno estático e seis estrelas
selecionadas do script, além de uma estrela de referência para 100 moedas.
Há três cópias condicionais por relógio para cada
posição: 175 malhas e 24 variantes no arquivo completo. Somente as malhas da
variante escolhida participam do ambiente compilado. As cópias permitem taxas
diferentes por mecanismo no relógio rápido, sem depender de um único fator
global de tempo.

As engrenagens 2D pequenas / grandes são puramente visuais: seus arquivos de
colisão são vazios e o comportamento só carrega colisão para o ponteiro. O
importador registra essas omissões, sem fabricar superfícies para elas.

## O que é aproximado

Todos os adaptadores de movimento são marcados como `reference_approximation`
em `motion_reference`. Isso distingue os dados de colisão das máquinas de
estado que não são executadas.

| Mecanismo | Referência usada |
| --- | --- |
| Cubo / prisma rotativo | Giro contínuo médio no eixo de roll local; os intervalos, o mergulho e as rotações em degraus são aproximados |
| Pêndulo | Oscilação angular senoidal, amplitude inicial original e período aproximado a partir da aceleração original |
| Esteira | Malha imóvel e `surface_velocity` constante: 1,26 m/s no lento, 2,52 m/s no rápido, zero parado, orientada pelo yaw |
| Barra que sai da parede | Trilho uniforme entre a origem e o avanço de 250 unidades; recuo, aceleração, overshoot e atrasos são aproximados |
| Hexágono / triângulo | Rotação de yaw com 200 / 400 unidades angulares por frame no lento / rápido |
| Bloco do poço | Trilho de 330 unidades, com período médio incluindo os tempos de espera; o relógio parado inicia no topo |
| Elevador | Trilho entre origem e o pico definido pelo parâmetro macro, a 6 / 10 unidades por frame |
| Ponteiro | Rotação média no sentido horário; os incrementos e a aproximação de yaw são preservados como parâmetros de referência |
| Spinner | Rotação de pitch com 200 / 600 unidades angulares por frame no lento / rápido |

As conversões angulares usam 65.536 unidades por volta e a referência de 30
frames por segundo do jogo. A física do agente continua sendo a física do
framework. Contato, transporte por plataformas e esteiras usam o simulador
Rust, sem executar os comportamentos do SM64.

## Relógios e missões

Por padrão, cada missão do importador estático ganha variantes `*_slow`,
`*_fast` e `*_stopped`. `--clock slow`, `--clock fast` ou `--clock stopped`
gera somente a configuração pedida. As malhas usam máscaras `variants` e as
estrelas mantêm IDs / requisitos existentes. A variante padrão é a missão
padrão do documento estático no primeiro relógio solicitado.

Não há variante que pretenda executar `TTC_SPEED_RANDOM`: o RNG sincronizado,
atrasos aleatórios e reversões das máquinas de estado originais não foram
portados. Essas ausências aparecem em `metadata.import_report`.

## Moedas e objetivo de 100 moedas

O arquivo contém 33 entidades de moedas com valor total disponível de 126.
Oito moedas vermelhas e duas moedas amarelas vêm diretamente do importador
estático; as adaptações restantes são registradas individualmente em `source`.

| Preset original | Representação no ambiente |
| --- | --- |
| `macro_blue_coin_switch` | Entidade `switches` (`ground_pound`) na posição original; região de gatilho, sem a colisão sólida do modelo |
| `macro_hidden_blue_coin` | Moeda de valor 5 na posição original, dormente até o switch mais próximo receber um ground pound; expira 240 passos depois (`blue_coin.inc.c`: 200 quadros + 20 piscadas de 2 quadros, a 30 FPS) |
| `macro_box_three_coins` / `macro_box_ten_coins` | Entidade `breakables` com o hitbox original (raio 40, altura 30) e uma moeda de valor 3 / 10 liberada na posição da caixa quando ela é quebrada por ground pound; as moedas individuais e sua física não são executadas |
| `macro_coin_line_horizontal` | Cinco moedas com offsets locais exatos de −320, −160, 0, 160 e 320 unidades no eixo Z, orientadas pelo yaw; a altura usa projeção de referência no terreno estático |

Os offsets da formação vêm de `src/game/behaviors/coin.inc.c`, e a transformação
relativa é definida em `src/game/object_helpers.c`. A projeção não executa o
carregamento de pisos de todos os atores originais e pode diferir da inicialização
do jogo completo.

Cada relógio tem a variante `hundred_coins_*`. Seu objetivo é uma estrela com
`requires.coins = 100` e `spawn = {"trigger": "requirements", "at": "player"}`:
ela só existe ao atingir 100 moedas e nasce onde o jogador estava, como no jogo
(`interact_coin` → `bhv_spawn_star_no_level_exit`). A animação de salto da
estrela não é modelada. A posição em `position` é só o valor de reserva do
schema e não é usada quando `at` é `player`.

Eventos portados: switch → moedas azuis temporizadas, caixa → moedas e estrela
de 100 moedas no jogador (veja [LEVELS](LEVELS.md#eventos-dinâmicos)). O
resumo está em `import_report.dynamic_event_entities`. Loot de inimigos,
punch/dive para quebrar caixas, polos, câmera e comportamentos de inimigos
continuam parciais. Ter a colisão original não garante que todas as rotas e missões sejam
completáveis com a física aproximada. Inspecione os registros e valide a
travessia antes de usar uma missão como avaliação de fidelidade ao jogo.
