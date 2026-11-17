# Movimentação de SM64 com libsm64

Além do simulador Rust rápido, o projeto oferece um backend opcional com a
**movimentação portada de Super Mario 64**, por meio de
[libsm64](https://github.com/libsm64/libsm64). Ele torna possível testar e
treinar uma instância com esse controlador sobre colisão importada, e gravar
trajetórias para comparar com a física aproximada do backend rápido.

É uma biblioteca externa separada, compilada em `local_assets/libsm64/dist/`.
Ela usa a ROM US fornecida em `roms/baserom.us.z64` para obter animações e
texturas em memória. Nenhuma ROM é baixada ou incorporada à biblioteca do
framework. A ROM suportada tem SHA-1
`9bef1128717f958171a4afac3ed78ee2bb4e86ce`.

## Compilar e executar

```powershell
python tools/build_libsm64.py --fetch --jobs 4
python tools/sm64_reference.py --rom roms/baserom.us.z64 --level levels/ttc_sm64_static.json --steps 240 --jump-at 120 --output runs/sm64_reference_ttc.jsonl
```

`--fetch` só cria um checkout quando ele ainda não existe. A revisão padrão
fixada é `fd11813208272b4271d92bd92feb8f3fdbe61be5`. O build usa GCC/MinGW já
instalado, sem mudar a toolchain global, sem exigir SDL/GLEW e sem compilar o
programa gráfico de demonstração. `--cc` aceita o caminho do compilador e
`--source` permite outro checkout. Fontes, objetos e biblioteca ficam fora do
versionamento. O manifesto do build registra revisão, compilador, flags e
SHA-256 da biblioteca.

O gerador de geometria do próprio libsm64 busca dois arquivos C públicos de
Mario em uma revisão fixa de `n64decomp/sm64`. Essa preparação ocorre dentro
do checkout externo, e não altera as fontes Rust ou a ROM.

Na execução verificada neste projeto, o ponto inicial original de TTC fica
com os pés em Y=-48.22 m. Depois de 120 quadros sem ações, um único quadro de
A produz um salto de aproximadamente 0.965 m, seguido de pouso na mesma altura
e saúde 8. O arquivo gravado tem 241 estados. Segurar A por mais quadros muda
a altura, conforme a mecânica de salto variável do controlador.

## API Python e Gymnasium

```python
from mario_rl.reference import SM64ReferenceEnv

env = SM64ReferenceEnv(
    "levels/ttc_sm64_static.json",
    "roms/baserom.us.z64",
    variant="star_01",
)
obs, info = env.reset(seed=42)
obs, reward, terminated, truncated, info = env.step([0, 0, 1, 0, 0])
print(info["state"])  # posição dos pés, velocidade, ação e animação do libsm64
env.close()
```

Para gravação e controle direto, `SM64Reference` oferece `reset()`,
`tick(action)`, `state()`, `close()` e gerenciador de contexto. `library=` ou
`LIBSM64_LIBRARY` pode selecionar outra biblioteca compatível. A DLL padrão
no Windows é `local_assets/libsm64/dist/libsm64.dll`.

As ações são `[stick_x, stick_y, A, Z, unused]`, com analógico de -1 a 1 e
botões ativados acima de 0.5. O analógico usa o referencial da câmera fixa
do libsm64. A quinta ação não representa giro Galaxy; B não está atribuído
nesta interface. São 30 quadros de simulação por segundo.

`state()` informa a posição dos **pés** em metros e velocidade em m/s. Isso
é diferente do centro da esfera observado no backend Rust. O reset faz um
quadro nativo sem ações para preencher o estado, registrado em `info`.

As 64 observações têm um contrato próprio: posição/100 nos índices 0–2,
velocidade/20 em 3–5, seno/cosseno da direção em 6–7, saúde/8 em 8, moedas/100
em 9, moedas vermelhas/8 em 10, estrelas em 11, deslocamento para o próximo
waypoint ordenado ou, quando não houver um, para o colecionável mais próximo/100
em 12–14, fração do limite de passos em 15 e zeros nos demais. **Checkpoints do
backend Rust não são intercambiáveis** com esse contrato.

## Fidelidade e eficiência

A movimentação vem do código decompilado portado pelo libsm64, em vez das
equações aproximadas do núcleo Rust. Isso não transforma a biblioteca no
runtime completo do jogo: o port tem suas próprias adaptações, e não há
garantia de correspondência de todos os casos com o console original.

Esta integração aceita colisão triangular e caixas, estáticas ou móveis, em
perfis SM64/DS. Objetos com `motion` são criados pela API de objetos de
superfície do libsm64 e atualizados antes de cada tick. São suportados
`rotate`, `ping_pong`, `swing` e translação por `path`/`path_speed`; uma
trajetória pode ser combinada com esses movimentos, e `time_scale` da variante
afeta o tempo dos mecanismos. Mario pode ser transportado por uma plataforma
móvel. O helper privado `_surfaces` continua aceitando apenas geometria
estática: o backend separa os objetos dinâmicos antes de chamá-lo.

Em um mapa DS, o controlador continua sendo o de **SM64**, e não a movimentação
original de DS. Perfis Galaxy, gravidade regional e esferas são recusados
explicitamente. `surface_velocity` ainda não produz esteiras; os objetos que
usam esse recurso são identificados em `unsupported_surface_velocity`. Use
`ttc_sm64_static.json` para a colisão estática importada de TTC ou
`tick_tock_clock_original.json` para incluir os mecanismos móveis descritos no
JSON. Esses movimentos são aproximações determinísticas dos parâmetros
importados, não a execução dos behavior scripts nem uma reprodução completa da
lógica do relógio original.

O adaptador Gym processa moedas, estrelas, waypoints e requisitos simples em
Python. Ele segue o mesmo contrato de [LEVELS](LEVELS.md): bônus únicos, rota
ordenada, `spawn_waypoint` e checkpoints com `deaths`, preservando o tempo do
episódio no respawn. Começar em um waypoint ordenado não concede as recompensas
anteriores. Os snapshots incluem `waypoints`, `next_waypoint`,
`respawn_waypoint` e `deaths`.

Os eventos dinâmicos de [LEVELS](LEVELS.md#eventos-dinâmicos) (`switches`,
`breakables`, `spawn`) seguem a mesma regra do núcleo Rust, na mesma ordem:
interações de ground pound, spawn por requisitos, coleta e novo spawn por
requisitos. O ground pound é detectado pelas ações reais do libsm64
(`ACT_GROUND_POUND` / `ACT_GROUND_POUND_LAND`); o switch exige a aterrissagem.
O adaptador não coleta itens antes de ativados. Testes sem ROM cobrem as regras;
a detecção das ações foi verificada com a ROM local.

Inimigos, scripts de missão e interações originais não são executados, e o RNG
original não é reproduzido. O critério de coleta é aproximado e aparece como
limitação na API. O limite de passos usa `truncated`, enquanto morte sem
checkpoint, saída dos limites sem checkpoint e sucesso usam `terminated`.

Há **um mundo por processo**, com lock durante toda a sua vida e chamadas
nativas serializadas. libsm64 troca ponteiros globais internamente; criar
vários IDs de Mario no mesmo mundo não fornece ambientes de RL independentes.
Use processos separados para isolamento. Este backend não é uma alternativa
vetorizada ao lote Rust e não promete a mesma taxa de passos.

A execução não abre janela, renderer ou áudio. A API nativa atual ainda exige
buffers de geometria válidos e processa a árvore de animação/geometria em cada
quadro. Os buffers são reutilizados; passar `NULL` não é um modo seguro de
desativar essa etapa. Suprimir toda a árvore poderia alterar atualizações de
animação usadas pelos estados do personagem, por isso o backend preserva essa
etapa ao avaliar fidelidade.

## Verificação e procedência

```powershell
python -m unittest discover -s tests -p test_sm64_reference.py -v
```

Os testes básicos verificam ABI C, padding, orientação de pisos e a rejeição
de movimento pelo helper exclusivamente estático. Quando a ROM e DLL locais
existem, também verificam repouso, salto, pouso, estados finitos, reset e
isolamento do mundo. Um controle sintético confere que uma caixa `ping_pong`
transporta Mario sem ações, e outro teste executa os 51 objetos dinâmicos da
variante `star_01_slow` de TTC por 120 ticks. O fluxo de waypoints cobre
recompensa única, spawn em segmento e respawn com preservação de passos. O
adaptador também passou pelo `gymnasium.utils.env_checker.check_env`.

As referências técnicas são o [header público](https://github.com/libsm64/libsm64/blob/fd11813208272b4271d92bd92feb8f3fdbe61be5/src/libsm64.h),
o [tick do controlador](https://github.com/libsm64/libsm64/blob/fd11813208272b4271d92bd92feb8f3fdbe61be5/src/libsm64.c)
e o [adaptador de geometria](https://github.com/libsm64/libsm64/blob/fd11813208272b4271d92bd92feb8f3fdbe61be5/src/gfx_adapter.c).
O checkout conserva sua própria licença. Dados do jogo obtidos da ROM
continuam fora da licença MIT do framework.
