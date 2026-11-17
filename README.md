# Mario RL 3D

Framework local de reinforcement learning com núcleo **Rust**, física sem renderização, ambientes em lote paralelizados com Rayon, interface Python/Gymnasium, exemplo PPO e editor 3D offline.

Há dois caminhos de simulação: **Rust em lote**, com física própria e gravidade local, e um backend opcional **SM64**, com o controlador portado da decompilação compilado localmente e a ROM US do usuário. Os níveis originais foram importados dos dados locais, e os mapas autorais permanecem como currículos.

**Estado desta versão:** é um framework executável com dados originais e suporte a treinamento, não um port completo dos quatro jogos. A física Rust é aproximada; vários atores, switches, a sequência de Bowser e as missões originais de DS ainda estão incompletos. Consulte [a matriz de conteúdo e fidelidade](docs/STATUS.md) antes de tratar uma fase importada como reprodução integral.

## Executar

Windows / PowerShell, na raiz do projeto:

```powershell
.\tools\build.ps1 -Test
python -m pip install -e "python[train]"
python examples/smoke.py --gym-check
python editor/server.py
```

Abra [o editor local](http://127.0.0.1:8765). O editor usa Three.js incluído no repositório e funciona sem CDN. Clique em **Jogar** para controlar a mesma física Rust usada no treinamento. WASD move, Espaço salta, Shift agacha e E gira no perfil Galaxy.

`tools/build.ps1` usa MSVC se o linker estiver no ambiente; caso contrário instala/seleciona a toolchain GNU do Rust sem alterar a configuração global. Em Linux/macOS, ou em um terminal MSVC configurado:

```sh
cargo build --release
cargo test
python -m pip install -e 'python[train]'
```

O editor sozinho exige apenas Python. A simulação interativa exige a biblioteca Rust compilada. A interface de treino básica exige NumPy; Gymnasium e PyTorch são extras.

## Fases

Dados originais disponíveis nesta máquina:

| Arquivo | Conteúdo importado |
| --- | --- |
| `levels/tick_tock_clock_original.json` | Colisão original estática e móvel, estrelas, moedas/pacotes e variantes de relógio com movimentos de referência |
| `levels/ttc_ds_static.json` | 1.102 triângulos genuínos de DS; fase de inspeção, sem os objetos das missões |
| `levels/ttc_ds_original.json` | TTC de DS com entrada, objetos, CLPS e mecanismos do relógio (colisão e movimento lidos da ROM; alguns aproximados), 21 variantes de estrela × relógio |
| `levels/twisty_trials_original.json` | As duas missões com colocações, rotações e trilhos próprios; 2.290 triângulos |
| `levels/sweet_sweet_original.json` | Colisões, posicionamento, trilhos, moedas e estrela; 14.716 triângulos |
| `levels/center_of_the_universe_original.json` | 16.823 triângulos, 32 campos de gravidade, objetos, inimigos e Grand Star; scripts de Bowser incompletos |
| `levels/luigis_purple_coins_original.json` | Toy Time Galaxy, cenário 5: 150 moedas roxas (100 abrem a estrela) e limite de 180 s (valor da wiki, não do disco) |
| `levels/luigis_purple_coin_chaos_original.json` | Mario Squared Galaxy, cenário 2: 100 moedas roxas e limite de 120 s lido do disco; sem piso que some, veneno ou perseguidores |
| `levels/sms_<cena>_original.json` (20 arquivos) | Fases secretas de Super Mario Sunshine (`*_ex*`): colisão, moedas, switch de moedas vermelhas e Shines; sem FLUDD, água, inimigos ou objetos móveis. Veja [IMPORT_SUNSHINE](docs/IMPORT_SUNSHINE.md) |

Os seguintes percursos autorais também estão disponíveis para currículo e edição:

| Arquivo | Variações e mecânicas |
| --- | --- |
| `levels/tick_tock_clock.json` | 6 missões + 100 moedas; torre, pêndulos, ponteiros, elevadores e blocos giratórios |
| `levels/tick_tock_clock_ds.json` | 8 missões, incluindo a coleta de estrelas prateadas; personagens DS simplificados |
| `levels/twisty_trials.json` | Spinning and Spinning e Double Time; plataformas giratórias |
| `levels/sweet_sweet.json` | Rocky Road e Speedster; plataformas, espinhos, moedas e inimigos |
| `levels/center_of_the_universe.json` | Percurso com planetas, gravidade local/radial e chefe simplificado |
| `levels/tutorial.json` | Duas missões curtas para integração e currículo |
| `levels/ttc_sm64_static.json` | Colisão estática original de TTC importada da decompilação pública: 730 vértices e 1.150 triângulos; mecanismos dinâmicos ainda ausentes |

Cada arquivo conserva seus dados e procedência; os importados incluem relatórios dos registros ainda não convertidos. Os jogos em `roms/` e a extração em `local_assets/` ficam excluídos do versionamento. Os dados derivados dos jogos conservam sua procedência e não recebem a licença MIT do código novo. Veja [o formato dos níveis](docs/LEVELS.md), [o editor](docs/EDITOR.md) e [as referências técnicas](docs/REFERENCES.md).

Para preparar novamente os níveis a partir da pasta `roms`, mantendo níveis já existentes:

```powershell
python tools/import_roms.py --roms roms --dolphin-tool E:\Dolphin-x64\DolphinTool.exe
```

Use `--dry-run` para ver os comandos e `--force` para regenerar explicitamente os arquivos. A imagem do Sunshine (ISO ou RVZ) é lida direto, sem DolphinTool; Galaxy 1/2 ainda precisam dele. Em uma instalação nova, a importação N64 requer um checkout local de `n64decomp/sm64` em `local_assets/sm64_source` ou `--sm64-source <pasta>`. Os importadores não modificam as ROMs. Há instruções específicas para [SM64 estático](docs/IMPORT.md), [TTC com mecanismos](docs/IMPORT_SM64_DYNAMIC.md), [DS](docs/IMPORT_DS.md), [Galaxy 1/2](docs/IMPORT_GALAXY.md) (inclui Luigi's Purple Coins e Chaos) e [fases secretas do Sunshine](docs/IMPORT_SUNSHINE.md).

## Treinar

```powershell
python examples/train_ppo.py --level levels/tutorial.json --num-envs 128
python examples/train_ppo.py --level levels/twisty_trials_original.json --variant double_time --num-envs 256
python examples/evaluate.py --checkpoint runs/ppo.pt --episodes 10
python examples/scripted_tutorial.py --variant both
```

O PPO salva métricas e checkpoints. `--normalize-obs` e `--normalize-reward` ativam normalização por médias móveis (a de observações é gravada no checkpoint e restaurada na avaliação); em testes curtos sem elas o treino colapsou. O exemplo testa o ciclo de treinamento; não inclui uma política já capaz de resolver as fases: nos testes feitos, a melhor execução teve 47 sucessos em 672 episódios na variante curta do tutorial. Observe taxa de sucesso e retorno por missão para avaliar aprendizado.

Para usar o controlador original de SM64, compile a dependência opcional e selecione o backend `sm64` com uma instância. O backend compartilha estado global nativo e suas observações diferem das do Rust; checkpoints conservam a identificação do backend.

```powershell
python tools/build_libsm64.py --fetch
python examples/train_ppo.py --backend sm64 --num-envs 1 --level levels/ttc_sm64_static.json --rom roms/baserom.us.z64
```

Veja [o contrato do backend SM64](docs/SM64_REFERENCE.md). Ele exige a ROM US suportada e não implementa a física de Galaxy ou de DS.

`scripted_tutorial.py` é um controlador determinístico de verificação que conclui as duas missões do tutorial com dez moedas e uma estrela. Ele consulta snapshots para testar a física e a conclusão dos objetivos; não é um agente aprendido.

Waypoints podem conceder recompensas únicas, formar rotas ordenadas, desbloquear estrelas por `requires.waypoints`, definir checkpoints de respawn e servir como início de uma variação com `spawn_waypoint`. O tutorial inclui `segment_landing` para treinar a partir do meio do percurso; recompensas anteriores ao spawn não são concedidas. O editor permite criar e configurar esses pontos visualmente. Veja [o formato e as regras](docs/LEVELS.md).

Colecionáveis também podem ficar dormentes até um evento: `switches` (ground pound) e `breakables` (caixas) liberam moedas — inclusive com tempo de vida, como as moedas azuis de Tick Tock Clock — e uma estrela pode nascer na posição do jogador ao atingir seus `requires` (estrela de 100 moedas). O importador de TTC já emite essas regras; veja [Eventos dinâmicos](docs/LEVELS.md#eventos-dinâmicos).

```python
import numpy as np
from mario_rl import BatchEnv

with BatchEnv("levels/tick_tock_clock.json", num_envs=256) as env:
    obs, info = env.reset(seed=42)
    actions = np.zeros((256, 5), dtype=np.float32)
    obs, reward, terminated, truncated, info = env.step(actions)
    # Os arrays são reutilizados: copie antes de armazenar em um rollout.
    done = terminated | truncated
    if done.any():
        obs, info = env.reset_done(done, seed=43)
```

Não há autoreset. Após fim do episódio, `step` mantém o estado e retorna recompensa zero até o reset. Seeds são aceitas/reservadas na API; os mapas atuais não têm ruído nem randomização de domínio. Repetições com as mesmas ações produzem os mesmos estados no mesmo build/plataforma.

As cinco ações são `[move_x, move_z, jump, crouch, spin]`. Botões ativam acima de 0.5; o salto depende da borda de subida. Com gravidade local, os eixos de movimento são projetados no plano tangente. Há corrida, controle no ar, saltos consecutivos, salto longo, mortal para trás, salto lateral, salto na parede, ground pound e giro Galaxy simplificados. Veja [o contrato da simulação](docs/SIMULATION.md) e [a interface Python](python/README.md).

## Terminal e desempenho

```powershell
.\target\release\mario-rl.exe validate
.\target\release\mario-rl.exe bench levels/tick_tock_clock.json --envs 256 --steps 1000 --json
python tools/benchmark.py --threads 1 4 8 16 --repeats 3
.\target\release\mario-rl.exe rollout levels/tutorial.json --steps 600 --output runs/rollout.jsonl
.\target\release\mario-rl.exe set levels/tutorial.json /spawn/position '[0,0.55,1]'
.\target\release\mario-rl.exe add levels/tutorial.json platforms '{"id":"new_box","position":[40,-0.5,0],"size":[4,1,4]}'
```

`validate` verifica referências, IDs, dimensões e parâmetros. `set` usa JSON Pointer; `add` adiciona uma entidade. Ambos validam antes de substituir o arquivo. O editor também permite salvar/exportar JSON, adicionar objetos, ajustar rotação/movimento e visualizar campos de gravidade. O gerador `python tools/generate_levels.py` recria os exemplos e **sobrescreve** os arquivos correspondentes; mantenha cópias de mapas editados.

O núcleo usa `f32`, passo fixo, quatro subpassos por ação, BVH para colisão estática e malhas, geometria compartilhada entre instâncias e buffers contíguos reutilizados na fronteira C/Python. Não há parsing JSON, alocação de objetos de cena ou renderização no loop normal de `step`. Lotes a partir de 64 instâncias usam Rayon. Ajuste `RAYON_NUM_THREADS` antes de iniciar o processo para medir o efeito na sua CPU.

O benchmark inclui física, observações de estado e resets; não inclui a rede neural nem renderização. Rust/CPU foi escolhido para esta implementação de colisões e mecanismos heterogêneos. Não há evidência aqui de que seja mais rápido que todo backend JAX: o simulador não roda na GPU e não é diferenciável. `--device cuda` do PPO move apenas a política para GPU.

As medições reproduzíveis da máquina de desenvolvimento ficam em [benchmarks](docs/BENCHMARKS.md), com os resultados brutos em `benchmarks/latest.json`.

## Estrutura

```text
src/           schema, colisão/BVH, física, lote, C ABI e CLI
levels/        arquivos de fases autocontidos
python/        interface ctypes e adaptador Gymnasium
examples/      smoke test e PPO
editor/        editor Three.js + servidor Python local
tools/         build, gerador, importação N64/DS/Wii/GameCube e referência SM64
tests/         testes de comportamento da simulação
docs/          contratos, referências, formato e limites
```
