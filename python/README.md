# Interface Python

Na raiz do repositório:

```powershell
cargo build --release
python -m pip install -e "python[train]"
python examples/smoke.py --gym-check
python examples/scripted_tutorial.py --variant both --record runs/tutorial.jsonl
python examples/train_ppo.py --level levels/tutorial.json --num-envs 128
python examples/evaluate.py --checkpoint runs/ppo.pt --episodes 20
```

`pip install -e python` instala apenas NumPy. O extra `gym` acrescenta Gymnasium, e `train` acrescenta Gymnasium e PyTorch. A biblioteca nativa precisa ser compilada separadamente. Se estiver fora do repositório, defina `MARIO_RL_LIBRARY` como o caminho absoluto da DLL/so/dylib produzida pelo Cargo.

```python
import numpy as np
from mario_rl import BatchEnv

with BatchEnv("levels/twisty_trials.json", num_envs=256, seed=42) as env:
    obs, info = env.reset(seed=42)
    actions = np.zeros((env.num_envs, env.action_dim), dtype=np.float32)
    for step in range(1000):
        obs, reward, terminated, truncated, info = env.step(actions)
        done = terminated | truncated
        # Leia/copie a observação final antes de resetar. Ela importa para
        # bootstrap de valor quando truncated=True e terminated=False.
        if done.any():
            obs, info = env.reset_done(done, seed=step + 43)
```

As ações são `[move_x, move_z, jump, crouch, spin]`, com componentes em `[-1, 1]`; botões são ativados acima de `0.5`. A dimensão de observação é consultada na biblioteca. `BatchEnv` retorna os arrays de trabalho internos: `step`, `reset` e `reset_done` sobrescrevem seus valores. Use `.copy()` para guardar transições. Não há autoreset. Um ambiente encerrado precisa de reset antes de iniciar outro episódio.

`BatchEnv.state(index)` retorna um snapshot JSON para inspeção e não deve entrar no loop de treinamento. Com waypoints, o snapshot inclui `waypoints`, `next_waypoint`, `respawn_waypoint` e `deaths`; com eventos dinâmicos, `spawned_collectibles`, `collectible_positions`, `expired_collectibles`, `activated_switches` e `broken_breakables`; os contadores `purple_coins` e `blue_coins` acompanham `coins`; o tutorial oferece a variação `segment_landing` para iniciar em um checkpoint. Recompensas, requisitos, rota ordenada e respawn seguem [o formato de fases](../docs/LEVELS.md). Cada instância deve ser acessada de uma thread por vez. A chamada nativa libera o GIL; instâncias independentes podem executar em threads distintas. O backend Rust também pode paralelizar o lote, portanto meça o efeito de múltiplas threads/processos antes de aumentá-los.

Para uma instância no contrato Gymnasium:

```python
from mario_rl import MarioEnv

env = MarioEnv("levels/tutorial.json")
obs, info = env.reset(seed=42)
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
env.close()
```

O exemplo PPO grava métricas JSONL e checkpoints PyTorch. `--normalize-obs` normaliza as observações por média/desvio móveis, guardados no checkpoint (a avaliação os restaura; checkpoints antigos continuam carregando); `--normalize-reward` escala as recompensas pelo desvio do retorno descontado e só vale no treino. `--log-std-init` e `--entropy` ajustam a exploração. Ele usa GAE com bootstrap no estado final de um truncamento, interrompe o traço entre episódios e avalia a política gaussiana antes de `tanh` para calcular as razões de probabilidade. A regularização de entropia usa a gaussiana de base. A política processa observações de estado; não há renderização de imagens durante treinamento. `--device cuda` move somente a política para GPU: o simulador continua na CPU, com transferências por passo.

As métricas PPO incluem `success_rate` nos últimos 100 episódios completos e `total_success_rate` acumulada; ambas ficam `null` antes da primeira conclusão. `evaluate.py` carrega o checkpoint e mede sucesso, retorno e duração em episódios separados, usando `tanh` da média da política por padrão. `--sample --seed 42` avalia ações amostradas com semente fixa. `--max-steps` acrescenta um limite externo, contabilizado separadamente dos truncamentos do simulador. `--record runs/evaluation.jsonl` seleciona um único ambiente e grava ações/recompensas/estados. O caminho da fase e a variante vêm do checkpoint, com sobrescrita por `--level` e `--variant`.

O script é uma linha de base executável. Não foi apresentado como agente treinado que já resolve as fases nem como benchmark de melhor algoritmo. Ajuste recompensas, orçamento e arquitetura ao objetivo experimental.

`scripted_tutorial.py` é uma verificação separada: segue waypoints fixos, salta os três intervalos e volta para recuperar moedas. Usa snapshots de estado para conferir que as missões `main` e `coin_route` terminam com dez moedas e uma estrela. Esse controlador não aprende e não representa desempenho de RL.

O backend padrão é `--backend rust`, com lotes nativos e física aproximada. Para usar a movimentação portada de SM64 sobre colisão importada, compile o [backend de referência](../docs/SM64_REFERENCE.md) e execute:

```powershell
python examples/train_ppo.py --backend sm64 --num-envs 1 --level levels/ttc_sm64_static.json --rom roms/baserom.us.z64 --checkpoint runs/sm64.pt
python examples/evaluate.py --checkpoint runs/sm64.pt --episodes 10
```

O backend `sm64` tem um mundo global por processo e exige `--num-envs 1`. Ele aceita malhas e caixas estáticas ou móveis, com `rotate`, `ping_pong`, `swing` e trajetórias `path` descritas no JSON, mas sem gravidade Galaxy. `surface_velocity` ainda não implementa esteiras, e esferas e gravidade regional não são suportadas. A referência usa a movimentação de SM64; moedas e objetivos são avaliados pelo wrapper, enquanto inimigos e scripts originais não são executados e o RNG original não é reproduzido. Os movimentos importados são determinísticos e não equivalem ao runtime completo do jogo. Seus eixos de ação e suas 64 observações têm outro contrato. Os checkpoints registram o backend e o layout; a avaliação restaura backend/ROM salvos e recusa troca de backend incompatível. Checkpoints antigos sem essa identificação são tratados como Rust. A referência não oferece o paralelismo nem a vazão do simulador Rust em lote.
