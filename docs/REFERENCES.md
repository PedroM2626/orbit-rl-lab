# Referências e fidelidade

Verificação das fontes primárias: 16/11/2026. Este projeto implementa um simulador próprio, com fases procedurais e importadores para dados dos jogos fornecidos localmente. Ele não executa as decompilações abaixo. ROMs e discos permanecem como entradas locais; não são incorporados ao código do framework. Os nomes das fases identificam o conteúdo; não representam certificação de equivalência.

| Jogo | Fonte primária | O que a fonte estabelece |
| --- | --- | --- |
| Super Mario 64 | [n64decomp/sm64](https://github.com/n64decomp/sm64) | O README descreve a decompilação completa de cinco versões e exige uma cópia do jogo para extrair assets. |
| Super Mario 64 DS | [tangosdev/sm64ds-decomp](https://github.com/tangosdev/sm64ds-decomp) | O README distingue funções correspondentes, ligadas e portadas; ROM e assets são fornecidos localmente pelo usuário. As porcentagens são mutáveis e não são usadas como garantia de funcionalidade aqui. |
| Super Mario Galaxy | [SMGCommunity/Petari](https://github.com/SMGCommunity/Petari) | O README ainda descreve o projeto como trabalho em andamento, separa progresso de código e ligação e exige uma cópia do jogo. Uma decompilação não é automaticamente um port nativo. |
| Super Mario Galaxy 2 | [SMGCommunity/Garigari](https://github.com/SMGCommunity/Garigari) | O README descreve trabalho em andamento, sem assets e com extração local do disco. Não é correto tratar todas as quatro decompilações como igualmente completas e prontas para RL. |

## Caminho para correspondência com o jogo original

Os pontos de partida de SM64 incluem [mario_step.c](https://github.com/n64decomp/sm64/blob/master/src/game/mario_step.c), [mario_actions_moving.c](https://github.com/n64decomp/sm64/blob/master/src/game/mario_actions_moving.c), [mario_actions_airborne.c](https://github.com/n64decomp/sm64/blob/master/src/game/mario_actions_airborne.c) e [dados de Tick Tock Clock](https://github.com/n64decomp/sm64/tree/master/levels/ttc). A física desses arquivos não foi incorporada. O exemplo de TTC importado de código público registra commit, URLs e hashes no próprio JSON. Para equivalência de comportamento, ainda é necessário completar estados de missão, portar as máquinas de estados da física e comparar trajetórias contra o jogo. As fases procedurais são autorais e aproximadas. Os arquivos de Galaxy com sufixo `_original.json` contêm colisões KCL e colocações importadas dos discos locais, com parâmetros e registros originais preservados; os limites de comportamento estão documentados em [IMPORT_GALAXY.md](IMPORT_GALAXY.md).

A gravidade em Galaxy exige tanto campos direcionais/radiais quanto a adaptação do referencial de movimento, colisões e orientação do personagem. A implementação deste framework usa um modelo simplificado de campos de gravidade e não a máquina de estados de MarioGalaxy dos jogos.

## API de treinamento e escolha de backend

A interface segue a separação de `terminated` e `truncated` definida no [contrato Env do Gymnasium](https://gymnasium.farama.org/api/env/). Terminação é uma condição do jogo; truncamento é o limite de tempo. O treinador deve tratar o valor do estado final corretamente no segundo caso.

Rust foi escolhido como backend inicial para simulação CPU sem renderização e com controle explícito de alocações. A ABI C permite usar NumPy e PyTorch sem recompilar bindings Python. Isso é uma escolha de arquitetura para este projeto, não a afirmação de que Rust é sempre mais rápido que JAX.

[JAX JIT](https://docs.jax.dev/en/latest/jit-compilation.html) e [`vmap`](https://docs.jax.dev/en/latest/automatic-vectorization.html) são alternativas para simulação funcional em lotes. Um backend inteiramente JAX pode reduzir transferências CPU/GPU em grandes lotes; não está implementado aqui. O exemplo de treinamento PyTorch usa o simulador CPU, portanto o custo de transferência deve entrar na medição. Nenhuma taxa de passos por segundo é prometida sem benchmark no hardware de destino.
