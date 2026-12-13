# Mundos jogáveis e câmera do editor

## Como experimentar

Execute `python editor/server.py` e abra o editor no endereço mostrado pelo servidor.
Em **Level**, procure **DS / … / Playable** ou **Sunshine / … / Playable**.
Use **Detailed** e **Follow** para ver materiais, sombras, personagens articulados
e a câmera de perseguição. As alterações visuais são do editor. As imagens de
treino continuam a usar o rasterizador selecionado pelo experimento.

Em **Avatar lab · galaxy**, selecione **Yoshi / Tongue and fruit**. Pressione
**E** junto ao ovo, solte e pressione **E** novamente para alcançar o primeiro
inimigo. A língua usa as fases da captura sem alvo. O alcance de até 3,6 m,
o cone frontal e a coleta de um alvo visível por ação são aproximações.
A língua alcança inimigos do tipo `goomba` que aceitam pisão, moedas comuns e
roxas e as três frutas. Paredes e plataformas móveis podem bloquear a coleta.
A pimenta concede corrida, a fruta azul permite subir e a amarela revela o
piso marcado como `BULB`. Desmontar encerra esses poderes. Use **Shift + Espaço**
para desmontar. O laboratório ativa o salto medido e a fuga após dano.

A câmera usa a gravidade local, antecipa a direção da corrida e testa três raios
contra a colisão atual. A distância diminui imediatamente diante de obstáculos.
A sombra de contato usa o piso abaixo do personagem. A projeção de texturas
acompanha a malha durante o movimento. A opção `path_ease: true` suaviza
aceleração e frenagem nos pontos de uma trajetória, mantendo os horários de
chegada. Essa opção exige um caminho com velocidade positiva e sem pausas.

## O que foi verificado em 12 de dezembro de 2026

| Mapas | Variantes | Objetivos de fase | Desafios de treino |
|---|---:|---:|---:|
| 14 de DS | 121 | 42 | 23 |
| 9 de Sunshine | 41 | 20 | 19 |

Os filtros sem objetivo suportado permanecem disponíveis para exploração.
Os desafios **Practice** exigem coletar itens ou derrotar inimigos e voltar
ao local do primeiro pouso. Os pontos de retorno são calculados no simulador.
As metas que usam moedas vermelhas e estrelas prateadas consideram os objetos
decodificados no mapa. Em mapas com subáreas ausentes, a quantidade pode diferir
da missão original.

Os testes cobrem 90 passos neutros por variante, 104 contatos finais, 57 eventos
por contadores e sete interruptores. Para isolar a lógica, o teste de contato
posiciona o personagem sobre o objetivo ou o interruptor e preenche os
contadores necessários. As cinco rotas abaixo foram validadas separadamente
desde a entrada, com semente zero e sem mortes.

| Arquivo em `levels/playable` | Variante | Passos |
|---|---|---:|
| `sm64ds_bombhei_map_play.json` | star_7 | 386 |
| `sm64ds_fire_land_play.json` | star_4 | 563 |
| `sm64ds_kaizoku_irie_play.json` | star_4 | 360 |
| `sm64ds_snow_land_play.json` | star_3 | 942 |
| `sunshine_sirena0_main_play.json` | main | 195 |

Neste computador, os arquivos de reprodução ficam em `runs/playable_routes`.
Selecione o nível correspondente e use **Load route** com o arquivo JSONL.
Os controles vieram de uma busca dirigida para cada objetivo. A conclusão por
uma política de aprendizado continua sem comprovação.

As 116 patrulhas calculadas sobre o terreno usam amostras de altura. Podem
atravessar obstáculos estreitos. Os movimentos de 37 mecanismos adicionais
de Sunshine usam eixos e ritmos estimados. As 13 malhas que já tinham movimento
mantêm a configuração importada. Faltam roteiros de chefes e história,
transições entre mapas, alguns atores, mudanças do nível da água e verificação
das demais rotas. Os materiais e modelos do editor são representações próprias.
Calibração de câmera, rigging e animações quadro a quadro permanece em aberto.

## Reprodução local

Com a biblioteca nativa compilada, os nove arquivos `levels/sunshine_*_main.json`
e a ROM local de DS, gere as cópias em `levels/playable`. O gerador recusa
sobrescrever arquivos por padrão. Use `--force` só para recriar cópias
geradas sem edições que precisem ser mantidas.

```powershell
python tools/build_playable_worlds.py --ds-rom (Get-ChildItem roms/*.nds).FullName --sunshine-dir levels
cargo test --test playable_worlds -- --ignored --nocapture
python tools/visual_pack.py verify
```

Se o pacote visual estiver ausente, gere-o com `python tools/visual_pack.py build`.
Os arquivos derivados dos jogos e o pacote gerado ficam locais.

## Paridade do relógio do DS

A multiplicação do ângulo continua em precisão simples. O cálculo do seno e
cosseno da meia rotação na CPU agora usa precisão dupla antes da conversão
para a rotação em precisão simples. Isso elimina diferenças de arredondamento
entre as bibliotecas GNU testadas. A GPU mantém o caminho de precisão simples.

Execute o primeiro comando no Windows e o segundo no Linux com as respectivas
bibliotecas compiladas. Compartilhe o primeiro JSON com a segunda instalação.

```text
python tools/ds_route_audit.py runs/windows.json
python tools/ds_route_audit.py runs/linux.json --library target/release/libmario_rl.so --compare runs/windows.json
```

O teste deduplica os pares de arquivo e semente e compara o passo terminal e
o hash de posição e velocidade normalizadas após cada controle. Foram 112
rotas aleatórias e 24 de relógio fixo em Windows GNU e Ubuntu 24.04 via WSL.
Esses resultados não estabelecem paridade para MSVC, outras fases ou GPU.
Veja o [relatório](../benchmarks/worlds_and_clock_20261212.json).

## Atualização de 13 de dezembro de 2026: IA de inimigos cross-game e visuais de treino na GPU

- **42 comportamentos de inimigos (`src/sim/actor_ai.rs` + `src/sim/galaxy_enemies.rs`):** integrados em CPU e CUDA GPU (`tools/enemy_ai_catalog.py`), cobrindo patrulha/perseguição com detecção de borda e parede, `koopa` (fuga, casco e deslize), `thwomp`/`crusher`, `whomp`/chefes, `bobomb`, `piranha`/`mole`/`chomp`, `ghost` (congela sob olhar), `eyeball` (rotação `2π`), stun por água FLUDD (`enemy_wet`) e os 4 atores dedicados (`telesa`, `kameck`, `homing_killer`, `magnum_killer`), mantendo intactos os integradores específicos de fonte (`ds_amp`, `ds_throw`, `ds_flame`, `sm64_bully`, `sms_hamukuri`, etc.). Validado com **7/7 testes unitários** em `actor_ai` e **55/55** em `cargo test --lib`.
- **23 mundos jogáveis regenerados com IA ativa:** `tools/build_playable_worlds.py` agora anexa `actor_ai` a todos os inimigos sem integrador dedicado (**143/143 inimigos ativos** nos 23 mundos: `124` via `actor_ai` — `98` goomba, `18` bobomb, `6` pokey, `2` fish — e `19` integradores dedicados — `11` ds_flame, `5` ds_amp, `3` ds_throw). `cargo test --test playable_worlds -- --ignored` passou (`1/1`, `10,9 s`). `tools/import_sm64_courses.py` e `tools/import_galaxy.py` também expõem `--active-enemies`.
- **Paridade bit-a-bit CPU vs GPU com `game_visuals` ligado:** após recompilar o PTX e a DLL CUDA (`.\tools\build.ps1 -Gpu`), a comparação em `levels/avatar_galaxy_lab.json` (`8` envs × `120` passos, `game_visuals.enable(..., textures=True)`) confirmou:
  - Invariância física exata (`game_visuals` ligado vs desligado): `max_obs_diff = 0`, `max_rew_diff = 0`.
  - Efeito visual ativo (`off` vs `on`): `mean_abs_rgb_diff = 5,66 / 255`.
  - Paridade CPU vs GPU com `game_visuals` ligado: **`mean_abs_rgb_diff = 0,000000 / 255`, `max_abs_rgb_diff = 0,0 / 255`**, e **`16/16` testes** em `tests/test_gpu_batch.py` aprovados.
- **Expansão de rotas full-start sem mortes (5 → 8 mundos jogáveis):** usando `mario-rl explore` (zero rota humana, `256` envs em paralelo, semente `0`) com verificação independente de replay em `BatchEnv`, foram verificadas **3 novas rotas completas desde a entrada** sem mortes e com continuidade física (`max_step_dp <= 0,91 m`), além das 5 anteriores:

| Arquivo em `levels/playable` | Variante | Passos | Vida final | `max_step_dp` | Tempo de busca |
|---|---|---:|---:|---:|---:|
| `sm64ds_desert_land_play.json` | `star_2` | 595 | 8/8 | 0,7502 m | 1,9 s |
| `sm64ds_snow_mt_play.json` | `star_6` | 825 | 8/8 | 0,9054 m | 3,4 s |
| `sm64ds_water_city_play.json` | `star_4` | 594 | 8/8 | 0,8067 m | 0,9 s |

  Todas as tentativas (incluindo as que não concluíram no orçamento de 5M–20M transições, como `sm64ds_battan_king_map_play.json` `star_3` a `2,38 m`, `sm64ds_cave_play.json` `star_3` a `3,77 m` e `sunshine_mamma0_main_play.json` `main` a `1,73 m`, bem como a verificação de que `sm64ds_high_mt_play.json` `star_3` e `sm64ds_snow_mt_play.json` `star_4` exigem moedas vermelhas antes do spawn da estrela) estão registradas em [playable_worlds_explore_20261213.json](../benchmarks/playable_worlds_explore_20261213.json). As rotas verificadas ficam localmente em `runs/playable_routes/*_explore.json`; isso representa busca determinística sem rota humana, não políticas de RL aprendidas.
- **HP autêntico de Super Mario Galaxy (`3/6` HP opt-in) e validação de schema de `actor_ai`:** `PlayerPhysics.max_health: Option<u32>` (opt-in via `tools/import_galaxy.py --galaxy-health`, mantendo o padrão `8` HP / `-2` dano para SM64/DS/Sunshine e gravações legadas) implementa `3` HP iniciais, `-1` de dano por golpe, aumento temporário para `6/6` HP ao coletar `life_up` (Life Mushroom — corrigindo o fallback anterior que o contava como estrela) e retorno automático do teto para `3` HP ao perder os 3 segmentos extras. `Level::validate()` agora também valida `enemy.galaxy_ai.behavior` contra `sim::actor_ai::known`, eliminando todos os warnings de compilação Rust (`0` warnings em `cargo test`, `cargo build --release` e `.\tools\build.ps1 -Gpu`).
- **Limites honestos de calibração visual (`src/sim/pose.rs`):** a amostragem de pose de salto/queda continua usando uma interpolação linear simples baseada em velocidade vertical (`(0.5 - vertical / 28.0).clamp(0.0, 1.0)`), sem captura quadro-a-quadro de animações/rigging dos jogos originais; o rastreamento de poses reais permanece item de pesquisa aberto.
