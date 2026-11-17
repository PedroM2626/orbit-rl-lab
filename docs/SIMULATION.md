# Contrato da simulação

Unidades: metros e segundos; Y para cima no espaço global. O personagem usa uma esfera de raio 0.45 m, não o conjunto exato de hitboxes dos jogos. Cada ação dura 1/30 s, com quatro subpassos de 1/120 s. Colisões usam resolução discreta de penetração, duas iterações por subpasso, e limite de velocidade de 65 m/s. Não há detecção contínua: objetos muito finos ou mecanismos excessivamente rápidos podem causar tunneling.

## Física e objetivos

Caixas têm rotação Euler XYZ; esferas e malhas triangulares estáticas ou móveis são suportadas. A BVH é construída uma vez por fase/variante; cada malha móvel conserva sua BVH local. Plataformas móveis são filtradas por limites conservadores e carregam o personagem por transformação do ponto de contato aproximado. `Mesh.surface_velocity` acrescenta transporte da superfície em m/s globais, como uma esteira. Sem fricção por material, dinâmica de corpos rígidos, água, rampas escorregadias específicas, agarrar bordas, nadar, escalar postes, câmera do jogo ou scripts originais neste backend Rust.

`time_scale` da missão altera mecanismos e patrulhas; o passo da física permanece fixo. `rotate` usa rad/s em torno de eixo global normalizado; `ping_pong` usa seno, amplitude em metros e frequência angular em rad/s. `swing` usa ângulo `amplitude*sin(speed*t+phase)`, com amplitude em radianos. `Motion.path` contém centros globais em metros, com `path_speed`, `path_phase` em metros, `path_offset` e `path_loop`. O comprimento acumulado é preparado uma vez; a amostragem usa busca binária. Trilhos podem coexistir com rotação/oscilação. Loops percorrem os segmentos fornecidos e reiniciam no começo; trajetórias fechadas devem repetir o primeiro ponto ao final. Sem loop, a distância se reflete nas extremidades. O relógio aleatório e todas as pausas/acelerações dos jogos não foram reproduzidos.

A gravidade uniforme de fundo pode ser substituída por regiões `sphere`, `box`, `cylinder` ou `unlimited`. Caixa/cilindro usam `region_center`, `rotation` e `half_extents`; o cilindro usa `radius` e altura `2*half_extents.y`. Vence o maior `priority` que contém o personagem; campos empatados somam seus vetores e o resultado é normalizado para a maior aceleração base do grupo. `point` atrai ao centro, `segment` ao ponto mais próximo entre `center` e `end`, `wire` ao ponto mais próximo da polilinha e `uniform` usa `vector`. `inverse` inverte o vetor. Campos também podem ser limitados por `variants`.

`falloff: inverse_square` pondera a mistura por `1/max(distância-distance_offset,0.01)^2`. Para campos uniformes, `reference_distance` é a distância base; `distance_mode` pode acrescentar a distância radial ou uma coordenada local absoluta. Isso segue a estrutura de prioridade/mistura de Galaxy; não porta todos os tipos de campo nem poderes. Campos podem ser ligados/desligados por sinais de fase e acompanhar um portador em trilho (`require_signal`, `block_signal`, `sleep_signal`, `follow`; veja [LEVELS](LEVELS.md#sinais-de-fase-e-firebars)). A orientação vertical acompanha a gravidade. O eixo horizontal da ação é +X projetado no plano tangente; perto da singularidade usa +Z como referência. Isso pode mudar o referencial do controle durante uma volta ao planeta.

Moedas amarelas e vermelhas recuperam um ponto de vida, até oito (moedas roxas e azuis não curam); contato com inimigo retira dois pontos e ativa invulnerabilidade de um segundo. Pisões e giro podem derrotar Goomba/Bob-omb/chefe; Thwomp não pode ser derrotado. Chefe é um inimigo com múltiplos pontos de vida. Não há explosão de Bob-omb, IA ou ciclo real do chefe. Os volumes `lava`, `kill` e `spike` encerram o episódio ao contato. Hazards `fire_bar` são exceção: giram em torno de um eixo, causam o dano genérico acima (não a morte) e podem depender de sinais de fase escritos por `switch_areas`; o cálculo roda a cada subpasso, sem alocação, e as regras estão em [LEVELS](LEVELS.md#sinais-de-fase-e-firebars). No Center of the Universe isso custou cerca de 6–7% por subpasso em um benchmark de ações aleatórias em release (35 áreas, 42 barras, 10 seguidores). Triângulos com superfície contendo `DEATH` são letais; `BURNING`, `DAMAGE` e `NEEDLE` provocam dano e impulso com invulnerabilidade. Isso não reproduz os efeitos visuais ou animações originais. Outros atributos de superfície importada são metadados.

Requisitos de estrela suportam moedas, moedas vermelhas, roxas, azuis, estrelas, inimigos derrotados e waypoints visitados. Moedas roxas e azuis têm contadores próprios e não somam às moedas. A estrela designada por `goal_star` encerra com sucesso. Outras estrelas contam para objetivos em etapas. Falta de vida, limites da fase ou perigo encerram com `terminated`, a menos que um waypoint de respawn já tenha sido alcançado. Nesse caso, posição e vida são restauradas, o progresso e o tempo são preservados e `deaths` aumenta. Limite de passos (`max_steps` da fase ou, se houver, da variação) usa `truncated`. Ambientes concluídos não avançam até o reset.

Waypoints independentes ou ordenados concedem seu campo `reward` uma única vez por episódio. Ordenados só ativam na sequência do array; `spawn_waypoint` permite começar depois de parte da rota sem receber recompensas anteriores. Um waypoint `respawn` atualiza o checkpoint ao ser visitado. O formato e todas as regras estão em [LEVELS](LEVELS.md).

Colecionáveis podem ficar dormentes até um evento: switch de ground pound, caixa quebrada ou requisitos atingidos (`spawn`), com tempo de vida opcional. Switches só ativam ao *aterrissar* do ground pound. As regras e o formato estão em [LEVELS](LEVELS.md#eventos-dinâmicos).

Recompensa por ação: custo -0.002; progresso até objetivo 0.02 × variação da distância (limitada a ±2 m por ação); moeda +0.1 (também roxa e azul, por coleta); moeda vermelha +0.2; inimigo derrotado +0.5; recompensa configurada por waypoint; estrela +10; sucesso +25 adicionais; morte ou respawn -5. A recompensa é uma linha de base, não uma definição ideal para cada missão. O objetivo de moedas pode exigir outro currículo ou recompensa para evitar que a política persiga cedo uma estrela bloqueada.

## Observação (64 float32)

| Índices (base 0) | Conteúdo |
| --- | --- |
| 0–2 | Posição global / 50 |
| 3–5 | Velocidade global / 20 |
| 6–8 | Vetor vertical local |
| 9–11 | Direção do personagem |
| 12 | No chão (0/1) |
| 13 | Vida / 8 |
| 14 | Moedas / 100 |
| 15 | Moedas vermelhas / 8 |
| 16 | Estrelas / 8 |
| 17 | Fração restante de passos |
| 18–20 | Deslocamento ao próximo waypoint ordenado ou, após a rota, ao objetivo no referencial tangente / 50 |
| 21 | Distância ao mesmo alvo / 100 |
| 22–23 | Seno/cosseno do tempo × time_scale |
| 24–43 | Quatro colecionáveis mais próximos: XYZ local / 50, tipo, desbloqueado |
| 44–53 | Dois inimigos mais próximos: XYZ local / 50, tipo, fração de vida |
| 54–61 | Dois mecanismos mais próximos: XYZ local / 50, speed × time_scale / 10 |
| 62 | Cooldown do giro / 0.6 |
| 63 | Tempo restante de invulnerabilidade |

Slots ausentes ficam zerados. Tipos de colecionável: moeda=0.25, roxa=0.35, azul=0.4, vermelha=0.5, estrela=1. Os contadores de moedas roxas e azuis não têm índice próprio: o agente só as vê na lista de colecionáveis próximos. Tipos de inimigo: Goomba=0.25, Bob-omb=0.5, Thwomp=0.75, chefe=1. Deslocamentos locais seguem `[direita, cima, frente]`. Não há pixels nem mapa de obstáculos completo nessa observação; para percursos difíceis, acrescente sensores/rays ou política recorrente. Portanto a observação padrão não pretende ser um estado de Markov completo.

## C ABI

Biblioteca `mario_rl.dll`, `libmario_rl.so` ou `libmario_rl.dylib` em `target/release`. `mrl_create(path,variant,count,seed)` cria um handle exclusivo. `mrl_reset` e `mrl_reset_done` preenchem observações. `mrl_step` recebe ações `[N,5]` e preenche observações `[N,64]`, recompensas `[N]`, `terminated[N]` e `truncated[N]`. Buffers devem ser contíguos e não podem se sobrepor. Flags são uint8, demais arrays float32. Retorno 0 significa sucesso, -1 significa erro; `mrl_last_error` usa armazenamento local da thread. `mrl_state_json` é para inspeção, fora do caminho rápido. Destrua cada handle exatamente uma vez. Não acesse um mesmo handle simultaneamente de várias threads.

Seeds não alteram a física determinística atual. Não é prometida equivalência bit a bit entre compiladores/arquiteturas diferentes. Não há importação automática de políticas para executar no jogo original.
