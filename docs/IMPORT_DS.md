# Tick Tock Clock original de Super Mario 64 DS

O projeto lê dados **genuínos** de Tick Tock Clock (TTC) diretamente da ROM
Nintendo DS fornecida localmente, em dois níveis de profundidade:

| Saída | Conteúdo | Comando |
| --- | --- | --- |
| `levels/ttc_ds_static.json` | só a colisão estática KCL (1.102 triângulos) | `--mode static` (padrão) |
| `levels/ttc_ds_original.json` | a mesma colisão **mais** entradas, objetos, CLPS e mecanismos do relógio (colisão própria e movimento), com variantes de estrela e de relógio | `--mode original` |

Ambos ficam separados de `levels/tick_tock_clock_ds.json`, o percurso autoral
aproximado com missões. O importador não executa código do jogo, não emula o DS,
não aplica patches e nunca modifica a ROM. Arquivos JSON existentes só são
substituídos com `--force`; a ROM nunca é aceita como saída.

```powershell
# colisão estática (como antes)
python tools/import_sm64ds.py --rom "roms/Super Mario 64 DS (USA) (Rev 1).nds" --output levels/ttc_ds_static.json --extract-dir local_assets/sm64ds --extract-all
# colisão + dados originais do overlay (nova saída)
python tools/import_sm64ds.py --rom "roms/Super Mario 64 DS (USA) (Rev 1).nds" --output levels/ttc_ds_original.json --mode original
```

`--extract-dir` é opcional. Com `--extract-all`, extrai os 1.833 arquivos nomeados
do NitroFS; sem a opção, só a pasta de TTC. Os bytes extraídos permanecem como na
ROM (inclusive a compressão) e `nitrofs_manifest.json` guarda IDs, tamanhos e
SHA-256. `local_assets/` e `roms/` ficam fora do versionamento. `--spawn` só vale
no modo estático; no modo `original` o ponto inicial é a entrada original.

O código novo está em `tools/sm64ds_level_data.py` (leitores de overlay),
`tools/sm64ds_mechanisms.py` (tabelas e máquinas de estado dos mecanismos) e em
`tools/import_sm64ds.py` (`import_original_rom`). As estruturas seguem as
referências públicas
[`LVL_Overlay.h`](https://github.com/tangosdev/sm64ds-decomp/blob/main/include/LVL_Overlay.h),
[`CLPS.h`](https://github.com/tangosdev/sm64ds-decomp/blob/main/include/CLPS.h) e
[`LevelObjects.cpp`](https://github.com/tangosdev/sm64ds-decomp/blob/main/src/game/stages/LevelObjects.cpp)
do projeto sm64ds-decomp, e os nomes de objetos vêm do
[`objectdb.xml`](https://github.com/Gota7/SM64DSe-Ultimate/blob/master/assets/objectdb.xml)
do SM64DSe-Ultimate. O código foi escrito a partir dos formatos; nada de terceiros
foi incorporado.

## O que é genuíno (lido da ROM USA Rev 1)

Os endereços do decompilado **não valem** nesta revisão (por exemplo, a tabela
`sObjToActorIdTable` fica em 0x0210CBF4 no decomp e em 0x021043E8 nesta ROM), e o
offset fixo do descritor usado por editores antigos também não. Por isso o
importador **localiza** cada estrutura por conteúdo e valida todos os ponteiros:

1. **Tabela de overlays ARM9** (cabeçalho 0x50, 103 entradas de 32 bytes) e FAT
   dão os arquivos de overlay. Os comprimidos usam LZ retroativo ("BLZ"); o
   decodificador valida rodapé, janela e limites.
2. **Overlay 0** contém a tabela interna "ID de arquivo → caminho" (1.824
   entradas, em 0x11244 desta ROM, achada como uma corrida de ponteiros para
   caminhos ASCII). Ela atribui a TTC os IDs internos **1574** (`clock_tower_all.bmd`),
   **1572** (`clock_tower.kcl`), **1575** e **1576** (minimapa).
3. O descritor `LVL_Overlay` é qualquer registro cujos quatro `u16` seguidos sejam
   esses IDs, com ponteiros válidos e um bloco `CLPS` de verdade. Exige-se
   **exatamente uma** ocorrência em todos os overlays: ela está no **overlay 35**
   (RAM 0x021082C0, 6.848 bytes descomprimidos), offset **0xF1C**. O bloco `CLPS`
   solto que aparece nesse overlay não é usado como prova.
4. O descritor aponta para CLPS, para a tabela de objetos geral (área −1) e para o
   vetor de áreas (1 área). Cada tabela tem sub-tabelas por categoria, e o byte 0
   de cada sub-tabela guarda a categoria (5 bits baixos) e o **filtro de estrela**
   (3 bits altos). Como em `LoadObjects`, a sub-tabela só carrega quando o filtro é
   0 ou igual ao `gCurrentStarId`.
5. `sObjToActorIdTable` (id de objeto → id de ator) é achada por uma corrida única
   de âncoras documentadas e só é aceita se **todas** as 37 âncoras conferem;
   assim, os ids de ator lidos da ROM batem com a referência para os 37 tipos de
   objeto de TTC.

### Conteúdo decodificado

- **4 entradas** (tabela geral): jogador nas posições (1470, −3010, 128),
  (1770, −3010, 128), (1470, −3010, 428), (1770, −3010, 428), rotação Y −25486
  (−140°), parâmetro 0x528. O carregador usa uma entrada por jogador a partir do
  índice de entrada escolhido; o índice 0 é assumido para o spawn.
- **Área 0:** 90 objetos padrão e 31 "simples" comuns a todas as missões; 1 objeto
  padrão com filtro 6 (Bob-omb Buddy) e 6 simples com filtro 7 (5 Silver Stars e
  1 estrela).
- **Outras tabelas gerais:** 6 registros de visão, 1 de tile de minimapa, 1 de
  névoa, 1 de escala de minimapa e 1 de câmera de estrela. Total: **142 registros**.
- **12 entradas CLPS** (8 bytes, 'CLPS', passo 8), com os campos das máscaras de
  `CLPS.h` (som, água, visão, classe de piso, comportamento de câmera, tipo de
  superfície, atravessa-câmera, tóxico, só-câmera, caminho). O maior índice usado
  pelo KCL é 11, coerente com as 12 entradas.
- **Objetos relevantes:** 7 moedas amarelas, 8 moedas vermelhas (parâmetro 0x61:
  tipo 1, filtro de estrela 6), 9 moedas azuis e 1 interruptor azul, 5 Silver
  Stars, 4 estrelas diretas (IDs 1, 3, 4 e 5) e 1 de filtro 7, 2 marcadores de
  estrela, 1 interruptor de estrela, 1 câmera de estrela, 54 instâncias de
  mecanismos `CT_MECHA*` (50 com colisão e 4 engrenagens só decorativas), 13 blocos, 5 Goombas, 1 Bob-omb, 1 Thwomp, 1 Flame Chomp,
  2 Amps, 1 Heave-Ho, 2 postes invisíveis, 4 bonés, 1 coração e 1 placa.

Cada registro bruto é preservado em
`metadata.original_level_data.object_tables[*].sub_tables[*].records[*]` com
`overlay_offset`, `ram_address`, `raw_hex` e `sha256`; o descritor, o CLPS e as
sub-tabelas também guardam bytes brutos e offsets. `provenance.source_overlays`
guarda os hashes SHA-256 do overlay 35 (armazenado e descomprimido), do overlay 0 e
do overlay 2, e `provenance.source_rom` o hash da ROM.

### Escala e eixos

As posições dos objetos são `s16` em milésimos da unidade de editor do KCL
(pontos / 64.000). O importador usa `s16 / 1000 × escala` (escala padrão 10), a
mesma conversão da malha. A verificação foi feita contra a própria ROM: objetos
no chão como o Bob-omb Buddy e a placa, em y = −4710, ficam exatamente sobre os
triângulos horizontais da malha em y = −47,1. Não há troca de eixos. As KCL dos
mecanismos usam a mesma conversão, multiplicada pela escala de carga que cada
ator informa em `InitResources` (0x1000 = 1,0 ou 0x199 = 0,1). Os ângulos de 16
bits viram radianos (65536 = 1 volta) com a mesma convenção destro dos outros
importadores; essa equivalência de sinal de yaw não foi comprovada na ROM.

### Taxa de quadros

A lógica do jogo roda a **30 quadros por segundo**, a mesma duração do passo do
framework. Evidências: o `objectdb.xml` descreve o tempo do interruptor azul em
terços de segundo a 30 FPS, e o decompilado multiplica o parâmetro por 10 quadros;
a mão de segundos do relógio avança 6° (passo −1092) por tique. Velocidades por
quadro viram metros por segundo multiplicando por 30.

## Mecanismos do relógio (decodificados dos overlays)

Os ajustes do relógio são `lento` (0), `rápido` (1), `aleatório` (2) e `parado`
(3). As tabelas de velocidade e tempo de cada mecanismo ficam nos overlays 35 e
65. O decompilado nomeia essas tabelas por endereço; o **layout** dos overlays
coincide com esta ROM, mas o endereço de carga não. Cada overlay é localizado por
duas strings RTTI (`16daObjCtMecha10_c`/`…11_c` no 35, `…Mecha03_c`/`…Kaitendai_c`
no 65) que devem dar a mesma base, e cada tabela passa por uma checagem (a entrada
"parado" é zero; a tabela das engrenagens é 200/400). As associações entre objeto
e arquivo vêm da tabela interna de arquivos, e para `CT_MECHA10/11` os ids de
modelo/colisão são conferidos no pool de constantes do overlay 35.

| Objeto | Colisão (NitroFS) | Valores da ROM | Fidelidade |
| --- | --- | --- | --- |
| `CT_MECHA06` (5 engrenagens) | `ct_mecha_obj06` | guinada 200 (lento) / 400 (rápido) unidades por quadro | exata |
| `CT_MECHA11` (13 plataformas) | `ct_mecha_obj11` | giro em X 200 / 600 por quadro, eixo local X | exata |
| `CT_MECHA04L/S` (esteiras) | `ct_mecha_obj04l/s` | velocidade 4096 / 8192; avanço de 4·v por quadro ao longo do yaw | exata (`surface_velocity`) |
| `CT_MECHA09` (elevadores) | `ct_mecha_obj09` | 24576 / 40960 por quadro; curso 0xA000 × byte baixo do parâmetro | exata (trajeto vai-e-volta, velocidade constante) |
| `CT_MECHA10` (ponteiro) | `ct_mecha_obj10` | passo −1092, pausa 20 / 5 quadros | aproximada: passo a passo → taxa média (erro ≤ 6°) |
| `CT_MECHA01` (cubos) | `ct_mecha_obj01` | passo 16384, espera 120 / 40, pulo | aproximada: ciclo de 158 / 78 quadros → taxa média; o pulo não é modelado |
| `CT_MECHA03` (pêndulos) | `ct_mecha_obj03` | aceleração 13 / 22, ângulo inicial 0x1964 | aproximada: oscilador de aceleração constante → senoide de mesma amplitude e período (128 / 96 quadros) |
| `CT_MECHA05` (êmbolos) | `ct_mecha_obj05` | espera 55 / 30, curso 0xFA000 | aproximada: ciclo simulado quadro a quadro (184 / 159) → senoide ajustada; parado = estendido |
| `CT_MECHA12L/S` | só modelo | — | sem colisão na ROM |

Cada mecanismo gera uma malha por ajuste de relógio (`…_slow`, `…_fast`,
`…_stopped`), na posição e no yaw originais, restrita às variantes desse relógio. A
malha guarda `motion_reference` com os valores exatos da ROM, o quadro-a-quadro
simulado e a fidelidade (`exact` ou `reference_approximation`, com a descrição do
adaptador). As tabelas, os offsets e os valores lidos ficam em
`metadata.original_level_data.mechanism_tables`; todos os 13 blocos CLPS do overlay
35 (o da fase e os dos mecanismos) ficam em `clps_blocks_in_overlay`.

O ajuste **aleatório** usa o gerador do jogo e não é reproduzível, por isso não
há variantes para ele.

## Fase jogável gerada (`levels/ttc_ds_original.json`)

Variantes: `star_N_<relógio>` com N de 1 a 7 (`gCurrentStarId == N`) e relógio
`slow`, `fast` ou `stopped`, num total de 21. O padrão é `star_1_slow`. Cada
variante tem como `goal_star` a estrela do seu ID.

| Entidade | Origem | Observação |
| --- | --- | --- |
| Spawn | entrada 0, jogador 0; yaw original; +0,55 de centro | fica no ar (17 unidades acima do piso estático; sem ações o agente pousa em y = −46,65 com saúde 8) |
| 7 moedas amarelas | tipo 1 | posição exata |
| 8 moedas vermelhas (valor 2) | tipo 1, filtro 6 | só nas variantes `star_6_*` |
| 9 moedas azuis (valor 5) | tipo 1, evento 1 | aparecem pelo interruptor azul por 250 quadros (parâmetro 0xFF) |
| Interruptor azul / de estrela | `BC_SWITCH`, `STAR_SWITCH` | raio 1,52 (distância de contato do ROM); o framework aciona por ground pound, a ROM também aceita pisar |
| Estrelas 1, 3, 4, 5 | estrelas diretas (tipo 0) | meta das variantes correspondentes |
| Estrela 2 | marcador tipo 6 | aparece pelo interruptor de estrela |
| Estrela 6 | marcador tipo 0 | exige as 8 moedas vermelhas |
| Estrela 7 | esfera de estrela (tipo 6) | exige 5 Silver Stars |
| 5 Silver Stars | estrelas do framework, **não meta** | adaptador para a esfera; o quique (tipo 1) não é modelado |
| 9 blocos de moedas | `! Block` com conteúdo 0 | caixa 1,5 m quebrada por ground pound + moedas do bloco |
| 5 Goombas, 1 Bob-omb, 1 Thwomp | posição e tipo | parados; a IA original não é reproduzida |
| 150 malhas de mecanismos | ver acima | |

`provenance.exact_original_runtime=false`, `original_movement_physics=false` e
`original_dynamic_geometry=true`. `metadata.import_report` lista os 105 registros
mapeados, cada um com a fidelidade (`exact_position`, `reference_approximation` ou a
indicação de `motion_reference` dos mecanismos), e os **37 registros sem
equivalente**, com motivo, área, categoria, filtro, offset e hash.

## O que não tem equivalente no framework (permanece só nos registros originais)

| Registros | Motivo |
| --- | --- |
| Amps (2), Flame Chomp, Heave-Ho, Enemy Switch/Spawner | o framework só tem Goomba, Bob-omb, Thwomp e chefe, todos sem a IA original |
| `? Block` (2), `! Block` de 1-up, bloco preto (Wario) | conteúdo de power-up/1-up ou lógica específica de personagem |
| Bob-omb Buddy, placa, bonés (4), coração, postes invisíveis (2) | sem entidade equivalente |
| Entradas 1–3, registros de visão, névoa, minimapa, câmera de estrela | metadados de câmera/minimapa e posições dos outros jogadores |
| Efeitos dos CLPS (atrito, som, água, câmera, `surface_type`) | os campos estão decodificados e preservados, mas o simulador só interpreta rótulos de morte/dano; `clps_semantics_resolved=false` e nenhuma morte, atrito ou dano é inferido |
| Tabelas de caminhos/nós, portas, saídas, teleportes | TTC não usa essas categorias; os leitores de portas, saídas e teleportes têm testes sintéticos, mas o layout de caminhos/destinos de teleporte não foi validado |
| Máquina de movimento de DS e habilidades dos personagens | o perfil `mario64_ds` do framework é simplificado |

Limites que continuam valendo para o que foi importado: os adaptadores de
mecanismo marcados como aproximados; o ajuste aleatório; moedas com a coleta
simplificada do framework (cura e recompensa, não o ator de DS); e um spawn cuja
sustentação original, se existir, não foi identificada.

## Formato da colisão e escala

SM64DS usa um KCL diferente do KCL de Galaxy: little-endian, pontos e
comprimentos inteiros e normais de 16 bits. A implementação segue o leitor do
[SM64DSe-Ultimate](https://github.com/Gota7/SM64DSe-Ultimate/blob/master/src/core/formats/KCL.cs):
pontos / 64.000, normais / 1.024 e comprimentos / 65.536.000. A
[documentação histórica](https://github.com/Gota7/SM64DSe-Ultimate/blob/master/Documentation/kcl_format.txt)
informa uma escala de normais diferente do leitor; os vetores da ROM têm magnitude
próxima de 1.024, confirmando o leitor. `--scale` (padrão 10) converte unidades de
editor em metros aproximados e não é uma calibração validada da física de DS.

Dados da ROM local: código `ASME`, revisão 1, 16.777.216 bytes; KCL de TTC com ID
NitroFS 1330 (32.132 bytes comprimidos, 47.772 descomprimidos, 323 pontos, 1.418
vetores e **1.102 triângulos**). Os dados derivados do jogo conservam os direitos de
seus titulares e **não recebem a licença MIT do framework**.

## Verificar

```powershell
python -m unittest discover -s tests -p test_sm64ds.py -v
python -m unittest discover -s tests -p "test_*.py"
.\target\debug\mario-rl.exe validate levels/ttc_ds_original.json levels/ttc_ds_static.json
```

Os testes obrigatórios usam arquivos binários sintéticos autorais: NitroFS, LZ10,
KCL, tabela de overlays, codificador BLZ de teste, tabela interna de arquivos,
descritor, tabelas de objetos com filtros, CLPS, tabela de atores, overlays
"parecidos" com o 35 e o 65 (âncoras RTTI e tabelas nos offsets do decompilado) e
erros (ponteiros fora do overlay, descritor ausente/duplicado, magia CLPS
incorreta, índice KCL além do CLPS, âncora ausente ou duplicada, entrada "parado"
não nula). Eles cobrem as simulações quadro a quadro dos mecanismos, os valores
exatos e os adaptadores declarados, estrelas, interruptores, moedas azuis, blocos e
inimigos. Os testes opcionais da ROM local confirmam overlay 35, offset 0xF1C, IDs
1574/1572/1575/1576, as contagens acima, os ids de ator contra a referência, as
tabelas dos mecanismos, as 150 malhas, as 21 variantes e seus objetivos, que o
arquivo gravado coincide com uma nova importação e que a ROM conserva o hash.
Nenhum teste exige redistribuir a ROM.
