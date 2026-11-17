# Medições de desempenho

Medição local em 16/11/2026: Windows x86_64, Intel Core i5-12500H (12 núcleos,
16 processadores lógicos), build Rust GNU `--release` com LTO. Cada configuração
executou três processos sequenciais, com 256 ambientes e 1.000 ações por
ambiente. Os valores abaixo são medianas de transições de ambiente por segundo.

| Fase | 1 thread | 4 threads | 8 threads | 16 threads |
| --- | ---: | ---: | ---: | ---: |
| Tick Tock Clock autoral | 119.059 | 242.293 | 263.398 | 272.653 |
| Twisty Trials autoral | 231.205 | 368.499 | 342.253 | 357.793 |
| Center of the Universe autoral | 627.599 | 1.173.043 | 1.063.859 | 734.215 |
| TTC: colisão estática importada | 402.012 | 1.051.383 | 1.050.595 | 744.556 |

Uma transição inclui quatro subpassos físicos, a observação de 64 floats e
os resets necessários. O relógio começa após carregamento, construção da BVH e
aquecimento de 20 passos. O laço do benchmark inclui geração ocasional de ações
aleatórias, somas de recompensas e verificação de fim de episódio. Não inclui
renderização, rede neural, Python, comunicação HTTP ou o custo de carregar arquivos.

Esses números medem o simulador simplificado implementado aqui. Os mapas têm
complexidades diferentes; o arquivo importado contém apenas colisão estática,
sem a dinâmica completa do jogo. Portanto a tabela não compara custos de jogos
originais completos nem demonstra equivalência com um emulador ou backend JAX.
O processo de PPO terá outra taxa, por incluir inferência e otimização da política.

O melhor número de threads variou por fase. Nesta CPU híbrida, 16 threads não
foi a melhor configuração para os mapas mais leves. Ajuste `RAYON_NUM_THREADS`
antes de iniciar Python ou o executável e repita no hardware de treino. CPU,
energia, carga de outros programas e tamanho do lote influenciam os resultados.

```powershell
python tools/benchmark.py --levels levels/tick_tock_clock.json levels/twisty_trials.json levels/center_of_the_universe.json levels/ttc_sm64_static.json --threads 1 4 8 16 --repeats 3 --steps 1000
```

[Resultados brutos](../benchmarks/latest.json) incluem tempo por processo,
contagem de resets, checksum de recompensa e todos os valores individuais.
As contagens de resets e checksums coincidiram entre números de threads para
a mesma fase/semente. Isso verifica a repetição dessas trajetórias neste build,
sem prometer determinismo entre máquinas/compiladores.
