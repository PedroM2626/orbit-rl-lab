# Fases secretas de Super Mario Sunshine

O importador lê a **sua** imagem do jogo (ISO/GCM ou RVZ do Dolphin; testado com a
edição europeia em RVZ), sem modificá-la, e gera uma fase por cena secreta. Não há
DolphinTool: `tools/gc_image.py` lê RVZ (zstd) e o sistema de arquivos GCM
diretamente; regiões de "junk" que o Dolphin regenera por PRNG voltam como zeros,
pois só ocorrem fora dos dados de arquivo. Requer `pip install zstandard` para RVZ.

```powershell
python tools/gc_image.py "roms/Super Mario Sunshine (...).rvz" --list scene
python tools/import_sunshine.py --image "roms/Super Mario Sunshine (...).rvz" --all-secret --output-dir levels --force
python tools/import_sunshine.py --image IMAGE --scene dolpic_ex0 --output levels/sms_dolpic_ex0_original.json
```

`tools/import_roms.py` também detecta a imagem e gera as 20 fases.

## Cenas

As fases secretas são as 20 cenas `*_ex*.szs` (Yaz0 + RARC): `bia_ex1`,
`coro_ex0/1/2/4/5/6`, `dolpic_ex0…4`, `mam_ex0/1`, `mare_ex0`, `monte_ex0`,
`rico_ex0/1`, `sirena_ex0/1`. Cada uma gera `levels/sms_<cena>_original.json`.
O prefixo sugere o mundo de origem (`bia`, `coro`, `dolpic`, `mam`, `mare`, `monte`,
`rico`, `sirena`); essa associação vem só do nome da cena e não foi verificada, e os
nomes em inglês das missões não são atribuídos, pois o disco só guarda os códigos.

## Formatos lidos

- **`map/map.col`**: cabeçalho `vértices, offset, grupos, offset`; cada grupo
  (24 bytes) tem tipo `u16`, contagem `u16`, e offsets dos índices (3 × `u16` por
  triângulo). Os tipos seguem `BGTypeBits` do [decomp do Sunshine](https://github.com/doldecomp/sms/blob/main/include/Map/MapData.hpp): água (0x100–0x103) e os tipos que só Mario atravessa (0x400, 0x201, 0x203) **não** viram colisão; 0x800/0x801 viram `SURFACE_DEATH_PLANE`; os demais viram `SMS_BG_0xNNNN`, sem efeito.
- **`map/scene.bin`** (JDrama): os nós são localizados pelo cabeçalho (tamanho, hash, nome da classe, hash, nome). Objetos têm posição, rotação (graus), escala, rótulo e chave de modelo.
- **`mapobj/*.col`**: objetos com colisão própria (blocos, plataformas) são instanciados na pose de colocação com a escala aplicada. Escala de 0,01 m por unidade.

## Regras portadas

| Origem | Representação |
| --- | --- |
| `Mario` | `spawn` (posição + 0,55 m, yaw = rotação Y) |
| `Coin` / `CoinRed` (valor 2) | `coin` / `red_coin` |
| `CoinBlue` | `blue_coin` com contador próprio; **não** conta para o Shine de 100 moedas ([wiki](https://www.mariowiki.com/Blue_Coin)) |
| `RedCoinSwitch` | `switches` (ground pound): as moedas vermelhas ficam dormentes e surgem ao acionar, com tempo de vida igual ao primeiro `u32` após a chave do modelo, lido como quadros a 30 FPS (**não verificado**). A [wiki](https://www.mariowiki.com/Red_Coin) confirma o switch, o timer e as 8 moedas |
| `Shine` | uma variação por nome do objeto: `main` (Shine comum/evento), `red_coins` (`赤コイン用`, exige todas as moedas vermelhas) e `hundred_coins` (`１００枚コイン用`, exige 100 moedas). O Shine de 100 moedas é omitido quando a cena oferece menos de 100 moedas |

Variações geradas na imagem europeia testada (um Shine do mesmo tipo repetido na cena recebe o sufixo `_2`):

| Cena | Variações |
| --- | --- |
| `bia_ex1`, `dolpic_ex1` | `main` |
| `coro_ex0/1/2/4/5`, `mam_ex0`, `monte_ex0`, `rico_ex1`, `sirena_ex0/1` | `main`, `red_coins` |
| `dolpic_ex0` | `red_coins`, `hundred_coins` |
| `dolpic_ex2/3/4`, `mam_ex1`, `mare_ex0` | `red_coins` |
| `rico_ex0` | `main`, `main_2` |
| `coro_ex6` | `collect` (sem Shine) |

Cenas sem nenhum `Shine` (por exemplo `coro_ex6`, de moedas azuis) ficam com a
variação `collect`, sem meta: o Shine desse tipo aparece por código do jogo que
não é importado.

## Limites

FLUDD, natação, inimigos, blocos móveis (elevadores, trilhos, rotação), vento,
câmera e a física de Mario do Sunshine **não** são simulados; objetos móveis
ficam na pose inicial (`movement_not_ported` no relatório). Classes sem colisão
própria são listadas em `import_report.unmapped_actor_counts`. O perfil de física é
o do framework (`mario64`). Os testes confirmam que o início de todas as variações
das 20 cenas pousa sobre a colisão original; isso não prova que o Shine é
alcançável com a física aproximada.
