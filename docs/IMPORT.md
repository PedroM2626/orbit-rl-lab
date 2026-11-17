# Importação local de colisões de Super Mario 64

O importador converte **colisão estática** do formato C de `n64decomp/sm64`
para `meshes` do framework. Ele lê arquivos locais e não baixa arquivos,
executa C, extrai ROMs ou obtém texturas e modelos. A importação das posições
de algumas entidades ajuda a preparar uma fase, mas não implementa seus
scripts originais.

Com um checkout já disponível em sua máquina:

```powershell
python tools/import_sm64.py --source E:/sources/sm64 --level ttc --area 1 --scale 0.01 --output levels/ttc_imported.json
```

O comando procura:

```text
<source>/levels/ttc/areas/1/collision.inc.c
<source>/levels/ttc/script.c
<source>/levels/ttc/areas/1/macro.inc.c
```

Somente a colisão é obrigatória. Também é possível apontar diretamente para
um arquivo, inclusive uma fixture autoral:

```powershell
python tools/import_sm64.py --collision E:/maps/collision.inc.c --output levels/my_static_map.json
```

Use `--script` e `--macro` para caminhos alternativos. `--scale` indica metros
por unidade do jogo; o padrão é `0.01`. `--spawn X Y Z` substitui o **centro**
inicial do personagem, em metros. O `MARIO_POS` do jogo indica os pés, por
isso o importador acrescenta 0.55 m ao seu Y; a física deixa esse pequeno
espaço e assenta o centro a um raio de 0.45 m acima do piso. Sem `MARIO_POS`,
o centro da primeira face voltada para cima serve como ponto inicial e é
marcado no relatório para revisão.

O arquivo de saída só é publicado depois da conversão completa. Um arquivo
existente é preservado, salvo se `--force` for fornecido explicitamente.

```powershell
.\target\release\mario-rl.exe validate levels/ttc_imported.json
```

## O que é convertido

- `COL_VERTEX_INIT`, `COL_VERTEX`, `COL_TRI_INIT`, `COL_TRI`, `COL_TRI_SPECIAL`,
  `COL_TRI_STOP` e `COL_END`: vértices escalados, índices e rótulos de superfície
  por triângulo. O quarto argumento de `COL_TRI_SPECIAL` fica no relatório;
  sua força ou efeito especial não é executado.
- Constantes inteiras, inclusive `#define` locais com aritmética básica,
  deslocamentos e operações de bits. Expressões C arbitrárias, includes e
  chamadas não são executados. Colisão com compilação condicional é recusada:
  selecione primeiro uma versão explicitamente com seu pré-processador.
- `MARIO_POS` da área selecionada.
- `OBJECT` e `OBJECT_WITH_ACTS` dentro da área e de scripts locais chamados
  por `JUMP_LINK`: posições de estrelas, estrela das moedas vermelhas, moedas
  simples e alguns inimigos. A estrela das moedas vermelhas requer oito moedas.
- `MACRO_OBJECT` e `MACRO_OBJECT_WITH_BHV_PARAM`: moedas amarelas individuais,
  moedas vermelhas e presets simples de Goomba, Thwomp e Bob-omb.
- Uma variação de inspeção e uma variação por estrela reconhecida. A primeira
  estrela é o objetivo padrão quando houver alguma.

Os inimigos reconhecidos usam o modelo simplificado do framework, sem seus
comportamentos originais. As regras de `OBJECT_WITH_ACTS`, os parâmetros de
comportamento e a ativação condicional não são executados. Assim, uma posição
importada pode corresponder a um objeto que não estaria ativo naquela missão.

Macros não reconhecidas conservam seus argumentos e posições, quando
legíveis, em `metadata.import_report.unsupported_records`. O relatório também
conserva comandos de colisão não suportados, como volumes de água, links para
scripts externos e parâmetros especiais de triângulos. Os objetos mapeados
ficam em `metadata.import_report.mapped_objects`, com sua origem e limitações.

## Exemplo TTC com dados estáticos públicos

`levels/ttc_sm64_static.json` contém a colisão estática de TTC obtida dos três
arquivos C públicos acima, no commit
`9921382a68bb0c865e5e45eb594d9c64db59b1af` de
[n64decomp/sm64](https://github.com/n64decomp/sm64/tree/9921382a68bb0c865e5e45eb594d9c64db59b1af/levels/ttc).
São 730 vértices e 1.150 triângulos, com seis posições de estrelas reconhecidas,
oito moedas vermelhas, duas moedas amarelas e três inimigos simplificados.
Os 102 registros de efeitos ou objetos não implementados continuam no relatório.
Cada arquivo de origem tem seu SHA-256 e URL com commit fixo em `provenance.files`.
Nenhuma ROM, textura ou modelo renderizável foi usado nessa conversão.

Esse arquivo **não é uma fase completa jogável de TTC**. As colisões dos
objetos móveis são arquivos e comportamentos distintos: cubos, ponteiros,
engrenagens, pêndulos, elevadores e barras não foram reconstituídos. Sua falta
interrompe caminhos necessários para as estrelas. O relógio e sua máquina de
estados também não são executados. Rótulos de superfície são preservados,
mas isso não significa suporte a toda a semântica original de cada superfície.

O teste nativo `tests/imported_geometry.rs` verifica algo mais restrito e
concreto: os triângulos importados sustentam o ponto inicial original por
120 passos sem primitivas auxiliares, com o personagem no chão e saúde 8.
Ele assenta em aproximadamente `[14.17, -47.7699, -5.48]`, como esperado para
os pés em Y=-48.22 m e raio de 0.45 m. Esse teste não valida a travessia das
missões nem a equivalência da movimentação com SM64.

Para registrar URLs correspondentes a um checkout local, use opcionalmente
`--origin-url https://raw.githubusercontent.com/n64decomp/sm64/<commit>/`.
O argumento apenas registra a procedência declarada; não faz download e
não verifica remotamente se o checkout corresponde a ela. Os hashes locais
permitem conferir essa correspondência.

## Atribuição e direitos

Super Mario 64 e seus dados originais são da Nintendo. A referência pública
é mantida pelos contribuidores de `n64decomp/sm64`. O código deste importador
e suas fixtures autorais seguem a licença do framework. Os dados derivados
do jogo em `levels/ttc_sm64_static.json` **não recebem a licença MIT do
framework**; a disponibilização do código de uma decompilação não altera
automaticamente os direitos sobre dados originais do jogo.

## Verificação

Os testes Python usam somente fragmentos C sintéticos autorais, sem assets:

```powershell
python -m unittest discover -s tests -p test_import_sm64.py -v
cargo test --test imported_geometry
```

O primeiro comando cobre grupos de superfícies, constantes, índices, seleção
de área, scripts locais, colecionáveis, relatório de omissões, substituição
de arquivo e falhas sem saída parcial. O segundo usa os dados estáticos
públicos já importados para verificar a integração real de colisão.
