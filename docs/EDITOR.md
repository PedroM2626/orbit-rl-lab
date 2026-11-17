# Editor local 3D

```powershell
cargo build --release
python editor/server.py
```

Abra <http://127.0.0.1:8765/>. O editor usa Three.js 0.170.0 e OrbitControls
vendorizados em `editor/vendor/`, com licença MIT incluída. Não é necessário
Node, npm, acesso à internet ou instalação de bibliotecas Python para visualizar,
editar ou jogar uma fase. É necessário um navegador com WebGL 2.

## Editar

- Escolha uma fase e uma missão/variação nos seletores superiores.
- Arraste o mouse para orbitar; use a roda para zoom. O botão **Enquadrar**
  mostra a fase completa.
- Clique em um objeto na cena ou na lista. Um clique duplo na lista aproxima
  a câmera; a tecla **F** enquadra o objeto selecionado.
- O painel da direita permite editar posições e dimensões em metros, rotações
  XYZ em radianos, materiais, movimento de plataformas e gravidade.
- **Mover** / tecla **G** mostra eixos que podem ser arrastados diretamente
  na cena. **Girar** / tecla **R** mostra anéis de rotação para plataformas,
  malhas, perigos e campos de gravidade. Clique no botão novamente para encerrar. A animação pausa durante
  a edição direta para permitir alterar a pose base; mover um inimigo pelo
  gizmo também desloca sua patrulha.
- O botão **+** adiciona o tipo escolhido no centro de interesse da câmera.
  **Duplicar** e **Excluir** modificam o objeto selecionado.
- Abra **JSON do objeto** para editar campos adicionais, incluindo requisitos
  de estrelas, patrulhas, variantes e dados de malhas. Sem seleção, esse painel
  contém o documento inteiro. Campos desconhecidos são preservados.
- **Campos G** mostra os volumes de gravidade; **Animação** pausa a prévia
  das plataformas. Mudar a variação muda o `time_scale` e a visibilidade dos
  objetos condicionais.
- **Volumes** mostra colisões auxiliares identificadas como paredes invisíveis
  e zonas de morte. Elas ficam ocultas na visualização normal e são ignoradas
  pelo enquadramento geral, pois podem ser milhares de metros maiores que o
  percurso. Sua colisão continua ativa no simulador.
- **Salvar fase** ou **Ctrl+S** grava atomicamente em `levels/<arquivo>.json`.
  **Exportar** baixa uma cópia e **Abrir JSON** importa um arquivo. Mudanças
  ainda não salvas são indicadas pelo ponto no botão Salvar.

### Waypoints

Escolha **Waypoint** no seletor e clique em **+** para adicionar um ponto no
centro de interesse da câmera. O novo ponto tem `radius: 1`, `reward: 0.1`,
`yaw: 0`, `ordered: true`, `spawn` e `respawn` desmarcados e `variants: []`.
Ele pode ser selecionado na cena ou na lista, movido com **Mover** / **G** e
editado no inspetor. O losango identifica o ponto e a esfera em arame mostra sua
região de ativação; anéis ciano e laranja distinguem os papéis de início e
checkpoint, respectivamente.

- `position` e `radius` definem a posição e o raio da região de ativação.
- `reward` é a recompensa em ponto flutuante e pode ser zero; `yaw` é editado em
  radianos.
- `ordered` insere o ponto na sequência de rota.
- `spawn` permite referenciá-lo como início de uma variação; `respawn` faz o
  ponto virar checkpoint ao ser atingido. Um waypoint pode combinar funções.
- `variants` contém os IDs das variações em que o ponto está ativo, como nas
  demais entidades.

Sem selecionar um objeto, o inspetor da fase oferece **Início da variação ·
waypoint** para preencher `spawn_waypoint` da variação atual. A lista contém
somente waypoints ativos com `spawn: true`; a opção vazia remove essa referência.
Se a variação já tiver `spawn` explícito, a escolha fica desabilitada, pois o
núcleo rejeita a combinação ambígua com `spawn_waypoint`. Para substituí-la,
remova explicitamente `spawn` da variação no JSON da fase; o editor não apaga
esses dados silenciosamente. O marcador de início resolve `variant.spawn`,
depois `spawn_waypoint` e, por fim, `level.spawn`.

Durante **Jogar**, waypoints visitados são ocultados conforme `snapshot.waypoints`
e `next_waypoint` recebe destaque. O HUD mostra o progresso entre os waypoints
ativos, o próximo ponto, o checkpoint de respawn e o contador de mortes.

### Eventos dinâmicos e moedas roxas/azuis

`switches` e `breakables` (caixas) aparecem na lista (SWITCH, CAIXA) e na cena, podem ser adicionados com **+** e editados no inspetor. Colecionáveis com `spawn` mostram a regra (gatilho, origem, `at`, tempo de vida) no inspetor. Um switch ou caixa referenciado por `spawn.source` não pode ser excluído enquanto houver dependentes. Moedas roxas (`purple_coin`) e azuis (`blue_coin`) têm cor própria e estão entre os tipos do seletor **+**.

Em **Jogar**, colecionáveis dormentes ficam ocultos até surgirem, e os já coletados, expirados, ativados ou quebrados desaparecem conforme o estado Rust. O HUD mostra `◈` (roxas) e `◇` (azuis) quando a fase as contém, e `LIMITE DE TEMPO` ao esgotar o `max_steps` da variação.

As malhas estáticas importadas aparecem como geometria triangular. Seus vértices
podem ser alterados no JSON, mas o editor não é um modelador de malhas. Objetos
inativos na variação permanecem na lista com opacidade reduzida.
Malhas também aceitam `position`, `rotation` XYZ e `motion`, usando vértices
locais. A posição e rotação ausentes equivalem a zero, preservando os arquivos
antigos que usam vértices diretamente em coordenadas mundiais.
Plataformas e malhas também podem seguir trilhos em `motion.path`: a prévia
usa distância acumulada em metros, `path_speed`, `path_phase`, `path_offset`
e `path_loop`. Sem loop, a trajetória vai e volta; com loop, o final volta
ao começo sem inserir um segmento adicional. Rotações ou oscilações do mesmo
`motion` são aplicadas após a posição no trilho. O painel e o gizmo permitem
editar o deslocamento do trilho sem reescrever seus pontos.
O tipo `motion.kind = "swing"` aplica uma oscilação angular com `amplitude`
em radianos. `surface_velocity` define transporte em esteiras em metros por
segundo no espaço mundial; a malha permanece imóvel.
O botão **Inspecionar interior da malha** alterna transparência e arestas para
permitir inspecionar torres fechadas a partir de fora; essa é uma preferência
de visualização, sem alteração nos dados de colisão.
Malhas usam um buffer de vértices/índices por objeto. A geração de arestas é
omitida em malhas acima de 40 mil triângulos; o JSON textual só é gerado quando
seu painel é aberto, para evitar cópias grandes durante a navegação. A API de
escrita aceita documentos de até 256 MB.

O painel de gravidade distingue centro de atração e centro da região. Regiões
esféricas, caixas e cilindros são mostradas em arame; campos ilimitados exibem
somente marcadores/vetores. Segmentos exibem a linha entre `center` e `end`.
Em cilindros, `radius` define o raio e `half_extents.y` a metade da altura.
A rotação orienta a região; inverter a direção altera a seta do campo uniforme.
O gizmo de translação move o centro, a região explícita e a extremidade do
segmento juntos; os campos numéricos permitem editá-los separadamente.

## Jogar com o mesmo simulador de treinamento

**Jogar** carrega a DLL/biblioteca compilada em `target/release/` (ou
`target/debug/`), cria uma instância nativa e renderiza seu estado. As edições são
salvas em um arquivo temporário para esta prévia; a fase original só é alterada
ao usar **Salvar fase**. Não existe física JavaScript alternativa.

| Controle | Ação |
| --- | --- |
| W/A/S/D | Movimento nos eixos tangentes usados pelo simulador |
| Espaço | Pulo; soltar reduz a altura |
| Shift | Agachar / ação aérea correspondente ao perfil |
| E | Giro |
| Escape ou Parar | Encerrar a prévia |

A câmera segue o agente e o modelo visual se alinha ao vetor de gravidade.
Moedas, estrelas e inimigos derrotados desaparecem conforme o estado Rust.
A animação de patrulhas e thwomps segue as fórmulas do simulador e o relógio
da variação; o simulador nativo permanece a referência para colisão, dano e
recompensa. O editor é uma
ferramenta interativa a 30 ações por segundo, separada do treinamento sem
renderização. A interface HTTP não deve ser usada para medir throughput.

No Windows, encerre o servidor com **Ctrl+C** antes de recompilar a biblioteca
após usar **Jogar**: o processo mantém a DLL carregada mesmo depois de parar
a prévia. Reinicie o servidor após `cargo build --release`.

## Servidor e arquivos

```powershell
python editor/server.py --port 8766 --levels E:\meus-niveis
```

Como na interface Python, `MARIO_RL_LIBRARY` pode apontar para uma DLL/so/dylib
específica, útil ao validar um build isolado sem substituir a biblioteca em uso.

Por padrão o servidor escuta apenas `127.0.0.1`. A API de escrita aceita arquivos
`.json` resolvidos dentro da pasta de fases configurada, rejeita travessia de
diretórios e origens de navegador diferentes e usa substituição atômica para
evitar arquivos parcialmente gravados. O servidor é local e não implementa
autenticação para hospedagem pública. Uma única sessão de prévia de simulação
é compartilhada por todas as abas que acessam a mesma instância do servidor.

| Endpoint | Uso |
| --- | --- |
| `GET /api/levels` | Lista de arquivos, IDs e nomes |
| `GET /api/levels/<nome>.json` | Documento completo |
| `PUT /api/levels/<nome>.json` | Salvar documento JSON |
| `POST /api/sim/start` | `{ "level": <documento>, "variant": "id" }` |
| `POST /api/sim/step` | `{ "actions": [x,z,jump,crouch,spin], "steps": 1 }` |
| `POST /api/sim/stop` | Encerrar a instância nativa |

Os cursos incluídos são aproximações autorais identificadas por `provenance`,
com materiais e entidades de depuração. A prévia não reproduz a arte original
dos jogos nem garante fidelidade visual ou física a qualquer título.
