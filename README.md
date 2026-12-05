# Voxcue · Holyrics Voice Pilot

Aplicação local de baixa latência para Windows destinada ao operador de projeção de igreja. Captura o áudio da mesa de som via WASAPI, segmenta fala com `silero-vad`, transcreve português localmente com `faster-whisper` e identifica referências bíblicas e comandos de navegação por máquina de estados determinística (**sem regex**).

## Modelo de Segurança Semi-Automático

- **Zero projeção às cegas de versículos:** toda referência bíblica detectada passa por validação canônica *fail-closed* nos 66 livros e entra em uma fila de revisão do operador (`DRAFT_PARTIAL` → `PENDING`). Apenas itens confirmados pelo operador chegam ao Holyrics.
- **Fail-closed por padrão:** homônimos cotidianos (*"João falou três vezes"*, *"números três cinco"*), compostos ambíguos sem marcador explícito (*"Gênesis vinte um"*), intervalos invertidos ou capítulos/versículos inexistentes são descartados sem projeção implícita.
- **Comandos de voz (`NEXT`, `PREVIOUS`, `CLEAR`):** seguem `session.require_operator_confirm_for_commands` (`true` por padrão, exigindo confirmação na fila; quando `false`, executam automaticamente apenas enquanto a projeção estiver em `DISPLAYING`, permanecendo inoperantes em `IDLE`).
- **Ports & Adapters preservado:** `TranscriptSource -> TranscriptParser -> SessionOrchestrator -> FastAPI/WebSocket -> HolyricsAdapter -> Holyrics`.

## Instalação

### Ambiente de desenvolvimento e demonstração local (Linux / WSL2)

```bash
uv sync --extra dev
```

Não instale `torch`, `silero-vad`, `faster-whisper` ou `sounddevice` no ambiente WSL2/Linux de demonstração quando estiver validando apenas o fluxo simulado.

### Ambiente completo de produção no Windows (Python 3.11+)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Ambiente completo com captura WASAPI, Silero VAD, Faster-Whisper, Bandeja do Sistema e testes
pip install -e ".[windows-stt,windows-app,dev]"
```

### Modo Desktop Windows (`.exe` / Bandeja do Sistema — Plug-and-Play · Issue #14)

Para o operador da mídia usar no Windows **sem terminal, sem editar YAML e sem Python instalado**:

```powershell
# No Windows PowerShell, na raiz do repositório:
.\packaging\windows\build_windows.ps1
```

Isso gera:
- `dist\Voxcue\Voxcue.exe` (executável pronto `--onedir` com ícone na bandeja do Windows, janela dedicada estilo app e cache automático de modelos Whisper em `%LOCALAPPDATA%\voxcue\models`).
- `packaging\windows\Output\VoxcueSetup-0.1.0.exe` (instalador Inno Setup com atalho na Área de Trabalho, caso o Inno Setup 6 esteja instalado).

Na primeira abertura do `Voxcue.exe`, o painel abre automaticamente a janela **⚙ Configurar** para você escolher a mesa de som/microfone na lista e colar o token do Holyrics — salvando tudo em `%LOCALAPPDATA%\voxcue\config.yaml` sem precisar reiniciar o programa. Fechar a janela mantém o serviço rodando na bandeja do relógio.

## Configuração (`config.yaml`)

1. Copie `config.example.yaml` para `config.yaml` (ignorado pelo git).
2. Defina `projection.holyrics.host` (padrão seguro `127.0.0.1`) e `web.host` (`127.0.0.1`). Placeholders literais como `[IP_ADDRESS]` e `PREENCHER_TOKEN_LOCAL` são rejeitados de forma *fail-closed*.
3. Preencha `projection.holyrics.token` ou exporte `HOLYRICS_TOKEN` no ambiente (variável de ambiente tem precedência). O token é redigido automaticamente nos logs HTTP (`***REDACTED***`) e em mensagens de erro.
4. Opcionalmente, defina `projection.holyrics.bible_version` (ex.: `"NVI"` ou `"ARA"`) caso queira forçar a tradução enviada em `ShowVerse`.
5. Ajuste `session.require_operator_confirm_for_commands` (`true` recomendado para operação assistida) e `session.cooldown_seconds` (padrão `45.0`).

## Demonstração Local Controlada (`http://127.0.0.1:8765/demo`)

A demonstração usa os **componentes reais** da aplicação (`TranscriptParser`, `SessionOrchestrator`, `FastAPI/WebSocket`, interface web do operador e `HolyricsAdapter`), substituindo apenas as bordas externas por `FakeTranscriptSource` e `HolyricsMockServer` em loopback (`127.0.0.1` em porta efêmera com token exclusivo de teste). Todas as rotas e controles de demo vivem estritamente em `tests/simulators/`.

> **Atenção:** a porta `8765` é compartilhada com o modo `--dry-run`. Nunca execute `voice-pilot --dry-run` e `tests.simulators.manual_demo` simultaneamente na mesma porta.

### Iniciar e parar

```bash
# Iniciar demonstração (somente loopback)
.venv/bin/python -m tests.simulators.manual_demo --host 127.0.0.1 --port 8765
```

Abra **`http://127.0.0.1:8765/demo`** no navegador.

- Para encerrar graciosamente e fechar `FakeTranscriptSource`, `HolyricsAdapter` e `HolyricsMockServer`, pressione `Ctrl+C` no terminal.
- Reiniciar o processo reinicia a sequência de 16 segmentos do início (`0 / 16`) e limpa o estado do mock.
- Para inspecionar o estado e as chamadas recebidas pelo mock sem vazar tokens, clique em **Mock Holyrics** na barra superior ou acesse `http://127.0.0.1:8765/demo/mock`.

### Roteiro de Ensaio Manual (16 Segmentos)

Use o botão **Próximo Segmento** em `/demo` e opere a fila na interface do operador abaixo:

| # | `segment_id` | Fala simulada | Comportamento esperado na UI / Mock |
| --- | --- | --- | --- |
| 1 | `seg-001` | *"Boa noite igreja, pode passar o slide dos avisos."* | Comando `NEXT` ignorado em `IDLE`; fila vazia; 0 chamadas no mock. |
| 2 | `seg-002` | *"O irmão João falou três vezes essa semana sobre perseverança."* | Homônimo descartado (*fail-closed*); aparece apenas no feed de transcrição. |
| 3 | `seg-003` | *"Nós vemos lá em Romanos capítulo oito essa promessa maravilhosa."* | Referência incompleta sem versículo; rejeitada sem entrar na fila. |
| 4 | `seg-004` | *"Abram em João capítulo três versículo noventa."* | Versículo fora do limite canônico (João 3 tem 36); rejeitada. |
| 5 | `seg-010` (parcial) | *"Abram comigo em primeira Coríntios capítulo treze versículo quatro"* | Entra na fila como `DRAFT_PARTIAL` (`1 Coríntios 13:4`). |
| 6 | `seg-010` (final) | *"Abram comigo em primeira Coríntios capítulo treze do versículo quatro ao seis"* | Consolida o mesmo card para `PENDING` (`1 Coríntios 13:4-6`). **Ação:** clique `+1` em **Fim** para ajustar para `1 Coríntios 13:4-7` e pressione `Enter` para projetar (`EM TELA`, mock recebe `46013004..46013007`). |
| 7 | `seg-011` | *"Repito para quem está abrindo, primeira Coríntios capítulo treze do quatro ao seis"* | Bloqueado pelo cooldown de 45s (chave original); fila permanece vazia. |
| 8 | `seg-012` | *"Lendo primeira Coríntios treze do quatro ao sete"* | Bloqueado pelo cooldown de 45s (chave editada/confirmada); fila permanece vazia. |
| 9 | `seg-013` | *"Pode passar para o próximo versículo"* | Em `DISPLAYING`, comando `NEXT` entra como `PENDING`. **Ação:** confirme com `Enter` → mock `ActionNext` (`current_slide_index: 1`). |
| 10 | `seg-014` | *"Por favor volte ao versículo anterior"* | Comando `PREVIOUS` entra como `PENDING`. **Ação:** confirme com `Enter` → mock `ActionPrevious` (`current_slide_index: 0`). Teste também `←`/`→` para navegação direta. |
| 11 | `seg-015` | *"Isso lembra o texto conhecido de João capítulo três versículo dezesseis"* | Entra como `PENDING` (`João 3:16`). **Ação:** pressione `Del` para **Descartar** sem projetar. |
| 12 | `seg-015b` | *"Agora sim, vamos abrir em João capítulo três versículo dezesseis"* | Apenas 3s após o descarte: o descarte liberou o cooldown, permitindo que `João 3:16` reentre normalmente na fila (`Del` ou `Enter`). |
| 13 | `seg-016` | *"Para encerrar abram no Salmo cento e dezenove versículo cento e cinco"* | Entra `Salmos 119:105`. **Ação:** confirme com `Enter` → mock `ShowVerse` (`19119105`). |
| 14 | `seg-017` | *"Por favor limpa a tela"* | Comando `CLEAR` entra como `PENDING`. **Ação:** confirme com `Enter` (ou teste `Esc`) → `CloseCurrentPresentation` e estado volta a `IDLE`. |
| 15 | `seg-018` | *"Próximo slide"* | Novamente em `IDLE`, comando `NEXT` volta a ser ignorado. |
| 16 | `seg-019` | *"Recordando mais uma vez primeira Coríntios treze do quatro ao sete"* | Após mais de 45s do item original (`1012s` → `1070s`), o cooldown expirou e `1 Coríntios 13:4-7` volta a ser aceito. |

### Atalhos de Teclado da UI

- `Enter`: confirma/projeta a sugestão selecionada.
- `Del`: descarta a sugestão selecionada.
- `↑` / `↓`: navega entre os cards pendentes na fila.
- `←` / `→`: slide anterior / próximo slide direto no palco.
- `Esc`: limpa a tela de projeção (`CloseCurrentPresentation` + retorno a `IDLE`).

## Execução Real e CLI

```powershell
# 1. Lista dispositivos de entrada WASAPI no Windows
voice-pilot --list-devices

# 2. Verificacao rapida pre-culto (config, catalogo, Holyrics, audio WASAPI, VAD e Whisper)
voice-pilot --check

# 3. Sessao real com mesa de som e Holyrics (opcional: --device / --device-index)
voice-pilot --open-browser

# Ensaio local sem audio e sem efeito no Holyrics
voice-pilot --dry-run --no-audio --open-browser
```

Na interface do operador, cada card pendente exibe o trecho exato transcrito pelo Whisper que originou a sugestão, e o indicador **Áudio** no topo mostra o medidor de nível em tempo real (`VU`) e detecção de fala (`VAD`).

## Testes e Portões de Qualidade

```bash
.venv/bin/pytest
.venv/bin/pytest tests/unit tests/integration
.venv/bin/pytest tests/e2e
.venv/bin/ruff check .
.venv/bin/ruff format --check .
.venv/bin/mypy src
uv lock --check
git diff --check
```

## Limitações da Simulação Local e Checklist 10 Minutos Antes do Culto (Windows)

O ambiente Linux/WSL2 valida **exclusivamente** o pipeline lógico e HTTP simulado (`FakeTranscriptSource` + `HolyricsMockServer` em loopback). **Não** são validados neste ambiente: captura real WASAPI/mesa de som, runtime real do Silero VAD / Faster-Whisper, nem interoperabilidade com o Holyrics Desktop real.

Antes de usar em culto ao vivo no Windows, execute este checklist na máquina da igreja:

1. **Dispositivo WASAPI:** rode `voice-pilot --list-devices`, confirme o índice ou nome exato do canal limpo da mesa de som sob host API `Windows WASAPI` e configure `audio.device_name`, `audio.input_sample_rate` e `audio.channels` em `config.yaml` (ou passe `--device` / `--device-index`).
2. **Holyrics API Server:** habilite a API Server no Holyrics Desktop (*Arquivo > Configurações > API Server*), configure `projection.holyrics.host`, `port` e `token` (ou `HOLYRICS_TOKEN`).
3. **Prontidão pre-culto:** rode `voice-pilot --check` e confirme `[OK]` em catálogo, Holyrics, dispositivo de áudio, `silero_vad`, `faster_whisper` e `torch`.
4. **Teste ao vivo antes da transmissão:** abra `voice-pilot --open-browser`, aguarde `Áudio` sair de *Carregando modelo STT* para *Online*, fale um versículo no microfone observando a barra VU pulsar e valide `ShowVerse`, `ActionNext`, `ActionPrevious` e `CloseCurrentPresentation` diretamente no Holyrics.
