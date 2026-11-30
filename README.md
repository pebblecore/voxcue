# Holyrics Voice Pilot

Sistema local de baixa latência para Windows que captura o áudio limpo da mesa de som via WASAPI, segmenta voz com `silero-vad`, transcreve localmente com `faster-whisper` e detecta referências bíblicas e comandos de navegação por máquina de estados determinística (sem regex). Todas as sugestões passam por validação canônica *fail-closed* dos 66 livros e entram em uma fila web semi-automática antes de acionar a API Server local do Holyrics.

## Princípios de Arquitetura

- **Zero projeção às cegas:** o operador revisa, ajusta intervalos (`-1`/`+1`) e confirma com um toque (`Enter`).
- **Fail-closed canônico:** capítulos/versículos inexistentes, homônimos cotidianos (*"João falou três vezes"*) ou empates ambíguos nunca geram projeção implícita.
- **Parser determinístico sem regex:** normalizador léxico + conversor posicional de numerais falados em português (`1..199` e ordinais `1ª..3ª`) + *n-gramas* + máquina de estados finita.
- **Ports & Adapters:** captura/STT isolada atrás de `TranscriptSource` e projeção atrás de `ProjectionPort` (`HolyricsAdapter` v1 + `ProjectionAdapterRegistry` pronto para OBS, FreeShow ou projetor WebSocket próprio).

## Instalação no Windows (Python 3.11+)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Ambiente completo com captura WASAPI, Silero VAD, Faster-Whisper e ferramentas de teste
pip install -e ".[windows-stt,dev]"
```

## Configuração

1. Copie `config.example.yaml` para `config.yaml`. Esse arquivo é ignorado pelo git, pois contém o token e os IPs da máquina.
2. Preencha `projection.holyrics.token` com o token gerado na API Server do Holyrics.
   Alternativamente, defina a variável de ambiente `HOLYRICS_TOKEN`, que tem precedência sobre o arquivo.
3. Confirme `projection.holyrics.host` e `web.host`.

## Execução

```powershell
# Lista os dispositivos de entrada WASAPI e encerra
voice-pilot --list-devices

# Sessão real com a mesa de som e o Holyrics
voice-pilot

# Ensaio sem Holyrics e sem captura de áudio (interface apenas)
voice-pilot --dry-run --no-audio --open-browser
```

A interface do operador fica disponível em `http://<web.host>:<web.port>` (padrão `http://127.0.0.1:8765`).

### Opções principais

| Opção | Efeito |
| --- | --- |
| `-c, --config` | Caminho para o `config.yaml` (padrão: `./config.yaml`) |
| `--catalog` | Caminho para o catálogo dos 66 livros |
| `--dry-run` | Usa o adapter `null` (sem efeito no Holyrics) |
| `--no-audio` | Usa a fonte silenciosa, sem placa de som nem Whisper |
| `--host` / `--port` | Sobrescreve `web.host` e `web.port` |
| `--open-browser` | Abre a interface no navegador padrão |

## Testes

```powershell
pytest
ruff check src tests
ruff format --check src tests
```
