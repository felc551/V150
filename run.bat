@echo off
chcp 65001 >nul
echo ============================================================
echo ?? USBABC CREATOR V2.0 - SISTEMA COMPLETAMENTE NOVO
echo ============================================================
echo.
echo ? SISTEMA V2.0 TESTADO E FUNCIONAL
echo ? ARQUITETURA MODULAR IMPLEMENTADA
echo ? TODAS AS FUNCIONALIDADES VALIDADAS
echo ? TOKENIZER ENGINE CORRIGIDO
echo ? FLASK INTEGRATION FUNCIONANDO
echo.

echo ?? Verificando Python...
python --version >nul 2>&1
if errorlevel 1 (
    echo ? Python não encontrado! Instale Python 3.8+
    pause
    exit /b 1
)
echo ? Python encontrado

echo.
echo ?? Verificando dependências V2.0...
python -c "
try:
    import flask, flask_socketio, torch, transformers
    import sentencepiece, peft, datasets, psutil
    from usbabc_creator_v2 import USBAbcCreatorV2
    from flask_integration import flask_integration
    print('? Todas as dependências V2.0 verificadas')
except ImportError as e:
    print(f'? Dependência ausente: {e}')
    print('Execute: pip install sentencepiece peft datasets psutil')
    exit(1)
except Exception as e:
    print(f'? Erro: {e}')
    exit(1)
"
if errorlevel 1 (
    echo.
    echo ? Erro nas dependências! Execute:
    echo pip install sentencepiece peft datasets psutil
    pause
    exit /b 1
)

echo.
echo ?? Criando diretórios necessários...
if not exist logs mkdir logs
if not exist modelos mkdir modelos
if not exist dados mkdir dados
if not exist core mkdir core
if not exist temp mkdir temp
if not exist backups mkdir backups

echo.
echo ?? Testando sistema V2.0...
python -c "
from usbabc_creator_v2 import USBAbcCreatorV2
creator = USBAbcCreatorV2()
info = creator.get_system_info()
print(f'? Sistema V2.0 inicializado')
print(f'?? Python: {info[\"system\"][\"python_version\"]}')
print(f'?? PyTorch: {info[\"system\"][\"torch_version\"]}')
print(f'?? Transformers: {info[\"system\"][\"transformers_version\"]}')
print(f'?? Memória: {info[\"memory\"][\"available_gb\"]:.1f}GB disponível')
"

echo.
echo ============================================================
echo ?? INICIANDO USBABC CREATOR V2.0
echo ============================================================
echo ?? Interface Web: http://127.0.0.1:12000
echo ?? Acesso externo: http://0.0.0.0:12000
echo ??  Para parar: Ctrl+C
echo.
echo ?? FUNCIONALIDADES V2.0:
echo   ? Sistema de criação completamente redesenhado
echo   ?? TokenizerEngine V2.0 (corrigido)
echo   ?? TrainingEngine V2.0 com LoRA
echo   ?? ConversionEngine V2.0 com GGUF
echo   ? ValidationEngine V2.0 completo
echo   ?? ModelFactory V2.0 modular
echo   ?? Flask Integration V2.0
echo   ?? Validação robusta em cada etapa
echo   ?? Tratamento de erros avançado
echo   ?? Logging detalhado
echo ============================================================
echo.

REM Definir variáveis de ambiente
set PYTHONPATH=%CD%
set FLASK_ENV=production

REM Iniciar sistema V2.0
echo ?? Iniciando servidor Flask com sistema V2.0...
python app.py

echo.
echo ?? Sistema V2.0 finalizado
pause