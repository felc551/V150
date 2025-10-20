@echo off
chcp 65001 >nul
echo ==========================================
echo ?? CORRIGINDO ERRO LINHA 157 + CHAT
echo ==========================================
echo.

REM Detectar caminho do script
set "SCRIPT_FILE="
if exist "script.js" set "SCRIPT_FILE=script.js"
if exist "static\js\script.js" set "SCRIPT_FILE=static\js\script.js"
if exist "static\script.js" set "SCRIPT_FILE=static\script.js"

if "%SCRIPT_FILE%"=="" (
    echo ? script.js não encontrado!
    pause
    exit /b
)

echo ? Encontrado: %SCRIPT_FILE%
echo.

REM Backup
copy "%SCRIPT_FILE%" "%SCRIPT_FILE%.backup" >nul 2>&1
echo ? Backup criado
echo.

echo ?? Aplicando correções...
echo.

REM Correção 1: Linha 157 - adicionar verificação de null
powershell -NoProfile -Command ^
"$file = '%SCRIPT_FILE%'; ^
$content = Get-Content $file -Raw -Encoding UTF8; ^
Write-Host '1. Corrigindo linha 157 (quantModelPath)...'; ^
$content = $content -replace \"document\.getElementById\('quantModelPath'\)\.value = result\.path;\", \"const qmp = document.getElementById('quantModelPath'); if(qmp) qmp.value = result.path;\"; ^
Write-Host '2. Corrigindo linha 159 (quantOutputPath)...'; ^
$content = $content -replace \"document\.getElementById\('quantOutputPath'\)\.value = \`\`modelos/\", \"const qop = document.getElementById('quantOutputPath'); if(qop) qop.value = \`\`modelos/\"; ^
Write-Host '3. Habilitando chat no upload...'; ^
$content = $content -replace \"(enableChat\(\);[\s]+checkTrainingReady\(\);)\", \"const mi = document.getElementById('messageInput'); const sm = document.getElementById('sendMessage'); if(mi) mi.disabled = false; if(sm) sm.disabled = false; `$1\"; ^
Write-Host '4. Habilitando chat no Socket model_loaded...'; ^
$content = $content -replace \"(socket\.on\('model_loaded', function\(data\) \{[^\}]+console\.log[^\;]+;)\", \"`$1 const mi = document.getElementById('messageInput'); const sm = document.getElementById('sendMessage'); if(mi) { mi.disabled = false; mi.placeholder = 'Digite sua mensagem...'; } if(sm) sm.disabled = false;\"; ^
Write-Host '5. Habilitando chat no status inicial...'; ^
$content = $content -replace \"(if \(status\.loaded\) \{[^\}]+enableChat\(\);)\", \"const mi = document.getElementById('messageInput'); const sm = document.getElementById('sendMessage'); if(mi) mi.disabled = false; if(sm) sm.disabled = false; `$1\"; ^
Set-Content $file -Value $content -Encoding UTF8 -NoNewline; ^
Write-Host '? Todas as correções aplicadas!' -ForegroundColor Green"

echo.
echo ==========================================
echo ? CORREÇÕES APLICADAS:
echo ==========================================
echo 1. ? Erro linha 157 CORRIGIDO (null check)
echo 2. ? Erro linha 159 CORRIGIDO (null check)
echo 3. ? Chat habilitado no upload
echo 4. ? Chat habilitado no Socket.IO
echo 5. ? Chat habilitado no status inicial
echo.
echo ?? Backup: %SCRIPT_FILE%.backup
echo.
echo ?? TESTE:
echo    1. Recarregue a página (F5)
echo    2. Faça upload do modelo
echo    3. Chat deve habilitar AUTOMATICAMENTE
echo.
pause