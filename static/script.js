// Sistema de Fine-Tuning - Frontend UNIFICADO E COMPLETO
console.log('🔧 DEBUG: Script carregado!');

// Função auxiliar para logs (escopo global)
function addLog(text) {
    const logDiv = document.createElement('div');
    logDiv.className = 'log-item';
    const timestamp = new Date().toLocaleTimeString();
    logDiv.textContent = `[${timestamp}] ${text}`;
    
    const logsContainer = document.getElementById('logs');
    if (logsContainer) {
        logsContainer.appendChild(logDiv);
        logsContainer.scrollTop = logsContainer.scrollHeight;
    }
}

// Função para criar modelo do zero com treinamento automático
function createModelFromScratch() {
    console.log('🚀 Iniciando criação de modelo do zero com treinamento automático');
    
    const createBtn = document.getElementById('createModel');
    
    try {
        addLog('🚀 Iniciando criação de modelo do zero com treinamento automático...');
        addLog('📁 Processando todos os arquivos da pasta /dados...');
        
        createBtn.classList.add('loading');
        createBtn.disabled = true;
        
        fetch('/create_model_with_training', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({
                auto_train: true,
                include_all_data: true,
                output_format: 'gguf'
            })
        }).then(response => response.json()).then(data => {
            if (data.success) {
                addLog('✅ Modelo criado e treinado com sucesso!');
                addLog(`📦 Modelo salvo em: ${data.model_path}`);
            } else {
                addLog(`❌ Erro: ${data.error}`);
            }
        }).catch(error => {
            console.error('❌ Erro na criação:', error);
            addLog(`❌ Erro: ${error.message}`);
        }).finally(() => {
            createBtn.classList.remove('loading');
            createBtn.disabled = false;
        });
        
    } catch (error) {
        console.error('❌ Erro:', error);
        addLog(`❌ Erro: ${error.message}`);
        createBtn.classList.remove('loading');
        createBtn.disabled = false;
    }
}

let socket;
let appState = {
    modelLoaded: false,
    dataLoaded: false,
    trainingActive: false,
    modelPath: null,
    dataPath: null,
    dataFile: null
};

// Aguardar DOM carregar
document.addEventListener('DOMContentLoaded', () => {
    console.log('🔧 DEBUG: DOM carregado, inicializando elementos');
    console.log('🔧 DEBUG: Testando JavaScript - FUNCIONANDO!');
    
    // Inicializar Socket.IO após DOM carregar
    socket = io();
    console.log('🔧 DEBUG: Socket.IO inicializado:', socket);
    
    // Elementos DOM
    const modelFile = document.getElementById('modelFile');
    const dataFile = document.getElementById('dataFile');
    const startTraining = document.getElementById('startTraining');
    const saveModel = document.getElementById('saveModel');
    const messageInput = document.getElementById('messageInput');
    const sendMessage = document.getElementById('sendMessage');
    const chatMessages = document.getElementById('chatMessages');
    const modelStatus = document.getElementById('modelStatus');
    const createModelBtn = document.getElementById('createModel');
    
    console.log('🔧 DEBUG: Elementos encontrados:', {
        modelFile: !!modelFile,
        dataFile: !!dataFile,
        startTraining: !!startTraining,
        saveModel: !!saveModel,
        messageInput: !!messageInput,
        sendMessage: !!sendMessage,
        chatMessages: !!chatMessages,
        modelStatus: !!modelStatus,
        createModelBtn: !!createModelBtn
    });
    
    // ============================================================
    // CRIAR MODELO DO ZERO
    // ============================================================
    console.log('🔧 DEBUG: Verificando botão createModel:', createModelBtn);
    console.log('🔧 DEBUG: Tipo do elemento:', typeof createModelBtn);
    console.log('🔧 DEBUG: ID do elemento:', createModelBtn ? createModelBtn.id : 'N/A');
    
    if (createModelBtn) {
        console.log('🔧 DEBUG: Botão criar modelo encontrado, adicionando evento');
        
        // Adicionar evento de click
        createModelBtn.addEventListener('click', async (event) => {
            console.log('🚀 EVENTO CLICK: Criação de modelo do zero com treinamento automático');
            event.preventDefault();
            
            // Chamar função de criação automática (sem popup)
            createModelFromScratch();
        });
    } else {
        console.log('🔧 DEBUG: Botão criar modelo não encontrado!');
    }

    // ============================================================
    // UPLOAD DO MODELO
    // ============================================================
    if (modelFile) {
        modelFile.addEventListener('change', async (e) => {
            const file = e.target.files[0];
            if (!file) return;

            const formData = new FormData();
            formData.append('model', file);

            try {
                addLog(`📥 Carregando: ${file.name} (${formatBytes(file.size)})`);
                updateStatus('Carregando modelo...', false);
                
                const xhr = new XMLHttpRequest();
                
                xhr.upload.addEventListener('progress', (e) => {
                    if (e.lengthComputable) {
                        const percent = (e.loaded / e.total) * 100;
                        addLog(`📤 Upload: ${percent.toFixed(1)}%`);
                        updateProgress(percent);
                    }
                });
                
                xhr.addEventListener('load', () => {
                    if (xhr.status === 200) {
                        const result = JSON.parse(xhr.responseText);
                        if (result.success) {
                            appState.modelLoaded = true;
                            appState.modelPath = result.path;
                            const qmp = document.getElementById('quantModelPath'); if(qmp) qmp.value = result.path;
                            const fileName = result.path.split(/[/\\]/).pop().replace('.gguf', '');
                            document.getElementById('quantOutputPath').value = `modelos/${fileName}_q4_k_m.gguf`;
                            updateStatus('Modelo carregado', true);
                            const mi = document.getElementById('messageInput'); const sm = document.getElementById('sendMessage'); if(mi) mi.disabled = false; if(sm) sm.disabled = false; enableChat();
                            checkTrainingReady();
                            addLog('✅ ✓ Modelo carregado com sucesso!');
                        } else {
                            throw new Error(result.error || 'Erro no upload');
                        }
                    } else {
                        throw new Error(`Erro HTTP: ${xhr.status}`);
                    }
                });
                
                xhr.addEventListener('error', () => {
                    throw new Error('Erro de rede durante upload');
                });
                
                xhr.open('POST', '/upload_model');
                xhr.send(formData);
                
            } catch (error) {
                addLog(`❌ Erro: ${error.message}`);
                updateStatus('Erro no carregamento', false);
            }
        });
    }

    // ============================================================
    // UPLOAD DOS DADOS
    // ============================================================
    if (dataFile) {
        dataFile.addEventListener('change', async (e) => {
            const file = e.target.files[0];
            if (!file) return;

            const formData = new FormData();
            formData.append('data', file);

            try {
                addLog(`📊 Carregando dados: ${file.name} (${formatBytes(file.size)})`);
                
                const response = await fetch('/upload_data', {
                    method: 'POST',
                    body: formData
                });
                
                const result = await response.json();
                
                if (result.success) {
                    appState.dataLoaded = true;
                    appState.dataPath = result.path;
                    appState.dataFile = result.filename;
                    checkTrainingReady();
                    addLog(`✅ ✓ Dados carregados: ${result.samples} amostras (${result.filename})`);
                } else {
                    throw new Error(result.error || 'Erro no upload dos dados');
                }
                
            } catch (error) {
                addLog(`❌ Erro: ${error.message}`);
            }
        });
    }

    // ============================================================
    // TREINAMENTO
    // ============================================================
    if (startTraining) {
        startTraining.addEventListener('click', async () => {
            if (!appState.modelLoaded || !appState.dataLoaded) {
                alert('❌ Carregue um modelo e dados primeiro!');
                return;
            }

            try {
                appState.trainingActive = true;
                startTraining.disabled = true;
                startTraining.textContent = 'Treinando...';
                addLog('🚀 Iniciando treinamento...');

                const response = await fetch('/start_training', {
                    method: 'POST',
                    headers: {
                        'Content-Type': 'application/json'
                    },
                    body: JSON.stringify({
                        model_path: appState.modelPath,
                        data_file: appState.dataFile
                    })
                });

                const result = await response.json();
                
                if (result.success) {
                    addLog('✅ ✓ Treinamento iniciado!');
                } else {
                    throw new Error(result.error || 'Erro ao iniciar treinamento');
                }

            } catch (error) {
                addLog(`❌ Erro: ${error.message}`);
                appState.trainingActive = false;
                startTraining.disabled = false;
                startTraining.textContent = 'Iniciar Treinamento';
            }
        });
    }

    // ============================================================
    // SALVAR MODELO
    // ============================================================
    if (saveModel) {
        saveModel.addEventListener('click', async () => {
            const saveModelName = document.getElementById('saveModelName');
            const saveModelFormat = document.getElementById('saveModelFormat');
            
            if (!saveModelName || !saveModelFormat) {
                alert('❌ Campos de salvamento não encontrados!');
                return;
            }

            const modelName = saveModelName.value.trim();
            const modelFormat = saveModelFormat.value;

            if (!modelName) {
                alert('❌ Digite um nome para o modelo!');
                saveModelName.focus();
                return;
            }

            try {
                saveModel.disabled = true;
                saveModel.innerHTML = '<span class="btn-text">💾 Salvando...</span>';
                
                addLog(`💾 Salvando modelo "${modelName}" em formato ${modelFormat.toUpperCase()}...`);
                
                const response = await fetch('/save_model', {
                    method: 'POST',
                    headers: {
                        'Content-Type': 'application/json'
                    },
                    body: JSON.stringify({
                        save_path: modelName,
                        save_format: modelFormat
                    })
                });

                const result = await response.json();
                
                if (result.success) {
                    addLog(`✅ Modelo salvo com sucesso!`);
                    addLog(`📁 Caminho: ${result.path}`);
                    addLog(`📦 Formato: ${result.format.toUpperCase()}`);
                    if (result.size_mb) {
                        addLog(`📊 Tamanho: ${result.size_mb} MB`);
                    }
                    
                    // Limpar campo nome
                    saveModelName.value = '';
                } else {
                    throw new Error(result.error || 'Erro ao salvar modelo');
                }

            } catch (error) {
                addLog(`❌ Erro ao salvar: ${error.message}`);
            } finally {
                saveModel.disabled = false;
                saveModel.innerHTML = '<span class="btn-text">💾 Salvar Modelo</span>';
            }
        });
    }

    // ============================================================
    // CHAT
    // ============================================================
    if (sendMessage && messageInput) {
        sendMessage.addEventListener('click', sendChatMessage);
        messageInput.addEventListener('keypress', (e) => {
            if (e.key === 'Enter' && !e.shiftKey) {
                e.preventDefault();
                sendChatMessage();
            }
        });
    }

    async function sendChatMessage() {
        if (!appState.modelLoaded) {
            alert('❌ Carregue um modelo primeiro!');
            return;
        }

        const message = messageInput.value.trim();
        if (!message) return;

        try {
            // Adicionar mensagem do usuário
            addChatMessage('user', message);
            messageInput.value = '';
            sendMessage.disabled = true;

            // Enviar para o servidor
            const response = await fetch('/chat', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify({
                    message: message,
                    model_path: appState.modelPath
                })
            });

            const result = await response.json();
            
            if (result.success) {
                addChatMessage('assistant', result.response);
            } else {
                throw new Error(result.error || 'Erro na resposta');
            }

        } catch (error) {
            addChatMessage('system', `❌ Erro: ${error.message}`);
        } finally {
            sendMessage.disabled = false;
        }
    }



    // ============================================================
    // WEBSOCKET EVENTS
    // ============================================================
    socket.on('training_progress', (data) => {
        addLog(`📈 Progresso: ${data.message}`);
        if (data.progress) {
            updateProgress(data.progress);
        }
    });

    socket.on('training_complete', (data) => {
        addLog('🎉 Treinamento concluído!');
        appState.trainingActive = false;
        if (startTraining) {
            startTraining.disabled = false;
            startTraining.textContent = 'Iniciar Treinamento';
        }
    });

    socket.on('training_error', (data) => {
        addLog(`❌ Erro no treinamento: ${data.error}`);
        appState.trainingActive = false;
        if (startTraining) {
            startTraining.disabled = false;
            startTraining.textContent = 'Iniciar Treinamento';
        }
    });

    socket.on('model_created', (data) => {
        addLog('🎉 Modelo criado com sucesso!');
        if (data.path) {
            appState.modelLoaded = true;
            appState.modelPath = data.path;
            updateStatus('Modelo criado', true);
            enableChat();
        }
        const createBtn = document.getElementById('createModel');
        if (createBtn) {
            createBtn.classList.remove('loading');
            createBtn.disabled = false;
        }
    });

    socket.on('error', (data) => {
        addLog(`❌ Erro: ${data.message}`);
        const createBtn = document.getElementById('createModel');
        if (createBtn) {
            createBtn.classList.remove('loading');
            createBtn.disabled = false;
        }
    });

    // ============================================================
    // FUNÇÕES AUXILIARES
    // ============================================================

    function updateStatus(text, active) {
        if (modelStatus) {
            const statusSpan = modelStatus.querySelector('span:last-child');
            if (statusSpan) {
                statusSpan.textContent = text;
            }
            modelStatus.className = active ? 'status-indicator active' : 'status-indicator';
        }
    }

    function updateProgress(percent) {
        const progressBar = document.getElementById('progress');
        if (progressBar) {
            progressBar.style.width = `${percent}%`;
        }
    }

    function enableChat() {
        if (messageInput) messageInput.disabled = false;
        if (sendMessage) sendMessage.disabled = false;
        if (chatMessages) {
            chatMessages.innerHTML = '<div class="message system"><p>✅ ✓ Modelo carregado! Você pode conversar agora.</p></div>';
        }
    }

    function checkTrainingReady() {
        if (appState.modelLoaded && appState.dataLoaded && startTraining) {
            startTraining.disabled = false;
            addLog('✅ ✓ Pronto para treinar!');
        }
    }

    function formatBytes(bytes) {
        if (bytes === 0) return '0 Bytes';
        const k = 1024;
        const sizes = ['Bytes', 'KB', 'MB', 'GB'];
        const i = Math.floor(Math.log(bytes) / Math.log(k));
        return Math.round(bytes / Math.pow(k, i) * 100) / 100 + ' ' + sizes[i];
    }

    function addChatMessage(role, content) {
        if (!chatMessages) return;
        
        const messageDiv = document.createElement('div');
        messageDiv.className = `message ${role}`;
        
        const contentP = document.createElement('p');
        contentP.textContent = content;
        messageDiv.appendChild(contentP);
        
        chatMessages.appendChild(messageDiv);
        chatMessages.scrollTop = chatMessages.scrollHeight;
    }

    // ============================================================
    // DRAG AND DROP
    // ============================================================
    ['modelUpload', 'dataUpload'].forEach(id => {
        const zone = document.getElementById(id);
        const input = id === 'modelUpload' ? modelFile : dataFile;

        if (zone && input) {
            zone.addEventListener('dragover', (e) => {
                e.preventDefault();
                zone.style.borderColor = '#6366F1';
            });

            zone.addEventListener('dragleave', () => {
                zone.style.borderColor = '#e5e7eb';
            });

            zone.addEventListener('drop', (e) => {
                e.preventDefault();
                zone.style.borderColor = '#e5e7eb';
                const files = e.dataTransfer.files;
                if (files.length) {
                    input.files = files;
                    input.dispatchEvent(new Event('change'));
                }
            });
        }
    });

    // ============================================================
    // WEB SCRAPING
    // ============================================================
    const startScrapingBtn = document.getElementById('startScraping');
    const searchQuery = document.getElementById('scrapingQuery');
    const numResults = document.getElementById('numResults');
    const scrapingStatus = document.getElementById('scrapingStatus');
    
    if (startScrapingBtn && searchQuery && numResults) {
        console.log('🔧 DEBUG: Elementos de web scraping encontrados');
        
        startScrapingBtn.addEventListener('click', async () => {
            console.log('🔧 DEBUG: Botão de web scraping clicado');
            
            const query = searchQuery.value.trim();
            const results = parseInt(numResults.value) || 10;
            
            if (!query) {
                alert('❌ Por favor, insira uma query de busca!');
                return;
            }
            
            try {
                // Desabilitar botão e mostrar status
                startScrapingBtn.disabled = true;
                startScrapingBtn.classList.add('loading');
                scrapingStatus.style.display = 'block';
                scrapingStatus.innerHTML = '🔍 Iniciando busca na web...';
                scrapingStatus.style.backgroundColor = '#dbeafe';
                scrapingStatus.style.color = '#1e40af';
                
                addLog(`🔍 Iniciando web scraping: "${query}" (${results} resultados)`);
                
                const response = await fetch('/start_scraping', {
                    method: 'POST',
                    headers: {
                        'Content-Type': 'application/json'
                    },
                    body: JSON.stringify({
                        query: query,
                        num_results: results
                    })
                });
                
                const result = await response.json();
                
                if (result.success) {
                    scrapingStatus.innerHTML = '✅ Busca iniciada com sucesso! Aguarde...';
                    scrapingStatus.style.backgroundColor = '#dcfce7';
                    scrapingStatus.style.color = '#166534';
                    addLog('✅ Web scraping iniciado com sucesso');
                } else {
                    throw new Error(result.error || 'Erro desconhecido');
                }
                
            } catch (error) {
                console.error('Erro no web scraping:', error);
                scrapingStatus.innerHTML = `❌ Erro: ${error.message}`;
                scrapingStatus.style.backgroundColor = '#fef2f2';
                scrapingStatus.style.color = '#dc2626';
                addLog(`❌ Erro no web scraping: ${error.message}`);
            } finally {
                // Reabilitar botão após 3 segundos
                setTimeout(() => {
                    startScrapingBtn.disabled = false;
                    startScrapingBtn.classList.remove('loading');
                }, 3000);
            }
        });
    }
    
    // Socket events para web scraping
    socket.on('scraping_progress', (data) => {
        console.log('📡 Progresso do scraping:', data);
        if (scrapingStatus) {
            scrapingStatus.innerHTML = `🔍 ${data.message}`;
            scrapingStatus.style.backgroundColor = '#dbeafe';
            scrapingStatus.style.color = '#1e40af';
        }
        addLog(`🔍 ${data.message}`);
    });
    
    socket.on('scraping_complete', (data) => {
        console.log('📡 Scraping completo:', data);
        if (scrapingStatus) {
            scrapingStatus.innerHTML = `✅ Concluído! ${data.total_results} resultados processados. Arquivo: ${data.filename}`;
            scrapingStatus.style.backgroundColor = '#dcfce7';
            scrapingStatus.style.color = '#166534';
        }
        addLog(`✅ Web scraping concluído: ${data.total_results} resultados salvos em ${data.filename}`);
    });
    
    socket.on('scraping_error', (data) => {
        console.log('📡 Erro no scraping:', data);
        if (scrapingStatus) {
            scrapingStatus.innerHTML = `❌ Erro: ${data.error}`;
            scrapingStatus.style.backgroundColor = '#fef2f2';
            scrapingStatus.style.color = '#dc2626';
        }
        addLog(`❌ Erro no web scraping: ${data.error}`);
    })
// Listener para modelo carregado - CORRIGIDO
socket.on('model_loaded', function(data) {
    console.log('✅ Modelo carregado via SocketIO:', data); const mi = document.getElementById('messageInput'); const sm = document.getElementById('sendMessage'); if(mi) { mi.disabled = false; mi.placeholder = 'Digite sua mensagem...'; } if(sm) sm.disabled = false;
    
    // Atualizar estado da aplicação
    appState.modelLoaded = true;
    if (data.filename) {
        addLog(`✅ Modelo ${data.filename} carregado automaticamente!`);
    }
    
    // Atualizar status visual
    updateStatus('Modelo carregado', true);
    
    // Habilitar chat AUTOMATICAMENTE (IDs corretos)
    const chatInput = document.getElementById('messageInput');
    const chatButton = document.getElementById('sendMessage');
    
    if (chatInput) {
        chatInput.disabled = false;
        chatInput.placeholder = 'Digite sua mensagem...';
        console.log('✓ Input habilitado:', chatInput.id);
    } else {
        console.error('✗ Input não encontrado!');
    }
    
    if (chatButton) {
        chatButton.disabled = false;
        console.log('✓ Botão habilitado:', chatButton.id);
    } else {
        console.error('✗ Botão não encontrado!');
    }
    
    // Adicionar mensagem no chat
    const chatMessages = document.getElementById('chatMessages');
    if (chatMessages) {
        chatMessages.innerHTML = '<div class="message system"><p>✅ Modelo carregado! Você pode conversar agora.</p></div>';
    }
    
    console.log('🎉 Chat habilitado automaticamente - SEM F5!');
});

;

    // ============================================================
    // INICIALIZAÇÃO
    // ============================================================
    window.addEventListener('load', async () => {
        try {
            const response = await fetch('/model_status');
            const status = await response.json();
            
            if (status.loaded) {
                appState.modelLoaded = true;
                appState.modelPath = status.path;
                const quantModelPath = document.getElementById('quantModelPath');
                if (quantModelPath) {
                    quantModelPath.value = status.path;
                }
                const fileName = status.path.split(/[/\\]/).pop().replace('.gguf', '');
                const quantOutputPath = document.getElementById('quantOutputPath');
                if (quantOutputPath) {
                    quantOutputPath.value = `modelos/${fileName}_q4_k_m.gguf`;
                }
                updateStatus('Modelo carregado', true);
                enableChat();
                addLog('✅ ✓ Modelo já estava carregado');
            }
        } catch (error) {
            console.error('Erro ao verificar status:', error);
        }
        
        addLog('✅ Sistema pronto');
    });


});