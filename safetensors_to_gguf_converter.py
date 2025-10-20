#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Conversor SafeTensors para GGUF
Sistema profissional para conversão de modelos
"""

import os
import sys
import json
import logging
import subprocess
import tempfile
import shutil
from pathlib import Path
from typing import Dict, Any, Optional, List
import torch
from transformers import AutoTokenizer, AutoConfig
from safetensors import safe_open
import gguf

logger = logging.getLogger(__name__)

class SafeTensorsToGGUFConverter:
    """Conversor profissional SafeTensors → GGUF"""
    
    def __init__(self):
        self.supported_architectures = [
            "llama", "mistral", "qwen", "phi", "gemma", 
            "usbabc", "gpt2", "gpt_neox", "falcon"
        ]
        
        # Mapeamento de tipos de quantização
        self.quant_types = {
            "F32": gguf.GGMLQuantizationType.F32,
            "F16": gguf.GGMLQuantizationType.F16,
            "Q4_0": gguf.GGMLQuantizationType.Q4_0,
            "Q4_1": gguf.GGMLQuantizationType.Q4_1,
            "Q5_0": gguf.GGMLQuantizationType.Q5_0,
            "Q5_1": gguf.GGMLQuantizationType.Q5_1,
            "Q8_0": gguf.GGMLQuantizationType.Q8_0,
            "Q2_K": gguf.GGMLQuantizationType.Q2_K,
            "Q3_K": gguf.GGMLQuantizationType.Q3_K,
            "Q4_K": gguf.GGMLQuantizationType.Q4_K,
            "Q5_K": gguf.GGMLQuantizationType.Q5_K,
            "Q6_K": gguf.GGMLQuantizationType.Q6_K,
            "Q8_K": gguf.GGMLQuantizationType.Q8_K,
            "Q4_K_M": gguf.GGMLQuantizationType.Q4_K,
            "Q5_K_M": gguf.GGMLQuantizationType.Q5_K,
        }
    
    def validate_model(self, model_path: str) -> Dict[str, Any]:
        """
        Valida se o modelo pode ser convertido
        
        Args:
            model_path: Caminho do modelo SafeTensors
            
        Returns:
            Dict com informações de validação
        """
        model_path = Path(model_path)
        
        if not model_path.exists():
            return {"valid": False, "error": "Caminho não existe"}
        
        # Verificar se é diretório ou arquivo
        if model_path.is_file():
            if not model_path.suffix == '.safetensors':
                return {"valid": False, "error": "Arquivo deve ser .safetensors"}
            model_dir = model_path.parent
        else:
            model_dir = model_path
            # Procurar arquivos safetensors
            safetensors_files = list(model_dir.glob("*.safetensors"))
            if not safetensors_files:
                return {"valid": False, "error": "Nenhum arquivo .safetensors encontrado"}
        
        # Verificar config.json
        config_path = model_dir / "config.json"
        if not config_path.exists():
            return {"valid": False, "error": "config.json não encontrado"}
        
        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                config = json.load(f)
            
            model_type = config.get('model_type', '').lower()
            architecture = config.get('architectures', [''])[0].lower()
            
            # Verificar se a arquitetura é suportada
            supported = any(arch in model_type or arch in architecture 
                          for arch in self.supported_architectures)
            
            if not supported:
                logger.warning(f"Arquitetura pode não ser suportada: {model_type}/{architecture}")
            
            return {
                "valid": True,
                "model_type": model_type,
                "architecture": architecture,
                "vocab_size": config.get('vocab_size', 0),
                "hidden_size": config.get('hidden_size', 0),
                "num_layers": config.get('num_hidden_layers', 0),
                "supported": supported
            }
            
        except Exception as e:
            return {"valid": False, "error": f"Erro ao ler config: {e}"}
    
    def convert_to_gguf(
        self, 
        model_path: str, 
        output_path: str, 
        quant_type: str = "Q4_K_M",
        progress_callback: Optional[callable] = None
    ) -> Dict[str, Any]:
        """
        Converte modelo SafeTensors para GGUF
        
        Args:
            model_path: Caminho do modelo SafeTensors
            output_path: Caminho de saída GGUF
            quant_type: Tipo de quantização
            progress_callback: Callback para progresso
            
        Returns:
            Dict com resultado da conversão
        """
        try:
            # Validar modelo
            validation = self.validate_model(model_path)
            if not validation["valid"]:
                return {"success": False, "error": validation["error"]}
            
            if progress_callback:
                progress_callback("Validação concluída", 10)
            
            model_path = Path(model_path)
            output_path = Path(output_path)
            
            # Garantir extensão .gguf
            if output_path.suffix != '.gguf':
                output_path = output_path.with_suffix('.gguf')
            
            # Criar diretório de saída
            output_path.parent.mkdir(parents=True, exist_ok=True)
            
            if progress_callback:
                progress_callback("Iniciando conversão...", 20)
            
            # Usar llama.cpp convert.py se disponível
            convert_script = self._find_convert_script()
            if convert_script:
                return self._convert_with_llamacpp(
                    model_path, output_path, quant_type, 
                    convert_script, progress_callback
                )
            else:
                # Conversão manual
                return self._convert_manual(
                    model_path, output_path, quant_type, progress_callback
                )
                
        except Exception as e:
            logger.error(f"Erro na conversão: {e}")
            return {"success": False, "error": str(e)}
    
    def _find_convert_script(self) -> Optional[str]:
        """Procura pelo script convert.py do llama.cpp"""
        possible_paths = [
            "llama.cpp/convert.py",
            "convert.py",
            "/usr/local/bin/convert.py",
            os.path.expanduser("~/llama.cpp/convert.py")
        ]
        
        for path in possible_paths:
            if os.path.exists(path):
                return path
        
        # Tentar encontrar via pip
        try:
            import llama_cpp
            llama_path = Path(llama_cpp.__file__).parent
            convert_path = llama_path / "convert.py"
            if convert_path.exists():
                return str(convert_path)
        except ImportError:
            pass
        
        return None
    
    def _convert_with_llamacpp(
        self, 
        model_path: Path, 
        output_path: Path, 
        quant_type: str,
        convert_script: str,
        progress_callback: Optional[callable] = None
    ) -> Dict[str, Any]:
        """Conversão usando llama.cpp convert.py"""
        try:
            if progress_callback:
                progress_callback("Usando llama.cpp convert.py", 30)
            
            # Primeiro converter para F16
            temp_f16 = output_path.with_suffix('.f16.gguf')
            
            cmd = [
                sys.executable, convert_script,
                str(model_path),
                "--outfile", str(temp_f16),
                "--outtype", "f16"
            ]
            
            logger.info(f"Executando: {' '.join(cmd)}")
            
            process = subprocess.Popen(
                cmd, 
                stdout=subprocess.PIPE, 
                stderr=subprocess.PIPE,
                text=True
            )
            
            stdout, stderr = process.communicate()
            
            if process.returncode != 0:
                logger.error(f"Erro na conversão F16: {stderr}")
                return {"success": False, "error": f"Erro convert.py: {stderr}"}
            
            if progress_callback:
                progress_callback("Conversão F16 concluída", 60)
            
            # Se não é F16, quantizar
            if quant_type != "F16":
                return self._quantize_gguf(temp_f16, output_path, quant_type, progress_callback)
            else:
                # Renomear arquivo F16
                shutil.move(str(temp_f16), str(output_path))
                
                if progress_callback:
                    progress_callback("Conversão concluída", 100)
                
                return {
                    "success": True,
                    "output_path": str(output_path),
                    "size_mb": output_path.stat().st_size / (1024 * 1024)
                }
                
        except Exception as e:
            logger.error(f"Erro na conversão llama.cpp: {e}")
            return {"success": False, "error": str(e)}
    
    def _quantize_gguf(
        self, 
        input_gguf: Path, 
        output_path: Path, 
        quant_type: str,
        progress_callback: Optional[callable] = None
    ) -> Dict[str, Any]:
        """Quantiza arquivo GGUF"""
        try:
            if progress_callback:
                progress_callback(f"Quantizando para {quant_type}", 70)
            
            # Procurar quantize executable
            quantize_exe = self._find_quantize_executable()
            if not quantize_exe:
                return {"success": False, "error": "Executável quantize não encontrado"}
            
            cmd = [
                quantize_exe,
                str(input_gguf),
                str(output_path),
                quant_type.lower()
            ]
            
            logger.info(f"Executando quantização: {' '.join(cmd)}")
            
            process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True
            )
            
            stdout, stderr = process.communicate()
            
            if process.returncode != 0:
                logger.error(f"Erro na quantização: {stderr}")
                return {"success": False, "error": f"Erro quantização: {stderr}"}
            
            # Remover arquivo temporário F16
            if input_gguf.exists():
                input_gguf.unlink()
            
            if progress_callback:
                progress_callback("Quantização concluída", 100)
            
            return {
                "success": True,
                "output_path": str(output_path),
                "size_mb": output_path.stat().st_size / (1024 * 1024),
                "quantization": quant_type
            }
            
        except Exception as e:
            logger.error(f"Erro na quantização: {e}")
            return {"success": False, "error": str(e)}
    
    def _find_quantize_executable(self) -> Optional[str]:
        """Procura pelo executável quantize"""
        possible_names = ["quantize", "quantize.exe", "llama-quantize", "llama-quantize.exe"]
        
        # Procurar no PATH
        for name in possible_names:
            if shutil.which(name):
                return name
        
        # Procurar em locais comuns
        possible_paths = [
            "llama.cpp/quantize",
            "llama.cpp/quantize.exe",
            "/usr/local/bin/quantize",
            os.path.expanduser("~/llama.cpp/quantize")
        ]
        
        for path in possible_paths:
            if os.path.exists(path) and os.access(path, os.X_OK):
                return path
        
        return None
    
    def _convert_manual(
        self, 
        model_path: Path, 
        output_path: Path, 
        quant_type: str,
        progress_callback: Optional[callable] = None
    ) -> Dict[str, Any]:
        """Conversão manual usando gguf-py"""
        try:
            if progress_callback:
                progress_callback("Conversão manual iniciada", 30)
            
            # Carregar configuração
            config_path = model_path / "config.json" if model_path.is_dir() else model_path.parent / "config.json"
            with open(config_path, 'r', encoding='utf-8') as f:
                config = json.load(f)
            
            # Criar writer GGUF
            writer = gguf.GGUFWriter(str(output_path), "llama")
            
            # Adicionar metadados
            writer.add_name(config.get('name', 'converted_model'))
            writer.add_description("Convertido de SafeTensors para GGUF")
            writer.add_architecture()  # Sem parâmetro
            
            if progress_callback:
                progress_callback("Carregando tensores", 50)
            
            # Carregar e converter tensores
            if model_path.is_file():
                safetensors_files = [model_path]
            else:
                safetensors_files = list(model_path.glob("*.safetensors"))
            
            for i, st_file in enumerate(safetensors_files):
                with safe_open(st_file, framework="pt", device="cpu") as f:
                    for key in f.keys():
                        tensor = f.get_tensor(key)
                        
                        # Converter nome do tensor se necessário
                        gguf_key = self._convert_tensor_name(key)
                        
                        # Adicionar tensor
                        writer.add_tensor(gguf_key, tensor.numpy())
                
                if progress_callback:
                    progress = 50 + (i + 1) * 40 // len(safetensors_files)
                    progress_callback(f"Processando arquivo {i+1}/{len(safetensors_files)}", progress)
            
            # Finalizar arquivo
            writer.write_header_to_file()
            writer.write_kv_data_to_file()
            writer.write_tensors_to_file()
            writer.close()
            
            if progress_callback:
                progress_callback("Conversão manual concluída", 100)
            
            return {
                "success": True,
                "output_path": str(output_path),
                "size_mb": output_path.stat().st_size / (1024 * 1024),
                "method": "manual"
            }
            
        except Exception as e:
            logger.error(f"Erro na conversão manual: {e}")
            return {"success": False, "error": str(e)}
    
    def _convert_tensor_name(self, name: str) -> str:
        """Converte nomes de tensores para formato GGUF"""
        # Mapeamentos básicos
        mappings = {
            "model.embed_tokens.weight": "token_embd.weight",
            "model.norm.weight": "output_norm.weight",
            "lm_head.weight": "output.weight",
        }
        
        # Aplicar mapeamentos
        for old, new in mappings.items():
            if name == old:
                return new
        
        # Converter layers
        if "model.layers." in name:
            name = name.replace("model.layers.", "blk.")
            name = name.replace(".self_attn.q_proj.weight", ".attn_q.weight")
            name = name.replace(".self_attn.k_proj.weight", ".attn_k.weight")
            name = name.replace(".self_attn.v_proj.weight", ".attn_v.weight")
            name = name.replace(".self_attn.o_proj.weight", ".attn_output.weight")
            name = name.replace(".mlp.gate_proj.weight", ".ffn_gate.weight")
            name = name.replace(".mlp.up_proj.weight", ".ffn_up.weight")
            name = name.replace(".mlp.down_proj.weight", ".ffn_down.weight")
            name = name.replace(".input_layernorm.weight", ".attn_norm.weight")
            name = name.replace(".post_attention_layernorm.weight", ".ffn_norm.weight")
        
        return name
    
    def estimate_output_size(self, model_path: str, quant_type: str) -> Dict[str, Any]:
        """
        Estima o tamanho do arquivo de saída
        
        Args:
            model_path: Caminho do modelo
            quant_type: Tipo de quantização
            
        Returns:
            Dict com estimativas
        """
        try:
            model_path = Path(model_path)
            
            # Calcular tamanho atual
            if model_path.is_file():
                current_size = model_path.stat().st_size
            else:
                current_size = sum(f.stat().st_size for f in model_path.glob("*.safetensors"))
            
            current_mb = current_size / (1024 * 1024)
            
            # Fatores de compressão aproximados
            compression_factors = {
                "F32": 1.0,
                "F16": 0.5,
                "Q8_0": 0.25,
                "Q5_K_M": 0.15,
                "Q4_K_M": 0.125,
                "Q4_0": 0.125,
                "Q2_K": 0.0625
            }
            
            factor = compression_factors.get(quant_type, 0.125)
            estimated_mb = current_mb * factor
            
            return {
                "current_size_mb": current_mb,
                "estimated_size_mb": estimated_mb,
                "compression_ratio": f"{1/factor:.1f}:1",
                "size_reduction": f"{(1-factor)*100:.1f}%"
            }
            
        except Exception as e:
            return {"error": str(e)}


# Instância global
converter = SafeTensorsToGGUFConverter()


def convert_safetensors_to_gguf(
    model_path: str, 
    output_path: str, 
    quant_type: str = "Q4_K_M",
    progress_callback: Optional[callable] = None
) -> Dict[str, Any]:
    """
    Função principal para conversão
    
    Args:
        model_path: Caminho do modelo SafeTensors
        output_path: Caminho de saída GGUF
        quant_type: Tipo de quantização
        progress_callback: Callback para progresso
        
    Returns:
        Dict com resultado
    """
    return converter.convert_to_gguf(model_path, output_path, quant_type, progress_callback)


if __name__ == "__main__":
    # Teste do conversor
    logging.basicConfig(level=logging.INFO)
    
    print("🔄 Testando Conversor SafeTensors → GGUF")
    
    # Exemplo de uso
    if len(sys.argv) > 1:
        model_path = sys.argv[1]
        output_path = sys.argv[2] if len(sys.argv) > 2 else "converted_model.gguf"
        quant_type = sys.argv[3] if len(sys.argv) > 3 else "Q4_K_M"
        
        def progress(msg, percent):
            print(f"[{percent:3d}%] {msg}")
        
        result = convert_safetensors_to_gguf(model_path, output_path, quant_type, progress)
        
        if result["success"]:
            print(f"✅ Conversão concluída: {result['output_path']}")
            print(f"📦 Tamanho: {result['size_mb']:.1f} MB")
        else:
            print(f"❌ Erro: {result['error']}")
    else:
        print("Uso: python safetensors_to_gguf_converter.py <modelo_safetensors> [saida.gguf] [tipo_quantizacao]")