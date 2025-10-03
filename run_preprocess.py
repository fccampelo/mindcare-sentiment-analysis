#!/usr/bin/env python3
"""
Script de exemplo para executar o pré-processamento de dados.
"""

import subprocess
import sys
from pathlib import Path

def main():
    """Executa o pré-processamento com configurações padrão."""
    
    input_file = "data_base.csv"
    output_dir = "data/cleaned"
    
    if not Path(input_file).exists():
        print(f"❌ Arquivo não encontrado: {input_file}")
        print("Certifique-se de que o arquivo data_base.csv está no diretório atual.")
        return 1
    
    cmd = [
        sys.executable, "preprocess.py",
        "--input", input_file,
        "--outdir", output_dir,
        "--test-size", "0.2",
        "--seed", "42",
        "--min-text-length", "3",
        "--verbose"
    ]
    
    print("🚀 Iniciando pré-processamento...")
    print(f"📁 Arquivo de entrada: {input_file}")
    print(f"📁 Diretório de saída: {output_dir}")
    print(f"🔧 Comando: {' '.join(cmd)}")
    print("-" * 50)
    
    try:
        result = subprocess.run(cmd, check=True, capture_output=False)
        print("\n✅ Pré-processamento concluído com sucesso!")
        return 0
        
    except subprocess.CalledProcessError as e:
        print(f"\n❌ Erro durante a execução: {e}")
        return 1
    except FileNotFoundError:
        print(f"\n❌ Arquivo preprocess.py não encontrado.")
        print("Certifique-se de estar no diretório correto.")
        return 1

if __name__ == "__main__":
    exit(main())
