import argparse
import logging
from pathlib import Path

import pandas as pd

from text_processor import process_text_batch
from data_validator import validate_dataframe, validate_arguments
from data_splitter import split_data, save_splits
from report_generator import generate_report, save_report, print_summary

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('preprocess.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(
        description="Pré-processamento de dados para análise de sentimento",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--input", required=True, help="Caminho para o CSV bruto")
    parser.add_argument("--outdir", default="data/cleaned", help="Diretório de saída")
    parser.add_argument("--test-size", type=float, default=0.2, 
                       help="Proporção do conjunto de teste (0.0-1.0)")
    parser.add_argument("--seed", type=int, default=42, help="Seed aleatória")
    parser.add_argument("--no-stopwords", action="store_true", 
                       help="Não remover stopwords")
    parser.add_argument("--min-text-length", type=int, default=3,
                       help="Comprimento mínimo do texto após limpeza")
    parser.add_argument("--verbose", "-v", action="store_true",
                       help="Modo verboso")
    
    args = parser.parse_args()
    args.input = Path(args.input)
    
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    
    logger.info("Iniciando pré-processamento de dados")
    logger.info(f"Arquivo de entrada: {args.input}")
    logger.info(f"Diretório de saída: {args.outdir}")
    
    try:
        validate_arguments(args)
        
        outdir = Path(args.outdir)
        outdir.mkdir(parents=True, exist_ok=True)
        logger.info(f"Diretório de saída criado: {outdir}")
        
        logger.info("Carregando dados...")
        df = pd.read_csv(args.input)
        logger.info(f"Dados carregados: {len(df)} linhas, {len(df.columns)} colunas")
        
        is_valid, errors = validate_dataframe(df)
        if not is_valid:
            error_msg = "Erros de validação encontrados:\n" + "\n".join(f"- {e}" for e in errors)
            logger.error(error_msg)
            raise ValueError(error_msg)
        
        logger.info("Dados validados com sucesso")
        
        logger.info("Iniciando limpeza de texto...")
        df = df.copy()
        
        df["post_text_clean"] = process_text_batch(
            df["post_text"], 
            remove_stopwords_flag=not args.no_stopwords
        )
        logger.info("Processamento de texto concluído")
        
        before = len(df)
        df = df[df["post_text_clean"].str.len() >= args.min_text_length]
        df = df.drop_duplicates(subset=["post_text_clean", "label"])
        after = len(df)
        
        removed = before - after
        logger.info(f"Removidas {removed} linhas (vazias/duplicadas)")
        logger.info(f"Dados finais: {after} linhas")
        
        if after == 0:
            raise ValueError("Nenhum dado válido restou após a limpeza")
        
        cleaned_path = outdir / "cleaned_data.csv"
        df.to_csv(cleaned_path, index=False)
        logger.info(f"Base limpa salva: {cleaned_path}")
        
        train_df, test_df = split_data(df, args.test_size, args.seed)
        train_path, test_path = save_splits(train_df, test_df, outdir)
        
        report = generate_report(df, train_df, test_df, before, after, args)
        report_path = save_report(report, outdir)
        
        print_summary(report, str(cleaned_path), train_path, test_path, report_path)
        
    except Exception as e:
        logger.error(f"Erro durante o pré-processamento: {e}")
        print(f"\n❌ ERRO: {e}")
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())