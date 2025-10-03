import json
import logging
import pandas as pd
from pathlib import Path
from typing import Dict, Any

logger = logging.getLogger(__name__)


def generate_report(df: pd.DataFrame, train_df: pd.DataFrame, test_df: pd.DataFrame, 
                   before: int, after: int, args) -> Dict[str, Any]:
    removed = before - after
    
    report = {
        "input_rows": before,
        "cleaned_rows": after,
        "removed_rows": removed,
        "classes": df["label"].value_counts().to_dict(),
        "train_rows": len(train_df),
        "test_rows": len(test_df),
        "test_size": args.test_size,
        "seed": args.seed,
        "stopwords_removed": not args.no_stopwords,
        "min_text_length": args.min_text_length
    }
    
    return report


def save_report(report: Dict[str, Any], outdir: Path) -> str:
    report_path = outdir / "preprocess_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info(f"Relatório salvo: {report_path}")
    return str(report_path)


def print_summary(report: Dict[str, Any], cleaned_path: str, train_path: str, test_path: str, report_path: str):
    after = report["cleaned_rows"]
    before = report["input_rows"]
    
    logger.info("✅ Pré-processamento concluído com sucesso!")
    logger.info(f"→ Dados processados: {after} linhas (de {before})")
    logger.info(f"→ Arquivos gerados: {cleaned_path}, {train_path}, {test_path}")
    logger.info(f"→ Distribuição de classes: {report['classes']}")
    
    print("\n" + "="*50)
    print("✅ PRÉ-PROCESSAMENTO CONCLUÍDO")
    print("="*50)
    print(f"📊 Dados processados: {after:,} linhas (de {before:,})")
    print(f"📁 Arquivos gerados:")
    print(f"   • {cleaned_path}")
    print(f"   • {train_path}")
    print(f"   • {test_path}")
    print(f"   • {report_path}")
    print(f"📈 Distribuição de classes: {report['classes']}")
    print("="*50)
