import pandas as pd
from typing import List, Tuple


def validate_dataframe(df: pd.DataFrame) -> Tuple[bool, List[str]]:
    errors = []
    
    required_cols = ["post_text", "label"]
    for col in required_cols:
        if col not in df.columns:
            errors.append(f"Coluna obrigatória ausente: {col}")
    
    if errors:
        return False, errors
    
    if df.empty:
        errors.append("DataFrame está vazio")
        return False, errors
    
    if not df["post_text"].dtype == "object":
        errors.append("Coluna 'post_text' deve ser do tipo string")
    
    if not pd.api.types.is_numeric_dtype(df["label"]):
        errors.append("Coluna 'label' deve ser numérica")
    
    null_counts = df[required_cols].isnull().sum()
    for col, count in null_counts.items():
        if count > 0:
            errors.append(f"Coluna '{col}' possui {count} valores nulos")
    
    return len(errors) == 0, errors


def validate_arguments(args) -> None:
    if not (0.0 < args.test_size < 1.0):
        raise ValueError("test-size deve estar entre 0.0 e 1.0")
    
    if not args.input.exists():
        raise FileNotFoundError(f"Arquivo não encontrado: {args.input}")
