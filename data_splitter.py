import pandas as pd
from sklearn.model_selection import train_test_split
from typing import Tuple
import logging

logger = logging.getLogger(__name__)


def split_data(df: pd.DataFrame, test_size: float, random_state: int) -> Tuple[pd.DataFrame, pd.DataFrame]:
    logger.info("Dividindo dados em treino/teste...")
    
    try:
        train_df, test_df = train_test_split(
            df,
            test_size=test_size,
            random_state=random_state,
            stratify=df["label"]
        )
    except ValueError as e:
        logger.warning(f"Erro na divisão estratificada: {e}")
        logger.info("Tentando divisão sem estratificação...")
        train_df, test_df = train_test_split(
            df,
            test_size=test_size,
            random_state=random_state
        )
    
    return train_df, test_df


def save_splits(train_df: pd.DataFrame, test_df: pd.DataFrame, outdir) -> Tuple[str, str]:
    train_path = outdir / "train.csv"
    test_path = outdir / "test.csv"
    
    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)
    
    logger.info(f"Divisões salvas: {train_path}, {test_path}")
    
    return str(train_path), str(test_path)
