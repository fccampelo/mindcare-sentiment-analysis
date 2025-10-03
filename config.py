"""
Configurações para o pré-processamento de dados de análise de sentimento.
"""
TEXT_CONFIG = {
    "min_text_length": 3,
    "remove_stopwords": True,
    "normalize_unicode": True,
    "remove_urls": True,
    "remove_mentions": True,
    "remove_hashtags": False,
    "remove_emojis": True,
    "remove_rt": True,
    "remove_punctuation": True,
    "collapse_whitespace": True
}

SPLIT_CONFIG = {
    "test_size": 0.2,
    "random_state": 42,
    "stratify": True
}

FILE_CONFIG = {
    "output_dir": "data/cleaned",
    "cleaned_filename": "cleaned_data.csv",
    "train_filename": "train.csv",
    "test_filename": "test.csv",
    "report_filename": "preprocess_report.json"
}

LOGGING_CONFIG = {
    "level": "INFO",
    "format": "%(asctime)s - %(levelname)s - %(message)s",
    "log_file": "preprocess.log"
}

ADDITIONAL_STOPWORDS = {
    "en": {"rt", "via", "amp", "http", "https", "www", "com", "org", "net"},
    "pt": {"rt", "via", "amp", "http", "https", "www", "com", "br", "org"}
}
