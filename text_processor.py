import re
import unicodedata
from typing import Set

BASIC_STOPWORDS_EN = {
    "a","an","the","and","or","but","if","while","is","am","are","was","were","be","been","being",
    "do","does","did","doing","have","has","had","having","i","you","he","she","it","we","they",
    "my","your","his","her","its","our","their","me","him","them","this","that","these","those",
    "of","to","in","on","for","with","as","at","by","from","up","down","out","over","under","again",
    "further","then","once","here","there","when","where","why","how","all","any","both","each",
    "few","more","most","other","some","such","no","nor","not","only","own","same","so","than",
    "too","very","can","will","just","don","should","now"
}

BASIC_STOPWORDS_PT = {
    "a","o","as","os","um","uma","de","do","da","dos","das","e","ou","mas","se","enquanto","é","sou",
    "somos","são","era","foram","ser","ter","tenho","tem","tinha","em","no","na","nos","nas","para",
    "com","como","por","pelo","pela","pelos","pelas","ao","aos","à","às","meu","minha","meus","minhas",
    "seu","sua","seus","suas","nosso","nossa","nossos","nossas","eu","tu","ele","ela","nós","vós","eles",
    "elas","isso","isto","aquilo","este","esta","estes","estas","aquele","aquela","aqueles","aquelas",
    "que","quem","qual","quais","quando","onde","porque","porquê","muito","muita","muitos","muitas",
    "pouco","pouca","poucos","poucas","mais","menos","também","não","sim","já","ainda","só","apenas"
}

STOPWORDS = BASIC_STOPWORDS_EN | BASIC_STOPWORDS_PT

URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
MENTION_RE = re.compile(r"@\w+")
HASHTAG_RE = re.compile(r"#(\w+)")
RT_RE = re.compile(r"\brt\b:? ?", re.IGNORECASE)
EMOJI_RE = re.compile("["
    u"\U0001F600-\U0001F64F"
    u"\U0001F300-\U0001F5FF"
    u"\U0001F680-\U0001F6FF"
    u"\U0001F1E0-\U0001F1FF"
    u"\U00002700-\U000027BF"
    u"\U000024C2-\U0001F251"
    "]+", flags=re.UNICODE)
NONALNUM_RE = re.compile(r"[^a-z0-9\s]")
WHITESPACE_RE = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    if not isinstance(text, str) or not text.strip():
        return ""
    
    try:
        text = text.lower()
        text = URL_RE.sub(" ", text)
        text = MENTION_RE.sub(" ", text)
        text = RT_RE.sub(" ", text)
        text = EMOJI_RE.sub(" ", text)
        text = HASHTAG_RE.sub(r"\1", text)
        text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
        text = NONALNUM_RE.sub(" ", text)
        text = WHITESPACE_RE.sub(" ", text).strip()
        return text
    except Exception:
        return ""


def remove_stopwords(text: str) -> str:
    if not text.strip():
        return ""
    
    tokens = [t for t in text.split() if t not in STOPWORDS and len(t) > 2]
    return " ".join(tokens)


def process_text_batch(texts, remove_stopwords_flag: bool = True):
    processed = texts.apply(normalize_text)
    
    if remove_stopwords_flag:
        processed = processed.apply(remove_stopwords)
    
    return processed
