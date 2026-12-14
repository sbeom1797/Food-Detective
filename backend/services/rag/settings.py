import json
from functools import lru_cache
from backend.core.config import PROJECT_ROOT, RAG_CONFIG_PATH

@lru_cache(maxsize=1)
def load_config():
    return json.loads(RAG_CONFIG_PATH.read_text(encoding="utf-8-sig"))

@lru_cache(maxsize=1)
def load_runtime_settings():
    path = RAG_CONFIG_PATH.with_name("rag_runtime_settings.json")
    return json.loads(path.read_text(encoding="utf-8-sig"))
