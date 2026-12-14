from functools import lru_cache
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from backend.core.config import GEMINI_API_KEY, GEMINI_MODEL
from .settings import load_config, load_runtime_settings

@lru_cache(maxsize=1)
def get_prompt():
    settings = load_runtime_settings()
    prompt = ChatPromptTemplate.from_messages([
        (item['role'], item['template']) for item in settings['prompt_messages']
    ])
    return prompt.partial(**settings['prompt_partials'])

@lru_cache(maxsize=1)
def get_generation_chain():
    if not GEMINI_API_KEY:
        raise ValueError('GEMINI_API_KEY is missing')
    cfg = load_config()['llm']
    if GEMINI_MODEL != cfg['model']:
        raise ValueError('Gemini model differs from evaluated configuration')
    llm = ChatGoogleGenerativeAI(model=GEMINI_MODEL, api_key=GEMINI_API_KEY,
        vertexai=False, max_tokens=cfg['max_output_tokens'], timeout=cfg['timeout_seconds'], max_retries=cfg['max_retries'])
    return get_prompt() | llm
