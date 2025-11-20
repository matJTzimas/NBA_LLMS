from constant import BASE_URLS, OLLAMA_MODELS
import os
from logger import logging
from exception import NbaException
import sys
from langchain_openai import ChatOpenAI
from langchain_openai.embeddings import OpenAIEmbeddings
from langchain_huggingface.embeddings import HuggingFaceEmbeddings
from dotenv import load_dotenv
load_dotenv(override=True)


def is_ollama_model(model_name: str) -> bool:
    model_name = model_name.lower()
    return any(model_name.startswith(p) for p in OLLAMA_MODELS)

def get_base_prefix_url_for_model(model_name: str) -> str:
    model = model_name.lower()

    for prefix, url in BASE_URLS.items():
        if prefix != "ollama-" and model.startswith(prefix):
            return prefix, url

    if is_ollama_model(model):
        return "ollama", BASE_URLS["ollama"]

    # default fallback: Ollama
    return None, BASE_URLS["ollama"]

def get_client( model):
    try:
        provider_prefix, provider_url = get_base_prefix_url_for_model(model)
        api_key = os.getenv(f"{provider_prefix.upper()}_API_KEY", None)

        if not api_key:
            client = ChatOpenAI(
                model_name="llama3.2",
                openai_api_key=api_key,
                openai_api_base=provider_url,
                temperature=0
            )
            logging.info(f"No API key found for {provider_prefix}, using default client settings.")
            return client

        client = ChatOpenAI(
            model_name=model,
            openai_api_key=api_key,
            openai_api_base=provider_url,
            temperature=0.2
        )
        return client
    except Exception as e:
        logging.error(f"Error initializing summary client: {e}")
        raise NbaException(e, sys)

def get_embeddings_client(model):
    try:
        api_key = os.getenv("GPT_API_KEY", None)

        if not api_key:
            embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
            logging.info(f"No API key found for OPENAI, using hugging face embeddings.")
            return embeddings

        embeddings = OpenAIEmbeddings(
            model="text-embedding-3-large",
            openai_api_key=api_key
        )
        return embeddings

    except Exception as e:
        logging.error(f"Error initializing embeddings client: {e}")
        raise NbaException(e, sys)


def exec_code(code_str: str):
    import io
    import sys
    import json

    # Namespace where the executed code will store variables
    global_ns = {}

    # Capture print output
    buffer = io.StringIO()
    sys_stdout_backup = sys.stdout
    sys.stdout = buffer

    try:
        exec(code_str, global_ns)
    finally:
        sys.stdout = sys_stdout_backup

    # 1) Prefer a variable called `result` if it exists
    if "result" in global_ns:
        return global_ns["result"]

    # 2) Otherwise, fall back to whatever was printed
    output = buffer.getvalue().strip()
    if not output:
        return None  # nothing printed, nothing to show

    # 3) Try to interpret the *last non-empty line* as JSON
    last_non_empty = None
    for line in reversed(output.splitlines()):
        line = line.strip()
        if line:
            last_non_empty = line
            break

    if last_non_empty:
        try:
            return json.loads(last_non_empty)
        except json.JSONDecodeError:
            pass  # not JSON, just return the raw text

    return output

def ensure_unique_db_folder(db_folder_path: str) -> str:
    # ensure we don't overwrite an existing DB folder — append an increasing numeric suffix if needed
    base_path = os.path.normpath(db_folder_path)
    if os.path.exists(base_path):
        i = 1
        while True:
            candidate = f"{base_path}_{i}"
            if not os.path.exists(candidate):
                new_path = candidate
                break
            i += 1
    else:
        new_path = base_path
    
    return new_path
