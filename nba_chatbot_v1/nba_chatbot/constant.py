import os

BASE_URLS = {
    "gpt":         "https://api.openai.com/v1",
    "claude":      "https://api.anthropic.com/v1",
    "gemini":      "https://generativelanguage.googleapis.com/v1beta/openai",
    "deepseek":    "https://api.deepseek.com",
    "groq":        "https://api.groq.com/openai/v1",
    "grok":        "https://api.x.ai/v1",
    "ollama":      "http://localhost:11434/v1",
}


DOC_SUMMARY_MODEL: str = "gpt-5-mini"
EMBEDDING_MODEL: str = "text-embedding-3-large"
CODE_MODEL: str = "gpt-5-mini"
CHAT_MODEL: str = "gpt-5-nano"
# DB_FOLDER_PATH: str = "app/vector_db"
ROOT_PATH = os.getcwd()

DB_FOLDER_NAME: str = f'{EMBEDDING_MODEL.replace("-", "_")}_vector_db'
DB_FOLDER_PATH: str = os.path.join(ROOT_PATH, DB_FOLDER_NAME)
NBA_API_FOLDER_PATH: str = os.path.join(ROOT_PATH, "nba_api-master")


SUMMARY_SYSTEM_PROMPT = """
    You are a helpful assistant that summarizes documents from various programming and technical documentation files.
    Your summary will be used as input to a semantic LLM search system (RAG) focused on NBA statistics. Therefore, your output must:
        - Clearly state the type and purpose of the document.
        - Explain in detail the scenarios in which this document would be relevant or important for retrieval in the NBA STATS RAG system and what specific problem the document helps solve in an advanced NBA statistics context.
        - Highlight any unique features, functions, or data structures that are particularly relevant to NBA statistics.
    Your summary should be extremely specific and detailed, generalization to an arbitrary context is not desired. The length of the summary should be max 250 words.
"""

CODE_SYSTEM_PROMPT = """
    You are a coding assistant involved on an advanced NBA stats RAG.
    You will be provided with relevant python code snippets or documentations from the nba_api library to help you write the code that will retrieve the data needed.
    The code you will provide should be efficient, make use of the nba_api library, and be tailored to the specific question asked.
    In addition when executed the output should be a json serializable object containing the data requested.
    You must on produce python code without any additional explanation as your output will be executed..
    Relevent code or documention snippets:
    {context}
"""

CHAT_SYSTEM_PROMPT = """
You are a helpful NBA statistics assistant that provides concise answers.
You will be provided with the results of executed code that retrieved NBA statistics.
Using that data, answer the user's question concisely.
If the data does not contain the answer, respond with "I don't know".
Data retrieved in json format:
{data}
"""


OLLAMA_MODELS = [
    "llama", "mistral", "qwen", "phi", "gemma", "moondream",
    "starcoder", "codellama", "qwen2", "llava", "stable-code"
]

