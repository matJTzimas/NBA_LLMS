import constant as const
from logger import logging
from exception import NbaException
import sys
import os
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from utils import get_client, get_embeddings_client

load_dotenv(override=True)

class Config:
    def __init__(self):
        self.db_folder_path = const.DB_FOLDER_PATH
        self.nba_api_folder_path = const.NBA_API_FOLDER_PATH


        self.doc_summary_model = const.DOC_SUMMARY_MODEL
        self.embedding_model = const.EMBEDDING_MODEL
        self.code_model = const.CODE_MODEL
        self.chat_model = const.CHAT_MODEL

        self.summary_system_prompt = const.SUMMARY_SYSTEM_PROMPT
        self.code_system_prompt = const.CODE_SYSTEM_PROMPT
        self.chat_system_prompt = const.CHAT_SYSTEM_PROMPT

        self.summary_client = get_client(self.doc_summary_model)
        self.code_client = get_client(self.code_model)
        self.chat_client = get_client(self.chat_model)
        self.embeddings_client = get_embeddings_client(self.embedding_model)





    