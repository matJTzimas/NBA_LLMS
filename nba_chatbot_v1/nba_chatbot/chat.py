import sys
import os
import json
import pandas as pd

from config import Config
from exception import NbaException
from logger import logging
from utils import exec_code
from vectorstore import VectorStore
from langchain_core.documents import Document
from langchain_openai import ChatOpenAI
from langchain_chroma import Chroma
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_huggingface import HuggingFaceEmbeddings



class nbachatbot:
    def __init__(self):
        self.config = Config()
        logging.info("Configuration and clients initialized with configuration.")
        self.vectorstore = VectorStore(self.config)
        self.retriever = self.vectorstore.load_retriever()

    def code_for_stats(self, question: str):
        """
        Retrieves relevant docs, builds the context, and asks the code model
        to generate Python code for answering the question.

        Returns:
            code_str: the generated Python code as a string
            docs: list of Documents used as context (for later display)
        """
        docs = self.retriever.invoke(question)
        docs = self.filter_and_rank_docs(docs)
        context = ""

        for doc in docs:
            file_path = doc.metadata.get("file_path", "")
            file_name = os.path.basename(file_path) if file_path else "unknown"
            file_path = file_path.replace("NBA_LLMS", "app")
            # Read file content for context (as you already did)
            try:
                with open(file_path, 'r', encoding='utf-8', errors='ignore') as file:
                    file_content = file.read()
            except Exception as e:
                logging.error(f"Error reading file {file_path}: {e}")
                file_content = ""

            context += f"File Path: {file_name}\nContent:\n{file_content}\n\n"

        system_prompt = self.config.code_system_prompt.format(context=context)
        response = self.config.code_client.invoke(
            [SystemMessage(content=system_prompt),
             HumanMessage(content=question)]
        )

        # Return both generated code and docs
        return response.content, docs

    def filter_and_rank_docs(self, docs, py_limit=4, md_limit=2):
        py_docs = []
        md_docs = []
        
        # Separate docs by extension
        for d in docs:
            if d.metadata.get("file_type", "").endswith(".py"):
                py_docs.append(d)
            elif d.metadata.get("file_type", "").endswith(".md"):
                md_docs.append(d)

        # Sort by retriever score (if available)
        # Many retrievers store score inside metadata or attribute ".score"
        py_docs = sorted(py_docs, key=lambda d: d.metadata.get("score", 0), reverse=True)
        md_docs = sorted(md_docs, key=lambda d: d.metadata.get("score", 0), reverse=True)
        # Take top-N from each
        return py_docs[:py_limit] + md_docs[:md_limit]

    def answer_question(self, question: str):
        """
        High-level pipeline:
        1. Get code + docs from code_for_stats
        2. Execute the code
        3. Feed the result to the chat model to get a natural-language answer

        Returns:
            answer: str (LLM explanation)
            result: any (raw exec_code result)
            docs: list[Document] used as context (for UI display)
        """
        code_response, docs = self.code_for_stats(question)

        # Exec generated code
        result = exec_code(code_response)
        logging.info(f"Executed code result: {result}")
        # Use result as data for the chat model
        system_prompt = self.config.chat_system_prompt.format(data=result)
        response = self.config.chat_client.invoke(
            [SystemMessage(content=system_prompt),
             HumanMessage(content=question)]
        )

        answer = response.content
        return answer, result, docs


if __name__ == "__main__":
    bot = nbachatbot()
    question = "Which NBA player had the highest points per game in the 2022-2023 season?"
    answer, result, docs = bot.answer_question(question)
    print("Answer:", answer)
    print("Result:", result)
    print("Docs used:")
    for doc in docs:
        print(doc.metadata.get("file_path", "No path"))


