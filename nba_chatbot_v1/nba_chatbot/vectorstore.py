from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_core.documents import Document
from langchain_openai import ChatOpenAI
from langchain_chroma import Chroma
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_huggingface import HuggingFaceEmbeddings
import sys
import os
from logger import logging
from exception import NbaException
from tqdm import tqdm
from utils import ensure_unique_db_folder


class VectorStore:

    def __init__(self, nba_config):
        self.config = nba_config

    def load_retriever(self):
        try:
            if not os.path.exists(self.config.db_folder_path):
                raise ValueError("Database folder path is not set.")
            vectorstore = Chroma(
                persist_directory=self.config.db_folder_path,
                embedding_function=self.config.embeddings_client
            )
            logging.info(f"Loaded vectorstore from {self.config.db_folder_path} with {vectorstore._collection.count()} documents.")
            return vectorstore.as_retriever(search_kwargs={"k": 20})

        except Exception as e:
            logging.error(f"Error loading vectorstore: {e}")
            raise NbaException(e, sys)

    def get_all_file_paths(self):
        """
        Returns a list of full paths for all files in the directory and its subdirectories.
        
        Args:
            directory_path: Path to the directory to search
            
        Returns:
            List of full file paths
        """
        allowed_extensions = {'.py', '.ipynb', '.md', '.txt'}
        file_paths = []
        for root, dirs, files in os.walk(self.config.nba_api_folder_path):
            for file in files:
                if (os.path.splitext(file)[1] in allowed_extensions) and (file != '__init__.py') and (not file.startswith('.')):
                    file_paths.append(os.path.join(root, file))
        return file_paths


    def get_doc_summary(self):
        """
        Returns a brief summary of the document at the given file path.
        
        Args:
            file_path: Path to the document file
            
        Returns:
            Summary string
        """
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as file:
            content = file.read()
        
        system_message = self.config.summary_system_prompt

        prompt = f"Summarize the following document in a few sentences:\n\n{content}\n\nSummary:"
        
        response = self.config.summary_client.invoke(
            [SystemMessage(content=system_message),
             HumanMessage(content=prompt)]
        )
        summary = response.content
        return summary

    def create_document_summaries(self):
        """
        Creates summaries for a list of document file paths.
        
        Args:
            file_paths: List of document file paths
        """
        file_paths = self.get_all_file_paths() 
        summaries = []
        for file in tqdm(file_paths):
            current_summary = {}
            summary = self.get_doc_summary(file)
            current_summary['file_path'] = file
            current_summary['contents'] = summary
            current_summary['file_type'] = os.path.splitext(file)[-1]
            summaries.append(current_summary)
        return summaries  
    
    def create_chunks():
        documents = self.create_document_summaries()
        chunks = []

        for item in sample_document_summaries:
            doc = Document(
                page_content=item["contents"],
                metadata={
                    "file_path": item["file_path"],           # keep your original id
                    "file_type": item["file_type"],
                }
            )
            chunks.append(doc)

        return chunks

    def create_vectorstore(self):
        try:
            chunks = self.create_chunks()
            self.config.db_folder_path = ensure_unique_db_folder(self.config.db_folder_path)
            vectorstore = Chroma.from_documents(
                documents=chunks,
                embedding=self.config.embeddings_client,
                persist_directory=self.config.db_folder_path
            )
            vectorstore.persist()
            logging.info(f"Created and persisted vectorstore at {self.config.db_folder_path} with {vectorstore._collection.count()} documents.")

        except Exception as e:
            logging.error(f"Error creating vectorstore: {e}")
            raise NbaException(e, sys)