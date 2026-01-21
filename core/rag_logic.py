import os
import shutil
import hashlib
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma


class RAGManager:
    def __init__(self, file_path: str):
        self.file_path = file_path
        self.embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        self.persist_directory = "./chroma_db"
        self.hash_file = "./chroma_db/file_hash.txt"

    def _calculate_hash(self):
        hasher = hashlib.sha256()
        with open(self.file_path, 'rb') as f:
            buf = f.read()
            hasher.update(buf)
        return hasher.hexdigest()

    def get_retriever(self):
        current_hash = self._calculate_hash()

        if os.path.exists(self.persist_directory) and os.path.exists(self.hash_file):
            with open(self.hash_file, 'r') as f:
                old_hash = f.read().strip()

            if current_hash == old_hash:
                print("--- [SMART LOAD] No change detectec. Loading BD... ---")
                vector_db = Chroma(
                    persist_directory=self.persist_directory,
                    embedding_function=self.embeddings
                )
                return vector_db.as_retriever(search_kwargs={"k": 3})
            else:
                print("--- [SMART LOAD] The file change. Updating DB data... ---")
        else:
            print("--- [SMART LOAD] First execution. Creatin db schema... ---")

        if os.path.exists(self.persist_directory):
            shutil.rmtree(self.persist_directory)

        loader = TextLoader(self.file_path, encoding='utf-8')
        docs = loader.load()
        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        chunks = splitter.split_documents(docs)

        vector_db = Chroma.from_documents(
            documents=chunks,
            embedding=self.embeddings,
            persist_directory=self.persist_directory
        )

        # Save the hash code to identify the file state
        os.makedirs(self.persist_directory, exist_ok=True)
        with open(self.hash_file, 'w') as f:
            f.write(current_hash)

        return vector_db.as_retriever(search_kwargs={"k": 3})