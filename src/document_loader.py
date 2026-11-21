import os
from langchain_community.document_loaders import TextLoader, DirectoryLoader
from langchain_core.documents import Document


class DocumentsLoader:
    def __init__(self, doc_path: str) -> None:
        """This class is to load a Directory"""

        self.doc_path = doc_path
        if not (os.path.isdir(doc_path)):
            raise FileNotFoundError("This Directory doesn't exist")

    def load_documents(self) -> list[Document]:
        """This methode load a directory and return a langchain Documents
            targetting these files: **/*.py", "**/*.md", "**/*.txt"""
        self.loader = DirectoryLoader(
            path=self.doc_path,
            glob=["**/*.py", "**/*.md", "**/*.txt"],
            loader_cls=TextLoader
        )
        return self.loader.load()

    def get_files(self) -> list[str]:
        """This nethode store and return the files path"""
        file_path = []
        for docs in self.load_documents():
            file_path.append(docs.metadata["source"])
        return file_path
