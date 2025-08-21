from __future__ import annotations

import os
from typing import List

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import Chroma
from langchain.chains import RetrievalQA


def load_documents_from_file_path(file_path: str) -> List[Document]:
	"""Load documents from a given file path (PDF or TXT).

	Args:
		file_path: Local filesystem path to the uploaded file.

	Returns:
		A list of LangChain Document objects.
	"""
	lower = file_path.lower()
	if lower.endswith(".pdf"):
		loader = PyPDFLoader(file_path)
	elif lower.endswith(".txt"):
		loader = TextLoader(file_path, encoding="utf-8")
	else:
		raise ValueError("Unsupported file type. Please upload a PDF or TXT file.")
	return loader.load()


def split_documents(documents: List[Document]) -> List[Document]:
	"""Split documents into chunks suited for retrieval.

	Uses a recursive splitter optimized for long text with overlap for better context recall.
	"""
	text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
		chunk_size=400,
		chunk_overlap=50,
	)
	return text_splitter.split_documents(documents)


def build_retriever(documents: List[Document]):
	"""Create a Chroma retriever from documents using OpenAI embeddings."""
	embeddings = OpenAIEmbeddings()
	vectorstore = Chroma.from_documents(documents, embedding=embeddings)
	# Use MMR to diversify context and reduce redundant tokens
	return vectorstore.as_retriever(search_type="mmr", search_kwargs={"k": 4, "fetch_k": 20, "lambda_mult": 0.5})


def build_qa_chain(retriever):
	"""Construct a RetrievalQA chain with ChatOpenAI."""
	model_name = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
	llm = ChatOpenAI(temperature=0, model=model_name)
	qa_chain = RetrievalQA.from_chain_type(
		llm=llm,
		chain_type="map_reduce",
		retriever=retriever,
		return_source_documents=True,
		chain_type_kwargs={
			"return_intermediate_steps": False,
		}
	)
	return qa_chain 