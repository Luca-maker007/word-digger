import os
import tempfile
from typing import Optional

import streamlit as st
from dotenv import load_dotenv

from core.rag import (
	load_documents_from_file_path,
	split_documents,
	build_retriever,
	build_qa_chain,
)


def set_openai_key_from_sidebar() -> None:
	with st.sidebar:
		st.header("Settings")
		api_key_input = st.text_input("OpenAI API Key", type="password", help="You can also set OPENAI_API_KEY in a .env file.")
		model_input = st.text_input("Model (optional)", value=os.getenv("OPENAI_MODEL", "gpt-4o-mini"))
		if api_key_input:
			os.environ["OPENAI_API_KEY"] = api_key_input
		if model_input:
			os.environ["OPENAI_MODEL"] = model_input
		st.markdown("---")
		st.caption("Upload a PDF or TXT and ask questions. Your data stays in session only.")


def persist_uploaded_file(uploaded_file) -> Optional[str]:
	"""Persist Streamlit uploaded file to a temporary path and return the path."""
	if uploaded_file is None:
		return None
	suffix = ".pdf" if uploaded_file.type == "application/pdf" else os.path.splitext(uploaded_file.name)[1]
	with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
		tmp.write(uploaded_file.read())
		return tmp.name


def main():
	st.set_page_config(page_title="Document Q&A (LangChain)", page_icon="📄")
	load_dotenv(override=False)
	set_openai_key_from_sidebar()

	st.title("📄 文档助手 · LangChain")
	st.write("上传 PDF 或 TXT 文件，然后针对文档提问。")

	uploaded = st.file_uploader("上传文件", type=["pdf", "txt"], accept_multiple_files=False)

	if "retriever" not in st.session_state:
		st.session_state["retriever"] = None
		st.session_state["qa_chain"] = None
		st.session_state["chunk_count"] = 0

	if uploaded is not None and st.button("处理文档"):
		if not os.getenv("OPENAI_API_KEY"):
			st.error("缺少 OPENAI_API_KEY。请在侧边栏或 .env 中设置后重试。")
			st.stop()
		path = persist_uploaded_file(uploaded)
		if path is None:
			st.error("上传失败，请重试。")
			st.stop()
		with st.spinner("正在解析与索引文档..."):
			docs = load_documents_from_file_path(path)
			chunks = split_documents(docs)
			retriever = build_retriever(chunks)
			qa_chain = build_qa_chain(retriever)
			st.session_state["retriever"] = retriever
			st.session_state["qa_chain"] = qa_chain
			st.session_state["chunk_count"] = len(chunks)
		st.success(f"已构建检索索引，共 {st.session_state['chunk_count']} 个分块")

	if st.session_state.get("qa_chain") is not None:
		query = st.text_input("你的问题", placeholder="例如：这份文档的主要结论是什么？")
		if st.button("提问") and query.strip():
			with st.spinner("生成答案中..."):
				result = st.session_state["qa_chain"]({"query": query})
				answer = result.get("result", "")
				sources = result.get("source_documents", [])
				st.markdown("**回答：**")
				st.write(answer)
				if sources:
					with st.expander("引用片段"):
						for i, doc in enumerate(sources, start=1):
							meta = doc.metadata or {}
							source_name = meta.get("source", "文档片段")
							page = meta.get("page", None)
							st.markdown(f"**片段 {i}** · {source_name}{f' · 第 {page+1} 页' if page is not None else ''}")
							st.write(doc.page_content)

	st.caption("Made with LangChain · Chroma · OpenAI")


if __name__ == "__main__":
	main() 