# Document Q&A (LangChain)

A minimal PDF/TXT document assistant built with Streamlit + LangChain. Upload a document and ask questions grounded in the content.

## Setup

1. Create and activate a virtual environment (optional).
2. Install dependencies:

```
pip install -r requirements.txt
```

3. Configure environment:

- Copy `env_example.txt` to `.env` and fill values:

```
OPENAI_API_KEY=your_key_here
OPENAI_MODEL=gpt-4o-mini
```

## Run

```
streamlit run app/main.py
```

Open the printed local URL in your browser.

## Notes

- Supported file types: PDF, TXT.
- Index is held in memory per session. Re-upload to replace.
- Uses Chroma for vector store and OpenAI for embeddings + chat.
