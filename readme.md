# legal-rag-main

Implementation of a structure-aware legal RAG pipeline.

## Project Structure

- `supreme_court_judgments/` raw judgment files
- `proposed_model_pipeline.ipynb` end-to-end pipeline notebook
- `rag_store/` generated retrieval artifacts for Flask
- `flask_app/` minimal Flask demo UI and retrieval app

## Notebook Workflow

Run all cells in `proposed_model_pipeline.ipynb`. The notebook will:

1. Select 50 judgment files deterministically
2. Parse sections and extract citations
3. Build structure-aware chunks
4. Train LDA topic model and assign chunk topics
5. Build TF-IDF embeddings and FAISS index
6. Save artifacts into `rag_store/`

## Flask Code (Example Ui usage of the proposed system)

```bash
cd flask_app
pip install -r requirements.txt
python app.py
```

The app reads all retrieval assets from `rag_store/`.
