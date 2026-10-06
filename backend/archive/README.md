# Archive

Code we tried and dropped. It is kept here for reference and for the project report, and is **not** part of the active pipeline.

## `indexing.py` — ColiVara (hosted ColPali)

Our first retrieval approach uploaded each PDF to [ColiVara](https://colivara.com), a hosted ColPali service. ColiVara renders the pages to images and builds ColPali multi-vector embeddings on its own servers, so we needed no local GPU.

We dropped it because the service kept failing to return embeddings for our uploaded documents, so we could not build a working retrieval step on top of it. We replaced it with our own pipeline: PyMuPDF renders page images, the Jina embeddings API embeds them, and FAISS indexes them locally.

**This file no longer runs as-is.** The `colivara-py` package was removed from `backend/requirements.txt`, and `COLIVARA_API_KEY` was removed from `backend/app/config.py`.
