"""Build (or rebuild) the persistent ChromaDB-backed LlamaIndex vector store.

Run directly to (re)index every document under `Settings.knowledge_base_dir`:

    python -m afyaplus_agent.rag.ingest

This is idempotent: it always wipes and recreates the target Chroma
collection, so it is safe to re-run after editing the knowledge manuals.
"""

from __future__ import annotations

import logging

import chromadb
from llama_index.core import SimpleDirectoryReader, StorageContext, VectorStoreIndex
from llama_index.core.node_parser import SemanticSplitterNodeParser
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore

from afyaplus_agent.config import Settings, get_settings

logger = logging.getLogger(__name__)


def _build_embed_model(settings: Settings) -> HuggingFaceEmbedding:
    return HuggingFaceEmbedding(model_name=settings.embed_model_name)


def build_index(settings: Settings | None = None) -> VectorStoreIndex:
    """Parse, semantically chunk, embed, and persist the knowledge manuals.

    Raises:
        FileNotFoundError: if `settings.knowledge_base_dir` has no readable
            documents — an empty index would silently produce ungrounded
            answers, so we fail loudly instead.
    """
    settings = settings or get_settings()

    if not settings.knowledge_base_dir.exists() or not any(
        settings.knowledge_base_dir.iterdir()
    ):
        raise FileNotFoundError(
            f"No documents found in {settings.knowledge_base_dir}. Add at "
            "least one policy/guideline file before running ingestion."
        )

    logger.info("Loading documents from %s", settings.knowledge_base_dir)
    documents = SimpleDirectoryReader(str(settings.knowledge_base_dir)).load_data()

    embed_model = _build_embed_model(settings)

    logger.info("Semantically chunking %d document(s)", len(documents))
    splitter = SemanticSplitterNodeParser(
        buffer_size=1,
        breakpoint_percentile_threshold=95,
        embed_model=embed_model,
    )
    nodes = splitter.get_nodes_from_documents(documents)
    logger.info("Produced %d semantic nodes", len(nodes))

    chroma_client = chromadb.PersistentClient(path=str(settings.chroma_persist_dir))
    existing_collections = {c.name for c in chroma_client.list_collections()}
    if settings.chroma_collection_name in existing_collections:
        chroma_client.delete_collection(settings.chroma_collection_name)
    collection = chroma_client.create_collection(settings.chroma_collection_name)
    vector_store = ChromaVectorStore(chroma_collection=collection)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    index = VectorStoreIndex(
        nodes,
        storage_context=storage_context,
        embed_model=embed_model,
    )
    logger.info(
        "Persisted %d nodes to Chroma collection '%s' at %s",
        len(nodes),
        settings.chroma_collection_name,
        settings.chroma_persist_dir,
    )
    return index


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    build_index()
