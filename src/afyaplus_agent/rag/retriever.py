"""Expose the grounded LlamaIndex knowledge vault as a LangChain tool.

The index is loaded from the persisted Chroma collection. If the collection
does not exist yet (first run on a fresh clone), it is built automatically
from `afyaplus_agent.rag.ingest` so the system script "just runs".
"""

from __future__ import annotations

import logging

import chromadb
from langchain_core.tools import StructuredTool
from llama_index.core import Settings as LlamaSettings
from llama_index.core import VectorStoreIndex
from llama_index.core.postprocessor import SimilarityPostprocessor
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.ollama import Ollama as LlamaIndexOllama
from llama_index.vector_stores.chroma import ChromaVectorStore
from pydantic import BaseModel, Field

from afyaplus_agent.config import Settings, get_settings
from afyaplus_agent.rag.ingest import build_index

logger = logging.getLogger(__name__)

# Below this cosine similarity, a retrieved chunk is treated as noise rather
# than grounding evidence — this is the "strict source-context validation"
# guard against citing irrelevant nodes.
MIN_SIMILARITY = 0.35


def _configure_response_synthesis_llm(settings: Settings) -> None:
    """Point LlamaIndex's response-synthesis LLM at the same Ollama backend
    used for conversation, so the query engine never needs an OpenAI key."""
    LlamaSettings.llm = LlamaIndexOllama(
        model=settings.ollama_chat_model,
        base_url=settings.ollama_base_url,
        headers=settings.client_kwargs.get("headers"),
        request_timeout=120.0,
    )


def _load_or_build_index() -> VectorStoreIndex:
    settings = get_settings()
    _configure_response_synthesis_llm(settings)
    chroma_client = chromadb.PersistentClient(path=str(settings.chroma_persist_dir))

    existing_collections = {c.name for c in chroma_client.list_collections()}
    if settings.chroma_collection_name not in existing_collections:
        logger.info("No persisted index found; building one now.")
        return build_index(settings)

    collection = chroma_client.get_collection(settings.chroma_collection_name)
    if collection.count() == 0:
        logger.info("Persisted collection is empty; rebuilding.")
        return build_index(settings)

    vector_store = ChromaVectorStore(chroma_collection=collection)
    embed_model = HuggingFaceEmbedding(model_name=settings.embed_model_name)
    return VectorStoreIndex.from_vector_store(vector_store, embed_model=embed_model)


class KnowledgeBaseQuery(BaseModel):
    query: str = Field(
        description=(
            "A focused natural-language question about AfyaPlus operational, "
            "compliance, or data-protection guidelines, e.g. 'How long can we "
            "retain patient phone numbers under the Data Protection Act?'"
        )
    )


def get_knowledge_base_tool() -> StructuredTool:
    """Build the `query_compliance_knowledge_base` LangChain tool.

    The tool never fabricates an answer: if no chunk clears
    `MIN_SIMILARITY`, it tells the agent no grounded source was found
    instead of returning a low-confidence guess.
    """
    settings = get_settings()
    index = _load_or_build_index()
    query_engine = index.as_query_engine(
        similarity_top_k=settings.retrieval_top_k,
        node_postprocessors=[SimilarityPostprocessor(similarity_cutoff=MIN_SIMILARITY)],
    )

    def query_compliance_knowledge_base(query: str) -> str:
        """Answer a question by retrieving grounded context from the AfyaPlus
        knowledge manuals (operational guidelines, backup policy, the Kenya
        Data Protection Act) and citing the source file for each fact used.
        """
        try:
            response = query_engine.query(query)
        except Exception as exc:  # noqa: BLE001 - surface as a tool result, not a crash
            logger.exception("Knowledge base query failed")
            return f"Knowledge base retrieval failed: {exc}"

        if not response.source_nodes:
            return (
                "No sufficiently relevant source was found in the compliance "
                "knowledge base for this query. Do not answer from general "
                "knowledge — tell the user this specific policy isn't documented."
            )

        citations = sorted(
            {
                node.metadata.get("file_name", "unknown_source")
                for node in response.source_nodes
            }
        )
        return f"{response}\n\nSources: {', '.join(citations)}"

    return StructuredTool.from_function(
        func=query_compliance_knowledge_base,
        name="query_compliance_knowledge_base",
        description=(
            "Retrieve grounded, cited answers from AfyaPlus's internal policy, "
            "operational, and data-protection knowledge base. Always prefer "
            "this over general knowledge for any policy, compliance, or "
            "regulatory question."
        ),
        args_schema=KnowledgeBaseQuery,
    )
