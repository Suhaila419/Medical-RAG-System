"""Shared test setup.

Stubs only what is genuinely unavailable in a bare environment (torch,
sentence_transformers, the Groq LLM chain), and only for the duration of
importing the project's modules, so they cannot confuse other libraries.
ChromaDB, LangChain, scipy, transformers' tokenizers and the project's own
code are the real thing.
"""
import importlib
import importlib.util
import os
import sys
import types

os.environ.setdefault("Gemini_API_Key", "test-key")


def _missing(name):
    try:
        return importlib.util.find_spec(name) is None
    except (ValueError, ImportError):
        return True


_temporary = []
if _missing("torch"):
    torch_stub = types.ModuleType("torch")
    torch_stub.nn = types.SimpleNamespace(Identity=lambda: None)
    sys.modules["torch"] = torch_stub
    _temporary.append("torch")
if _missing("sentence_transformers"):
    st_stub = types.ModuleType("sentence_transformers")
    st_stub.CrossEncoder = object
    sys.modules["sentence_transformers"] = st_stub
    _temporary.append("sentence_transformers")
if _missing("langchain_groq"):
    sys.modules["langchain_groq"] = types.SimpleNamespace(ChatGroq=object)
    _temporary.append("langchain_groq")
    llm = types.ModuleType("src.retrieval.query.llm_for_query")
    llm.decomposetion_chain = types.SimpleNamespace(
        invoke=lambda payload: {"queries": [payload["query"]]}
    )
    sys.modules["src.retrieval.query.llm_for_query"] = llm

importlib.import_module("src.retrieval.retriever")

for name in _temporary:
    sys.modules.pop(name, None)


# ---------------------------------------------------------------------------
# Indexing-package compatibility for the TEST ENVIRONMENT only.
#
# 1. langchain_huggingface is not installed in the sandbox (embeddings.py
#    imports it at module level); the tests inject fake embeddings anyway.
# 2. In the uploaded snapshot, src/indexing/processor.py does
#        from src.indexing.loader import LoaderFactory
#    but loader.py only defines DocumentLoader; LoaderFactory lives in
#    loaders/loader_factory.py. The line below does what the one-line fix
#    would do. test_documents_api.py::test_upload_reports_unavailable_pipeline
#    covers the un-fixed state.
# ---------------------------------------------------------------------------
if _missing("langchain_huggingface"):
    _hf = types.ModuleType("langchain_huggingface")
    _hf.HuggingFaceEmbeddings = object
    sys.modules["langchain_huggingface"] = _hf

import src.indexing.loader as _indexing_loader  # noqa: E402

if not hasattr(_indexing_loader, "LoaderFactory"):
    from src.indexing.loaders.loader_factory import LoaderFactory  # noqa: E402

    _indexing_loader.LoaderFactory = LoaderFactory
