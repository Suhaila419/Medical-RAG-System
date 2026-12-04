"""Maintain the SPLADE index outside the web process.

Encoding a large corpus with SPLADE is slow on CPU, so build or refresh the
index ahead of time instead of on first server start::

    python -m src.retrieval.splade_cli build            # encode new chunks only
    python -m src.retrieval.splade_cli build --force    # re-encode everything
    python -m src.retrieval.splade_cli query "kidney failure"   # inspect expansion

The index is cached under ``SPLADE_INDEX_DIR`` and is reused by ``Retriever``.
"""

import argparse
import logging

from src.indexing.vector_store import VectorStore
from src.retrieval.config import RetrievalConfig
from src.retrieval.retrievers.splade_retriever import SpladeRetriever


def _open_retriever(build_on_init: bool) -> SpladeRetriever:
    # Reading chunks from Chroma needs no embedding model, so none is loaded.
    store = VectorStore(embedding_model=None)
    config = RetrievalConfig.from_settings()
    return SpladeRetriever.from_config(
        store, config, build_on_init=build_on_init
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    build = sub.add_parser("build", help="sync the index with ChromaDB")
    build.add_argument("--force", action="store_true", help="re-encode all chunks")

    query = sub.add_parser("query", help="run a SPLADE query and show expansion terms")
    query.add_argument("text")
    query.add_argument("-k", type=int, default=5)

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    retriever = _open_retriever(build_on_init=False)
    stats = retriever.refresh(force=getattr(args, "force", False))
    print(f"SPLADE index ready: {stats}")

    if args.command == "query":
        print("Top query terms:")
        for token, weight in retriever.encoder.describe_query(args.text, 15):
            print(f"  {token:<20} {weight:.2f}")
        for doc in retriever.retrieve(args.text, args.k):
            m = doc.metadata
            print(f"\n[{m['splade_rank']}] score={m['splade_score']:.2f} "
                  f"source={m.get('source')} chunk={m.get('chunk_index')}")
            print(doc.page_content[:200].replace("\n", " "))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
