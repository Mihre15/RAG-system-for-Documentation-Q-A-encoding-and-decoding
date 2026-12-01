#!/usr/bin/env python3
"""Ask questions about the local documentation.

Examples, from the project root:

    python main.py chunks
    python main.py index
    python main.py search "Where are notebooks stored by default?"
    python main.py ask "Where are notebooks stored by default?"
    python main.py ask "What is the monthly price of Northstar Notes?" --verbose
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

from rag.bandit import LinUCBPolicy
from rag.config import (
    BANDIT_ALPHA,
    BANDIT_STATE_PATH,
    BANDIT_TOKEN_COST,
    EMBEDDING_MODEL,
    MIN_SIMILARITY,
    PROMPT_PASSAGES,
    TOP_K,
)
from rag.embeddings import Embedder
from rag.generator import FlanGenerator
from rag.loaders import load_directory
from rag.chunking import chunk_documents
from rag.pipeline import RagPipeline, load_or_build
from rag.types import Answer


def _preview(text: str, limit: int = 180) -> str:
    flat = " ".join(text.split())
    if len(flat) <= limit:
        return flat
    return flat[: limit - 3] + "..."


def cmd_chunks(args: argparse.Namespace) -> None:
    documents = load_directory(args.docs)
    chunks = chunk_documents(documents)
    print(f"{len(chunks)} chunks from {args.docs}")
    for chunk in chunks:
        print()
        print(f"{chunk.chunk_id}  ({len(chunk.text)} chars)")
        print(_preview(chunk.text, limit=400))


def cmd_index(args: argparse.Namespace) -> None:
    embedder = Embedder()
    index = load_or_build(args.docs, args.index, embedder)
    shape = index.embeddings.shape
    print(f"Indexed {len(index.chunks)} chunks.")
    print(f"Embedding model: {EMBEDDING_MODEL}")
    print(f"Vector matrix shape: {shape[0]} chunks x {shape[1]} dimensions")
    print(f"Saved to: {args.index}")


def cmd_search(args: argparse.Namespace) -> None:
    embedder = Embedder()
    index = load_or_build(args.docs, args.index, embedder)
    pipeline = RagPipeline(index, embedder, generator=None, top_k=args.top_k)
    vector, hits = pipeline.retrieve(args.question)
    print(f"Encoded the question into {int(vector.shape[0])} numbers.")
    first = " ".join(f"{float(value):.4f}" for value in vector[:8])
    print(f"First 8 values: {first}")
    print()
    if not hits:
        print("No passages in the index.")
        return
    for rank, (chunk, score) in enumerate(hits, start=1):
        print(f"{rank}. score={score:.4f}  {chunk.source} (chunk {chunk.index})")
        print(f"   {_preview(chunk.text)}")
    best = hits[0][1]
    print()
    if best < MIN_SIMILARITY:
        print(
            f"Gate: best score {best:.4f} is below the cutoff "
            f"{MIN_SIMILARITY:.4f}, so ask would say \"I don't know\" "
            "without calling the language model."
        )
    else:
        print(
            f"Gate: best score {best:.4f} clears the cutoff "
            f"{MIN_SIMILARITY:.4f}, so ask would call the language model "
            f"with the nearest {min(PROMPT_PASSAGES, len(hits))} passage"
            f"{'' if min(PROMPT_PASSAGES, len(hits)) == 1 else 's'}."
        )


def _load_or_new_bandit(state_path: Path, alpha: float = BANDIT_ALPHA) -> LinUCBPolicy:
    if state_path.exists():
        return LinUCBPolicy.load(state_path)
    return LinUCBPolicy(alpha=alpha)


def cmd_ask(args: argparse.Namespace) -> None:
    embedder = Embedder()
    index = load_or_build(args.docs, args.index, embedder)
    generator = FlanGenerator()
    bandit = None
    state_path = Path(args.bandit_state)
    if args.bandit:
        bandit = _load_or_new_bandit(state_path)
    pipeline = RagPipeline(index, embedder, generator, top_k=args.top_k, bandit=bandit)
    answer = pipeline.ask(args.question, use_bandit=args.bandit)
    if answer.abstained:
        print("I don't know.")
    else:
        print(answer.text)
        if answer.citations:
            print()
            print("Passages used:")
            for citation in answer.citations:
                print(f"- {citation.source} (chunk {citation.index})")
    if args.bandit and args.feedback:
        if answer.abstained:
            reward = pipeline.record_feedback(
                answer, correct=None, token_cost_lambda=BANDIT_TOKEN_COST
            )
            bandit.save(state_path)
            print(f"\nLinUCB updated (arm={answer.arm}, reward={reward:.4f}).")
        else:
            reply = input("\nWas this answer correct? [y/n/skip]: ").strip().lower()
            if reply in {"y", "yes", "n", "no"}:
                reward = pipeline.record_feedback(
                    answer,
                    correct=(reply in {"y", "yes"}),
                    token_cost_lambda=BANDIT_TOKEN_COST,
                )
                bandit.save(state_path)
                print(f"LinUCB updated (arm={answer.arm}, reward={reward:.4f}).")
    if not args.verbose:
        return
    _print_verbose(
        answer,
        embedding_model=embedder.model_name,
        generation_model=generator.model_name,
        top_k=args.top_k,
    )


def _print_verbose(
    answer: Answer,
    embedding_model: str,
    generation_model: str,
    top_k: int,
) -> None:
    print()
    if answer.arm is not None:
        print(f"LinUCB arm: {answer.arm}")
    if answer.prompt_tokens is None:
        print("Prompt: not sent; the similarity gate rejected the question.")
    else:
        print(f"Prompt tokens: {answer.prompt_tokens}")
        print("Exact prompt sent to model:")
        print(answer.prompt if answer.prompt is not None else "(prompt unavailable)")
    print("Retrieved passages:")
    for rank, (chunk, score) in enumerate(answer.retrieved, start=1):
        print(f"{rank}. {score:.4f}  {chunk.source} (chunk {chunk.index})")
        print(f"   {_preview(chunk.text)}")


def cmd_bandit_status(args: argparse.Namespace) -> None:
    state_path = Path(args.bandit_state)
    if not state_path.exists():
        print(f"No LinUCB state file found at {state_path}.")
        return
    bandit = LinUCBPolicy.load(state_path)
    print(f"LinUCB state: {state_path} (alpha={bandit.alpha}, lambda={bandit.reg_lambda})")
    for arm in bandit.arms:
        count = bandit.counts[arm]
        total = bandit.total_rewards[arm]
        mean = (total / count) if count > 0 else 0.0
        print(f"  {arm:12} count={count:4} total_reward={total:8.4f} mean={mean:7.4f}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    chunks = sub.add_parser("chunks", help="Print chunks without embedding them")
    chunks.add_argument("--docs", default="docs")
    chunks.set_defaults(func=cmd_chunks)

    index = sub.add_parser("index", help="Embed the documents and save the index")
    index.add_argument("--docs", default="docs")
    index.add_argument("--index", default="index")
    index.set_defaults(func=cmd_index)

    search = sub.add_parser("search", help="Encode a question and show nearest chunks")
    search.add_argument("question")
    search.add_argument("--docs", default="docs")
    search.add_argument("--index", default="index")
    search.add_argument("--top-k", type=int, default=TOP_K)
    search.set_defaults(func=cmd_search)

    ask = sub.add_parser("ask", help="Retrieve passages and generate an answer")
    ask.add_argument("question")
    ask.add_argument("--docs", default="docs")
    ask.add_argument("--index", default="index")
    ask.add_argument("--top-k", type=int, default=TOP_K)
    ask.add_argument("--verbose", action="store_true")
    ask.add_argument("--bandit", action="store_true", help="Use LinUCB to choose depth or abstain")
    ask.add_argument("--bandit-state", default=BANDIT_STATE_PATH)
    ask.add_argument("--feedback", action="store_true", help="Prompt for y/n feedback to update LinUCB")
    ask.set_defaults(func=cmd_ask)

    bandit_status = sub.add_parser("bandit-status", help="Inspect saved LinUCB arm counts and rewards")
    bandit_status.add_argument("--bandit-state", default=BANDIT_STATE_PATH)
    bandit_status.set_defaults(func=cmd_bandit_status)
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        args.func(args)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(2) from exc


if __name__ == "__main__":
    main()
