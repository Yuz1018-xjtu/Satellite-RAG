"""Run one task at a time; default to a free, offline historical summary."""
import argparse
import json
from pathlib import Path
from datetime import datetime

from retrieval import load_model, split_text
from generation import rag_answer
from experiments import (
    chunk_size_experiment, top_k_experiment, compare_generation, print_summary,
)

ROOT = Path(__file__).resolve().parent


def read_json(path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def main():
    parser = argparse.ArgumentParser(description="Satellite RAG")
    parser.add_argument(
        "mode", nargs="?", default="summary",
        choices=["summary", "chunk-size", "top-k", "dev", "test", "ask"],
        help="summary is offline; dev/test/ask call DeepSeek",
    )
    parser.add_argument("question", nargs="?", help="Question for ask mode")
    args = parser.parse_args()

    # Reading historical results does not need an embedding model or an API key.
    if args.mode == "summary":
        for split in ["dev", "test"]:
            print(f"\n[{split}: saved experiment]")
            print_summary(read_json(ROOT / "results" / f"{split}_comparison.json"))
        return

    if args.mode == "ask" and not args.question:
        parser.error("ask requires a question")

    text = (ROOT / "data" / "knowledge.txt").read_text(encoding="utf-8")
    eval_data = read_json(ROOT / "data" / "eval_dataset.json")
    model = load_model()

    if args.mode == "chunk-size":
        chunk_size_experiment(eval_data["dev"], text, model)
    elif args.mode == "top-k":
        top_k_experiment(eval_data["dev"], text, model)
    else:
        chunks = split_text(text, 80, 10)
        vectors = model.encode(chunks)
        if args.mode == "ask":
            answer, result = rag_answer(args.question, chunks, vectors, model, 5)
            print(answer)
            print("\nRetrieved evidence:")
            for chunk, score in result:
                print(f"{float(score):.4f}: {chunk}")
        else:
            dataset = eval_data[args.mode]
            _, _, records = compare_generation(dataset, chunks, vectors, model, 5)
            print_summary(records)
            # Save reruns separately to preserve the original experiment files.
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
            path = ROOT / "results" / f"{args.mode}_comparison_rerun_{stamp}.json"
            with path.open("w", encoding="utf-8") as f:
                json.dump(records, f, ensure_ascii=False, indent=2)
            print(f"Saved: {path}")


if __name__ == "__main__":
    main()
