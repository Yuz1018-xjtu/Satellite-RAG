"""Inspect saved cases without spending API credits."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description="Inspect saved RAG evaluation records")
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--all", action="store_true", help="Show all records for semantic review")
    parser.add_argument("--id", help="Inspect a particular question, e.g. D19 or T09")
    args = parser.parse_args()
    with (ROOT / "results" / f"{args.split}_comparison.json").open("r", encoding="utf-8") as f:
        records = json.load(f)

    for record in records:
        if args.id:
            selected = record["id"] == args.id
        else:
            selected = args.all or record["rag_correct"] == 0
        if selected:
            print("题目编号:", record["id"])
            print("问题:", record["question"])
            print("参考答案:", record["reference_answer"])
            print("无RAG回答:", record["baseline_answer"])
            print("有RAG回答:", record["rag_answer"])
            print("评测关键词:", record["keywords"])
            print("无RAG关键词得分:", record["baseline_correct"])
            print("有RAG关键词得分:", record["rag_correct"])
            print("Recall:", record["recall"])
            print("相关原文:", record["relevant_texts"])
            print("检索结果:", record["retrieved"])
            print("-" * 60)


if __name__ == "__main__":
    main()
