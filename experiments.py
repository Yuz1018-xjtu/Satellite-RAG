"""Repeatable development-set retrieval sweeps and generation comparison."""
from retrieval import split_text
from generation import generate_answer, rag_answer
from evaluation import evaluate_answer, evaluate_recall, evaluate_retrieval


def compare_generation(dataset, chunks, vectors, model, k):
    baseline_count = 0#无RAG情况下答对的题目数量
    rag_count = 0#有RAG情况下答对的题目数量
    records = []
#将每道题的详细信息保存下来，包括：
# - 人工参考答案。
# - 有无RAG的模型回答及评分。
# - 检索返回的文本与相似度。
# - 每道题的证据召回率。
# - 这些记录就是后续开展 Bad Case 分析的依据。

    for sample in dataset:
        question = sample["question"]
        keywords = sample["keywords"]

        # 1. 无RAG问答
        prompt = f"""
你是一名卫星通信领域的问答助手。
如果无法确定答案，请明确说明，不要编造信息。
用户问题：
{question}
请给出准确、简洁的回答。
"""
        baseline_answer = generate_answer(prompt)

        # 2. 有RAG问答
        answer, result = rag_answer(
            question, chunks, vectors, model, k
        )

        # 3. 分别评测
        baseline_correct = evaluate_answer(
            baseline_answer, keywords
        )
        rag_correct = evaluate_answer(answer, keywords)

        baseline_count += baseline_correct
        rag_count += rag_correct

        # 4. 保存每道题的详细结果
        records.append({
            "id": sample["id"],
            "question": question,
            "reference_answer": sample["reference_answer"],
            "relevant_texts": sample["relevant_texts"],
            "keywords": keywords,
            "baseline_answer": baseline_answer,
            "rag_answer": answer,
            "baseline_correct": baseline_correct,
            "rag_correct": rag_correct,
            "recall": evaluate_recall(
                result, sample["relevant_texts"]
            ),
            "retrieved": [
                (chunk, float(score))
                for chunk, score in result
            ]
        })

        print(f"{sample['id']} 已完成")#id例如20 是开发集中第20道题的编号

    baseline_rate = baseline_count / len(dataset)
    rag_rate = rag_count / len(dataset)

    return baseline_rate, rag_rate, records


def chunk_size_experiment(dataset, text, model):
    for chunk_size in [40, 80, 120]:
        chunks = split_text(text, chunk_size, 10)
        vectors = model.encode(chunks)
        hit_rate, recall_rate = evaluate_retrieval(dataset, chunks, vectors, model, 2)
        print(f"Chunk Size: {chunk_size}")
        print(f"Chunk count: {len(chunks)}")
        print(f"Hit@2: {hit_rate:.2%}")
        print(f"Recall@2: {recall_rate:.2%}")
        print("--------------------")


def top_k_experiment(dataset, text, model):
    chunks = split_text(text, 80, 10)
    vectors = model.encode(chunks)
    for k in [1, 2, 3, 5]:
        hit_rate, recall_rate = evaluate_retrieval(dataset, chunks, vectors, model, k)
        print(f"Top-K: {k}")
        print(f"Hit@{k}: {hit_rate:.2%}")
        print(f"Recall@{k}: {recall_rate:.2%}")
        print("--------------------")


def summarize_records(records):
    """Compute metrics from saved records without repeating retrieval or generation."""
    n = len(records)
    if n == 0:
        raise ValueError("No evaluation records")
    return {
        "n": n,
        "hit": sum(record["recall"] > 0 for record in records) / n,
        "recall": sum(record["recall"] for record in records) / n,
        "baseline": sum(record["baseline_correct"] for record in records) / n,
        "rag": sum(record["rag_correct"] for record in records) / n,
    }


def print_summary(records):
    metrics = summarize_records(records)
    print(f"Questions: {metrics['n']}")
    print(f"Hit@5: {metrics['hit']:.2%}")
    print(f"Recall@5: {metrics['recall']:.2%}")
    print(f"Baseline keyword pass rate: {metrics['baseline']:.2%}")
    print(f"RAG keyword pass rate: {metrics['rag']:.2%}")
