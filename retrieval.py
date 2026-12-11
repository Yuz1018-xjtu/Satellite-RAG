"""Fixed-character chunking and cosine-similarity retrieval."""
import numpy as np

from pathlib import Path

ROOT = Path(__file__).resolve().parent


def load_model():
    # Import only when live retrieval is requested.
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(
        str(ROOT / "models" / "minilm"),
        device="cpu",
        local_files_only=True,
    )


def split_text(text, chunk_size, overlap):
    if chunk_size <= 0:
        raise ValueError("Invalid chunk_size")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("Invalid overlap")
    chunks = []
    step = chunk_size - overlap
    for i in range(0, len(text), step):
        chunk = text[i:i + chunk_size]
        chunks.append(chunk)
        if i + chunk_size >= len(text):
            break
    return chunks


def cosine_similarity(A, B):
    # 使用之前学过的NumPy实现
    A=np.array(A)
    B=np.array(B)
    dot=np.dot(A,B)
    norm1=np.linalg.norm(A)
    norm2=np.linalg.norm(B)
    result=dot/(norm1*norm2)
    return result


def retrieve(question, chunks, vectors, model, k):#定义检索函数
    # 1. 将用户问题转换为向量
    query_vector=model.encode(question)
    # 2. 创建空列表results
    results=[]
    # 3. 使用zip遍历文本和对应向量
    for chunk,vector in zip(chunks,vectors):
    # 4. 计算余弦相似度
        c_s=cosine_similarity(vector,query_vector)
    # 5. 将文本和相似度作为元组加入列表
        results.append((chunk,c_s))
    # 6. 按照相似度从大到小排序
    ranked=sorted(results,key=lambda item:item[1],reverse=True)
    # 7. 返回前k个结果
    top_k=ranked[:k]
    return top_k
