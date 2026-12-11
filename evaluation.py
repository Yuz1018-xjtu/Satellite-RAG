"""Original evidence and keyword matching metrics."""
from retrieval import retrieve
from generation import rag_answer


def evaluate_hit(result, relevant_text):
    for chunk, score in result:
        if relevant_text in chunk:
            return 1

    return 0


def evaluate_recall(result, relevant_texts):
    # 1. 初始化命中数量 count
    count=0
    # 2. 遍历 relevant_texts
    for relevant_text in relevant_texts:#某个问题在知识库有多条相关知识考虑召回率，我们要对多条相关原文分别调用这个函数。
    # 3. 调用 evaluate_hit() 判断是否命中
        hit=evaluate_hit(result,relevant_text)
    # 4. 累加命中数量
        count+=hit
    # 5. 计算 recall
    recall_rate=count/len(relevant_texts)#注意这是单个问题的召回率
    # 6. 返回 recall
    return recall_rate


def evaluate_answer(answer, keywords):#必须全部关键词命中，才返回1
    #另外，关键词匹配并不能真正理解语义。例如：
    #answer = "自由空间路径损耗与信号频率和传播距离无关。
    #虽然包含了全部关键词，但实际回答是错误的，我们的函数仍然会返回1。
    #这就是该评测方法的局限性，后续需要通过人工检查和 Bad Case 分析进行补充
    for keyword in keywords:
        if keyword not in answer:
            return 0

    return 1


def evaluate_all(dataset, chunks, vectors, model, k):
# 1. 初始化三个统计变量
    hit_count=0
    recall_sum=0
    correct_count=0
# 2. 使用 for 循环遍历 dataset
    for sample in dataset:
# 3. 提取 question、relevant_texts、keywords
        question=sample["question"]
        relevant_texts=sample["relevant_texts"]
        keywords=sample["keywords"]
# 4. 调用 rag_answer() 获取 answer 和 result
        answer,result=rag_answer(question,chunks,vectors,model,k)
# 5. 调用 evaluate_recall() 计算 recall
        recall=evaluate_recall(result,relevant_texts)
# 6. 根据 recall 判断 hit
        if recall > 0:
            hit=1
        else:
            hit=0
# 7. 调用 evaluate_answer() 获取 correct
        correct=evaluate_answer(answer,keywords)
# 8. 累加三个统计变量
        hit_count+=hit
        recall_sum+=recall
        correct_count+=correct
# 9. 在循环外部计算三个平均指标
    hit_rate=hit_count/len(dataset)
    recall_rate=recall_sum/len(dataset)
    correct_rate=correct_count/len(dataset)
# 10. 返回三个指标
    return hit_rate, recall_rate, correct_rate


def evaluate_retrieval(dataset, chunks, vectors, model, k):
    hit_count = 0
    recall_sum = 0

    for sample in dataset:
        question = sample["question"]
        relevant_texts = sample["relevant_texts"]

        result = retrieve(
            question, chunks, vectors, model, k
        )

        recall = evaluate_recall(result, relevant_texts)

        if recall > 0:
            hit = 1
        else:
            hit = 0

        hit_count += hit
        recall_sum += recall

    hit_rate = hit_count / len(dataset)#这是平均hit率
    recall_rate = recall_sum / len(dataset)#这是平均召回率

    return hit_rate, recall_rate
