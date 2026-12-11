"""Prompt construction and DeepSeek generation."""
import os
from retrieval import retrieve

client = None


def get_client():
    global client
    if client is None:
        from openai import OpenAI

        api_key = os.getenv("DEEPSEEK_API_KEY")
        if not api_key:
            raise RuntimeError("Please set DEEPSEEK_API_KEY before generation.")
        client = OpenAI(api_key=api_key, base_url="https://api.deepseek.com")
    return client


def build_prompt(question, context):
    prompt = f"""
你是一名卫星通信领域的问答助手。

请根据以下参考知识回答用户问题。
如果参考知识不足，请明确说明，不要编造信息。

参考知识：
{context}

用户问题：
{question}

请给出准确、简洁的回答。
"""
    return prompt


def generate_answer(prompt):
    response = get_client().chat.completions.create(
        model="deepseek-flash",
        messages=[
            {"role": "user", "content": prompt}
        ],
        stream=False,
        temperature=0,#Temperature（温度）用于控制大模型生成文本时的随机性。
        # 值为0通常倾向于直接选择概率最高的Token
        extra_body={"thinking": {"type": "disabled"}}
        #extra_body 的作用是向 API 请求中添加额外的参数。由于我们使用的是 OpenAI SDK，
        # 而 thinking 是 DeepSeek 支持的特定配置，因此通过 extra_body 传递。
    )

    answer = response.choices[0].message.content

    return answer


def rag_answer(question, chunks, vectors, model, k):
    # 1. 调用 retrieve() 获取检索结果
    result = retrieve(question, chunks, vectors, model, k)
    # 2. 创建空列表 texts
    texts = []
    # 3. 使用 for 循环提取原始文本
    for chunk, score in result:
        texts.append(chunk)
    # 4. 使用 join() 拼接 context
    context = "\n\n".join(texts)
    # 5. 调用 build_prompt() 构建 prompt
    prompt=build_prompt(question, context)
    # 6. 调用 generate_answer() 生成回答
    answer = generate_answer(prompt)
    # 7. 返回两个结果
    return answer, result
