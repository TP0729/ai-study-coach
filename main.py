"""AI Study Coach

根据用户输入的学习内容，生成结构化学习分析和复习建议。
"""

from __future__ import annotations

import ollama


MODEL_NAME = "qwen2.5:0.5b"


def build_prompt(study_content: str) -> str:
    """构建学习分析提示词。"""
    return f"""
你是一名考研学习教练。

学生今天学习内容：

{study_content}

请输出：

1. 核心知识点
2. 学习难点
3. 易错点
4. 明天建议复习什么

要求：

内容简洁清晰。
""".strip()


def analyze_study_content(study_content: str) -> str:
    """调用本地模型生成学习分析。"""
    prompt = build_prompt(study_content)
    response = ollama.chat(
        model=MODEL_NAME,
        messages=[
            {
                "role": "user",
                "content": prompt,
            }
        ],
    )
    return response["message"]["content"].strip()


def main() -> None:
    """程序入口。"""
    study_content = input("今天学了什么：").strip()
    if not study_content:
        print("学习内容不能为空。")
        return

    print("\n学习分析：")
    print(analyze_study_content(study_content))


if __name__ == "__main__":
    main()
