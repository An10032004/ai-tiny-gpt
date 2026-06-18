from retriever.generate import build_prompt
from llm.ai_model import generate_answer

question = "Dependency Injection là gì"

prompt = build_prompt(
    question
)

answer = generate_answer(
    prompt
)

print(answer)