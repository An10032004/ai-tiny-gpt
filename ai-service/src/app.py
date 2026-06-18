from fastapi import FastAPI

from schemas import (
    ChatRequest,
    ChatResponse
)

from ai_model import (
    generate_answer
)

app = FastAPI()
@app.post(
    "/chat",
    response_model=ChatResponse
)
def chat(
    request: ChatRequest
):

    answer = generate_answer(
        request.message
    )

    return ChatResponse(
        answer=answer
    )