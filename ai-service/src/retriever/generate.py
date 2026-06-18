from embedding.rag import retrieve_context

def build_prompt(question: str):

    context = retrieve_context(
        question
    )

    prompt = f"""
Context:
{context}

Question:
{question}

Answer:
"""

    return prompt