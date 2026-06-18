
from pathlib import Path
from transformers import GPT2LMHeadModel
from transformers import AutoTokenizer

BASE_DIR = Path(__file__).resolve().parent

MODEL_DIR = BASE_DIR.parent.parent / "model"

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_DIR
)

model = GPT2LMHeadModel.from_pretrained(
    MODEL_DIR
)
def generate_answer(prompt: str):

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=150
    )

    outputs = model.generate(
        **inputs,
        max_new_tokens=30,
        do_sample=True,
        temperature=0.8,
        top_k=50,
        top_p=0.95
    )

    return tokenizer.decode(
        outputs[0],
        skip_special_tokens=True
    )
