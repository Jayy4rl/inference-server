import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_name = "Qwen/Qwen3-0.6B"

tokenizer = AutoTokenizer.from_pretrained(model_name)

model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float32)

model.eval()


def chat_bot(prompt, max_new_tokens):

    messages = [
        {
            "role": "system",
            "content": "You are a chat bot that responds very briefly, ideally in one sentence or phrase",
        },
        {"role": "user", "content": prompt},
    ]

    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
        return_tensors="pt",
    )
    token_len = inputs["input_ids"].shape[1]

    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )

        response = tokenizer.decode(outputs[0][token_len:], skip_special_tokens=True)

        return response

if __name__ == "__main__":
    while True:
        prompt = input("Enter your prompt:")

        if prompt.strip().lower() in ("exit", "quit", "end", "q"):
            break

        model_response = chat_bot(prompt, 32)

        print(model_response)
