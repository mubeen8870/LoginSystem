from transformers import GPT2Tokenizer, GPT2LMHeadModel
import torch

# Load GPT-2 model and tokenizer
tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
model = GPT2LMHeadModel.from_pretrained("gpt2")
model.eval()

def is_password_weak_local(password: str) -> bool:
    # Keywords indicating weak password
    common_weak_patterns = ["123", "password", "admin", "qwerty", "abc", "test"]

    if any(pattern in password.lower() for pattern in common_weak_patterns):
        return True

    prompt = f"Rate the strength of this password: {password}. Is it weak or strong?"

    inputs = tokenizer.encode(prompt, return_tensors="pt")
    outputs = model.generate(inputs, max_length=50, num_return_sequences=1, do_sample=False)
    result = tokenizer.decode(outputs[0], skip_special_tokens=True).lower()

    return "weak" in result