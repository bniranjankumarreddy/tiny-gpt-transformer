import torch
import torch.nn.functional as F

import config
from model import CharTokenizer, TinyGPT


@torch.no_grad()
def generate(model, tokenizer, prompt, length=300, temperature=0.8, top_k=20):
    ids = tokenizer.encode(prompt) or tokenizer.encode("\n")

    for _ in range(length):
        context = torch.tensor([ids[-config.BLOCK_SIZE :]], device=config.DEVICE)
        logits = model(context)[0, -1] / temperature
        values, indices = torch.topk(logits, min(top_k, tokenizer.vocab_size))
        next_id = indices[torch.multinomial(F.softmax(values, dim=-1), 1)]
        ids.append(next_id.item())

    return tokenizer.decode(ids)


def main():
    with open(config.DATA_PATH, encoding="utf-8") as f:
        tokenizer = CharTokenizer(f.read())

    model = TinyGPT(tokenizer.vocab_size).to(config.DEVICE)
    model.load_state_dict(torch.load(config.MODEL_PATH, map_location=config.DEVICE))
    model.eval()

    while True:
        prompt = input("\nPrompt (or 'quit'): ")
        if prompt.lower() == "quit":
            break
        print(generate(model, tokenizer, prompt))


if __name__ == "__main__":
    main()
