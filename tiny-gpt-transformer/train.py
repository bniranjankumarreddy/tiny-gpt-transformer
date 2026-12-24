import torch
import torch.nn.functional as F

import config
from model import CharTokenizer, TinyGPT


def get_batch(data):
    starts = torch.randint(0, len(data) - config.BLOCK_SIZE - 1, (config.BATCH_SIZE,))
    x = torch.stack([data[s : s + config.BLOCK_SIZE] for s in starts])
    y = torch.stack([data[s + 1 : s + config.BLOCK_SIZE + 1] for s in starts])
    return x.to(config.DEVICE), y.to(config.DEVICE)


def compute_loss(model, data):
    x, y = get_batch(data)
    logits = model(x)
    return F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))


@torch.no_grad()
def validate(model, data, batches=50):
    model.eval()
    loss = sum(compute_loss(model, data).item() for _ in range(batches)) / batches
    model.train()
    return loss


def main():
    torch.manual_seed(config.SEED)

    with open(config.DATA_PATH, encoding="utf-8") as f:
        text = f.read()

    tokenizer = CharTokenizer(text)
    data = torch.tensor(tokenizer.encode(text), dtype=torch.long)
    split = int(0.9 * len(data))
    train_data, val_data = data[:split], data[split:]

    model = TinyGPT(tokenizer.vocab_size).to(config.DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.LR)
    print(f"device: {config.DEVICE}, params: {sum(p.numel() for p in model.parameters()):,}")

    for step in range(1, config.STEPS + 1):
        loss = compute_loss(model, train_data)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step == 1 or step % config.EVAL_EVERY == 0:
            val_loss = validate(model, val_data)
            print(f"step {step}: train {loss.item():.3f}, val {val_loss:.3f}")

    torch.save(model.state_dict(), config.MODEL_PATH)
    print(f"saved to {config.MODEL_PATH}")


if __name__ == "__main__":
    main()
