# tiny-gpt-transformer

A small GPT-style transformer written in PyTorch. It learns from Shakespeare and generates text one character at a time.

I built this to understand how self-attention works, so the attention layers are written by hand instead of using `nn.Transformer`.

## Run

```
pip install -r requirements.txt
python train.py
python generate.py
```

A GPU is recommended for training.

## Model

4 layers, 4 heads, embedding size 128, context of 128 characters, 809,793 parameters.

## Results

After 5000 steps: train loss 1.417, validation loss 1.584.

```
ROMEO:
Be sorrow but water that stand hath she drawn:
Yet is the three instruction that is for the name:
Let no give so divine to us not be deead?
```

It picks up the play format and many words, but the sentences often don't make sense.

## Credits

Written with help from Claude. Data is Tiny Shakespeare from [char-rnn](https://github.com/karpathy/char-rnn).
