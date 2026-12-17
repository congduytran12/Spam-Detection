"""Gradio demo for the fine-tuned RoBERTa spam detector.

    pip install gradio transformers torch
    python app.py --model path/to/saved_model            # local only
    python app.py --model path/to/saved_model --share    # temporary public link

The model folder is the one written by notebooks/train_colab.ipynb (SAVE_DIR).
It can also be a Hugging Face model id. The MODEL_DIR environment variable sets the default.
"""
import argparse
import os

try:
    import spaces  # Hugging Face ZeroGPU; must be imported before torch
    gpu = spaces.GPU(duration=15)
except ImportError:  # local runs and Colab
    def gpu(fn):
        return fn

import gradio as gr
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MAX_LEN = 256  # same as training

EXAMPLES = [
    ["Congratulations! You have won a $1000 gift card. Click http://bit.ly/claim now to receive your prize.", 0.5],
    ["Hey, are we still meeting for lunch tomorrow at 12?", 0.5],
    ["URGENT: your account has been suspended. Verify your password here to restore access.", 0.5],
    ["Can you send me the slides from this morning's meeting?", 0.5],
]


def build(model_dir):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device).eval()

    @gpu
    @torch.no_grad()
    def predict(message, threshold):
        text = " ".join((message or "").split())  # same whitespace cleanup as the training data
        if not text:
            return "Type a message first.", None
        enc = tokenizer(text, truncation=True, max_length=MAX_LEN, return_tensors="pt").to(device)
        spam = torch.softmax(model(**enc).logits.float(), dim=-1)[0, 1].item()
        verdict = "SPAM" if spam >= threshold else "Not spam"
        return f"{verdict} (spam probability {spam:.1%}, threshold {threshold:.2f})", {"spam": spam, "ham": 1 - spam}

    with gr.Blocks(title="Spam detector") as demo:
        gr.Markdown("# Spam detector\nRoBERTa-base fine-tuned on English SMS, Telegram and email messages. "
                    "Accuracy is much lower on kinds of messages it was not trained on.")
        message = gr.Textbox(label="Message", lines=5, placeholder="Paste an English message here")
        threshold = gr.Slider(0.05, 0.95, value=0.5, step=0.01, label="Spam threshold",
                              info="Raise it to flag fewer legitimate messages, lower it to miss less spam.")
        button = gr.Button("Check", variant="primary")
        verdict = gr.Textbox(label="Result", interactive=False)
        probs = gr.Label(label="Probabilities")
        button.click(predict, [message, threshold], [verdict, probs])
        gr.Examples(EXAMPLES, [message, threshold])

    return demo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get("MODEL_DIR", "spam-roberta"))
    ap.add_argument("--share", action="store_true", help="create a temporary public link")
    args = ap.parse_args()
    build(args.model).launch(share=args.share)


if __name__ == "__main__":
    main()
