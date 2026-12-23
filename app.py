"""Gradio demo for the fine-tuned RoBERTa spam detector.

    pip install gradio transformers torch langdetect langid
    python app.py --model path/to/saved_model            # local only
    python app.py --model path/to/saved_model --share    # temporary public link

The model folder is the one written by notebooks/train_colab.ipynb (SAVE_DIR).
It can also be a Hugging Face model id. The MODEL_DIR environment variable sets the default.
langdetect and langid are optional: they let the demo warn about messages that are not English (language.py).
"""
import argparse
import os

try:
    import spaces  # Hugging Face ZeroGPU; must be imported before torch
    gpu = spaces.GPU(duration=15)
except ImportError:  # local runs and Colab
    def gpu(fn):
        return fn

import batch
import explain
import gradio as gr
import language
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MAX_LEN = 256  # same as training

EXAMPLES = [
    "Congratulations! You have won a $1000 gift card. Click http://bit.ly/claim now to receive your prize.",
    "Hey, are we still meeting for lunch tomorrow at 12?",
    "URGENT: your account has been suspended. Verify your password here to restore access.",
    "Can you send me the slides from this morning's meeting?",
    "Chúc mừng! Bạn đã trúng thưởng 1000$. Nhấn vào liên kết để nhận quà ngay.",  # not English: shows the language warning
]


def build(model_dir):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    detectors = language.default_detectors()
    if not detectors:
        print("langdetect and langid are not both installed: only messages in non-Latin scripts get the language warning.")
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device).eval()

    @gpu
    @torch.no_grad()
    def predict(message, threshold):
        text = " ".join((message or "").split())  # same whitespace cleanup as the training data
        if not text:
            return "### Type or paste a message first", None
        enc = tokenizer(text, truncation=True, max_length=MAX_LEN, return_tensors="pt").to(device)
        spam = torch.softmax(model(**enc).logits.float(), dim=-1)[0, 1].item()
        if spam >= threshold:
            verdict = '### <span style="color:#dc2626">🚫 Spam</span>'
        else:
            verdict = '### <span style="color:#16a34a">✅ Not spam</span>'
        detail = f"Spam probability {spam:.1%}; the threshold is {threshold:.2f}."
        note = language.warning(text, detectors)  # the model only knows English
        return f"{verdict}\n\n{detail}" + (f"\n\n{note}" if note else ""), {"spam": spam, "ham": 1 - spam}

    @torch.no_grad()
    def spam_probabilities(texts, size=16):
        probs = []
        for i in range(0, len(texts), size):
            enc = tokenizer(texts[i:i + size], truncation=True, max_length=MAX_LEN, padding=True,
                            return_tensors="pt").to(device)
            probs += torch.softmax(model(**enc).logits.float(), dim=-1)[:, 1].tolist()
        return probs

    @gpu
    def check_file(path, threshold):
        return batch.run_file(path, spam_probabilities, threshold,
                              foreign=lambda message: language.foreign(message, detectors)[0])

    @gpu
    def explain_message(message):
        text = " ".join((message or "").split())
        if not text:
            return "### Type or paste a message first", []
        pairs, truncated = explain.word_impacts(text, spam_probabilities)
        return explain.summary(pairs, truncated), explain.highlight(pairs)

    with gr.Blocks(title="Spam detector") as demo:
        gr.Markdown("# Spam detector\nRoBERTa-base fine-tuned on English SMS, Telegram and email messages. "
                    "Accuracy is much lower on kinds of messages it was not trained on.")
        message = gr.Textbox(label="Message", lines=5, placeholder="Paste an English message here")
        threshold = gr.Slider(0.05, 0.95, value=0.5, step=0.01, label="Spam threshold",
                              info="Raise it to flag fewer legitimate messages, lower it to miss less spam.")
        button = gr.Button("Check", variant="primary")
        verdict = gr.Markdown("### Result appears here", label="Result")
        probs = gr.Label(label="Probabilities")
        button.click(predict, [message, threshold], [verdict, probs])
        gr.Examples(EXAMPLES, [message], label="Try an example (then press Check)")
        with gr.Accordion("Which words matter?", open=False):
            gr.Markdown("Takes each word out in turn and measures how much the message's spam score changes (as odds, so even a message "
                        "that is 99.9%% spam shows its key words). Red words push "
                        "towards spam, green words towards not spam. It shows what the model reacts to; it is a hint, "
                        "not a proof. Messages longer than %d words are explained for their first words only." % explain.MAX_WORDS)
            explain_button = gr.Button("Explain the message above")
            explain_summary = gr.Markdown()
            explain_words = gr.HighlightedText(label="Words", combine_adjacent=False, show_legend=True,
                                               color_map=explain.COLORS)
            explain_button.click(explain_message, [message], [explain_summary, explain_words])
        with gr.Accordion("Check many messages at once", open=False):
            gr.Markdown("Upload a CSV with a `message` column, or a text file with one message per line "
                        "(up to %d messages). The threshold above applies; the result can be downloaded as CSV."
                        % batch.MAX_MESSAGES)
            file = gr.File(label="Messages (.csv or .txt)", file_types=[".csv", ".txt"])
            file_button = gr.Button("Check the file")
            file_summary = gr.Markdown()
            table = gr.Dataframe(headers=list(batch.FIELDS), interactive=False, wrap=True)
            download = gr.File(label="Result (CSV)")
            file_button.click(check_file, [file, threshold], [file_summary, table, download])

    return demo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get("MODEL_DIR", "spam-roberta"))
    ap.add_argument("--share", action="store_true", help="create a temporary public link")
    args = ap.parse_args()
    build(args.model).launch(share=args.share)


if __name__ == "__main__":
    main()
