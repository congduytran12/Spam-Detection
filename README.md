# RoBERTa-based SMS Spam Detection

[![lint](https://github.com/congduytran12/Spam-Detection/actions/workflows/lint.yml/badge.svg)](https://github.com/congduytran12/Spam-Detection/actions/workflows/lint.yml)

Spam messages often contain harmful links or phishing scams, posing serious risks to organizations and their users. Adopting our RoBERTa-based spam detection system can significantly strengthen an organization's security measures. This system proficiently identifies and eliminates spam messages, providing an additional security layer that protects organizations from potential financial losses, legal issues, and damage to their reputation.

## Dataset
The dataset consists of messages labeled by spam or ham (not spam), merged from 3 data sources:
1.	SMS Spam Collection https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset
2.	Telegram Spam Ham https://huggingface.co/datasets/thehamkercat/telegram-spam-ham/tree/main
3.	Enron Spam:  https://huggingface.co/datasets/SetFit/enron_spam/tree/main (only used message column and labels)

The prepare script for enron is available at https://github.com/congduytran12/Spam-Detection/tree/main/data/enron.
The prepare script for telegram is available at https://github.com/congduytran12/Spam-Detection/tree/main/data/telegram.
The data is split into 80% train, 10% validation, and 10% test sets; the scripts used to split and merge of the 3 data sources are available at https://github.com/congduytran12/Spam-Detection/tree/main/data/utils. The cleaned, deduplicated splits are generated into `data/clean/` and are not committed (see Results on deduplicated data).

### Dataset Class Distribution

Training    |  Validation     |  Testing           
:-------------------------:|:-------------------------:|:-------------------------: 
![](plots/train_set_distribution.jpg "Train / Validation Loss") Class Distribution | ![](plots/val_set_distribution.jpg "Class Distribution") Class Distribution | ![](plots/test_set_distribution.jpg "Class Distribution")  Class Distribution


## Model Architecture
The model  is fine-tuned RoBERTa base: 
roberta-base: https://huggingface.co/roberta-base

## Metrics
The plots in this section come from the original run, whose splits still contained duplicates. Current results are under [Results on deduplicated data](#results-on-deduplicated-data).

Loss    |  Accuracy      |  Precision / Recall     |    Confusion Matrix          
:-------------------------:|:-------------------------:|:-------------------------:|:-------------------------: 
![](plots/train_validation_loss.jpg "Train / Validation Loss") Train / Validation | ![](plots/validation_accuracy.jpg "Validation Accuracy") Validation | ![](plots/validation_precision_recall.jpg "Validation Precision / Recall")  Validation | ![](plots/confusion_matrix.png "confusion_matrix")  Testing Set

## Required Dependencies
- numpy
- torch
- transformers
- pandas
- tqdm
- matplotlib
- scikit-learn (TF-IDF baseline)
- gradio (only for app.py)
- langdetect and langid (only for app.py, optional: they let the demo warn about messages that are not English)


### Install
```
pip install -r requirements.txt
```

## Directory Structure
```
├─── data/          raw sources (sms, telegram, enron) and the scripts in data/utils;
│                   clean_and_split.py writes the cleaned splits to data/clean/ (not committed)
├─── notebooks/     Colab notebooks: train, demo, leave-one-source-out and threshold, deploy to Hugging Face
├─── plots/         metrics results and plots
├─── roberta-spam/  tokenizer and config files of the trained model (the weights are not in the repository)
├─── utils/         helper functions
├─── app.py         Gradio demo with an adjustable spam threshold and a batch check of CSV or text files
├─── batch.py       reads message files and writes the result CSV (no model needed)
├─── explain.py     word-by-word explanation of a verdict (no model needed)
├─── language.py   does a message look like English? (no model needed)
├─── tests/         pytest for batch.py, explain.py and language.py
├─── baseline.py    TF-IDF + Logistic Regression baseline
├─── demo.ipynb     notebook to train, evaluate and try the detector
├─── detector.py    SpamMessageDetector with methods train, evaluate, detect
└─── dataset.py     custom dataset class for spam messages
```

## Downloading model
To download the RoBERTa model, please follow this Google Drive link: https://drive.google.com/drive/folders/1xU3fmJUO2oHHRfa1NBr6HarM7tWeGmOk

## Running Demo
First create the cleaned splits with `python data/utils/clean_and_split.py` (they go to `data/clean/`), then open demo.ipynb. For the Gradio app, see Demo below.




## Results on deduplicated data

The three sources contain duplicated messages, so the data is now cleaned before splitting (data/utils/clean_and_split.py): 54,423 unique messages, split 43,537 train / 5,443 val / 5,443 test, stratified by source and label. No text appears in more than one split.

| Test set (5,443 messages) | TF-IDF + Logistic Regression | RoBERTa-base |
|---|---|---|
| Accuracy | 96.90% | **99.06%** |
| Precision (spam) | 96.63% | **99.02%** |
| Recall (spam) | 95.08% | **98.49%** |
| F1 (spam) | 95.85% | **98.75%** |
| PR-AUC | 99.08% | **99.73%** |

F1 by source:

| Source | Test rows | TF-IDF + LR | RoBERTa-base |
|---|---|---|---|
| Enron | 2,937 | 97.48% | 99.28% |
| SMS | 516 | 91.04% | 99.21% |
| Telegram | 1,990 | 92.69% | 97.47% |

RoBERTa confusion matrix on the test set: 3,370 ham and 2,022 spam correct, 20 false positives, 31 false negatives.

Training setup: max length 256, batch size 32, learning rate 2e-5, 4 epochs, best checkpoint chosen by validation F1 (0.9848 at epoch 3).

### Demo
app.py is a small Gradio interface with an adjustable spam threshold.
- Live demo on Hugging Face Spaces: https://huggingface.co/spaces/congduytran12/ml-demos (Spam detector tab)
- On Colab, using the model saved in Google Drive: [notebooks/demo_colab.ipynb](notebooks/demo_colab.ipynb)
- Locally: pip install gradio, then python app.py --model path/to/saved_model
- **Which words matter**: under "Which words matter?" press "Explain the message above". Every word is taken out in turn and the change in the spam score is shown, measured in log-odds so that a message the model is already 99.9% sure about still shows its key words (red words push towards spam, green towards not spam), with a one-line summary of the strongest words. This is occlusion, so it needs one extra model run per word (the first 60 words of a long message). It shows what the model reacts to, not why it was trained that way. The logic is in `explain.py`, tested without the model in `tests/test_explain.py`.
- **Language check**: the model was trained on English messages only, and for another language its verdict means little (a normal Vietnamese message was scored 60.9% spam). The demo therefore adds a warning under the verdict when the message does not look like English, and a line in the summary of a checked file saying how many messages do not. A message is reported when most of its letters are not Latin (Chinese, Russian, Arabic, ...) or when two language detectors, langdetect and langid, both name a language other than English with at least 90% confidence; messages of fewer than 4 words are not judged by the two detectors (the rule for other scripts has its own minimum of 4 letters, because Chinese and Japanese have no spaces between words). One detector alone called 2.2% of the 5,572 English messages in `data/sms/` foreign (for example "Good stuff, will do."), the two together 0.23% (13 messages, mostly slang such as "Is ur lecture over?"), and the pair found 28 of 34 non-English messages written for the tests in 15 languages, missing mostly Vietnamese typed without accents ("ban oi cho minh hoi gia san pham nay nhe"). It is a hint, not a proof. The logic is in `language.py`, tested without the model in `tests/test_language.py` (the tests with the real detectors run where both libraries are installed, and repeat the measurement above). Without both libraries only the rule for non-Latin scripts is active.
- **Many messages at once**: under "Check many messages at once" upload a CSV with a `message` column (or a text file with one message per line), up to 500 messages. The threshold above the box applies, the table shows each message with its spam probability and label, and the result can be downloaded as CSV (`message,spam_probability,label`). The reading and writing of the files is in `batch.py`, tested without the model in `tests/test_batch.py`.

### Limitations
- The model only knows English. On other languages its verdict is not meaningful, which is why the demo warns about them (see Language check above); the warning misses some messages, especially short ones and ones typed without accents.
- Some of the most confident errors look like mislabelled examples, mostly in the Telegram data.
- Scores on unseen sources are much lower than on the mixed test set (tables below).

### Unseen sources (leave-one-source-out)
Each model is trained on two sources and tested on the test split of the third. Threshold 0.5.

| Unseen source | Model | Accuracy | Precision | Recall | F1 | PR-AUC |
|---|---|---|---|---|---|---|
| Enron | TF-IDF + LR | 87.44% | 93.60% | 78.85% | 85.59% | 94.54% |
| Enron | RoBERTa-base | 90.33% | 97.84% | 81.37% | 88.85% | 98.48% |
| SMS | TF-IDF + LR | 96.12% | 78.21% | 95.31% | 85.92% | 96.24% |
| SMS | RoBERTa-base | 92.83% | 63.64% | 98.44% | 77.30% | 98.15% |
| Telegram | TF-IDF + LR | 85.23% | 76.90% | 72.79% | 74.79% | 84.19% |
| Telegram | RoBERTa-base | 79.75% | 60.25% | 96.16% | 74.08% | 91.31% |

RoBERTa has the higher PR-AUC on all three unseen sources, so it ranks messages better. At threshold 0.5, however, it flags far more legitimate SMS and Telegram messages than the baseline does. A new source therefore needs its threshold set on a labelled sample from that source.

### Decision threshold
On the mixed data, the threshold with the best validation F1 was 0.27 (0.9851 vs 0.9848 at 0.5). On test it gave F1 98.63% vs 98.75% at 0.5, so 0.5 is kept.

### Reproduce
- Baseline: python data/utils/clean_and_split.py && python baseline.py
- RoBERTa: [notebooks/train_colab.ipynb](notebooks/train_colab.ipynb) (Google Colab, T4 GPU)
- Unseen sources and threshold: [notebooks/loso_threshold_colab.ipynb](notebooks/loso_threshold_colab.ipynb) (Google Colab, T4 GPU)
