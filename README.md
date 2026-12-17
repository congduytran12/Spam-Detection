# RoBERTa-based SMS Spam Detection
Spam messages often contain harmful links or phishing scams, posing serious risks to organizations and their users. Adopting our RoBERTa-based spam detection system can significantly strengthen an organization's security measures. This system proficiently identifies and eliminates spam messages, providing an additional security layer that protects organizations from potential financial losses, legal issues, and damage to their reputation.

## Dataset
The dataset consists of messages labeled by spam or ham (not spam), merged from 3 data sources:
1.	SMS Spam Collection https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset
2.	Telegram Spam Ham https://huggingface.co/datasets/thehamkercat/telegram-spam-ham/tree/main
3.	Enron Spam:  https://huggingface.co/datasets/SetFit/enron_spam/tree/main (only used message column and labels)

The prepare script for enron is available at https://github.com/congduytran12/Spam-Detection/tree/main/data/enron.
The prepare script for telegram is available at https://github.com/congduytran12/Spam-Detection/tree/main/data/telegram.
The data is split into 80% train, 10% validation, and 10% test sets; the scripts used to split and merge of the 3 data sources are available at https://github.com/congduytran12/Spam-Detection/tree/main/data/utils.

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


### Install
```
pip install -r requirements.txt
```

## Directory Structure
```
├─── data/          contains csv data files
├─── plots/         contains metrics results and plots   
├─── roberta-spam   trained model weights 
├─── utils/         contains helper functions
├─── demo.ipynb     jupyter notebook ipynb file to run the demo 
├─── detector.py    SpamMessageDetector with methods train, evaluate, detect 
└─── dataset.py     custom dataset class for spam messages
```

## Downloading model
To download the RoBERTa model, please follow this Google Drive link: https://drive.google.com/drive/folders/1xU3fmJUO2oHHRfa1NBr6HarM7tWeGmOk

## Running Demo
To run the demo, please run the following file: demo.ipynb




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

### Limitations
- Some of the most confident errors look like mislabelled examples, mostly in the Telegram data.
- The TF-IDF baseline generalises noticeably worse to a source it was not trained on (table below). This test has not been run for RoBERTa yet.

| Baseline tested on an unseen source | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Enron | 87.44% | 93.60% | 78.85% | 85.59% |
| SMS | 96.12% | 78.21% | 95.31% | 85.92% |
| Telegram | 85.23% | 76.90% | 72.79% | 74.79% |

### Reproduce
- Baseline: python data/utils/clean_and_split.py && python baseline.py
- RoBERTa: [notebooks/train_colab.ipynb](notebooks/train_colab.ipynb) (Google Colab, T4 GPU)
