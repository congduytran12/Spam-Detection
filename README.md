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




## Baseline: TF-IDF + Logistic Regression (deduplicated data)

The numbers in this section use the leakage-free splits from data/utils/clean_and_split.py (43,537 train / 5,443 val / 5,443 test). The older RoBERTa results above were measured on splits that still contained duplicates, so the two are not directly comparable.

Reproduce with: python data/utils/clean_and_split.py && python baseline.py

| Test set | Rows | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|
| All | 5,443 | 96.90% | 96.63% | 95.08% | 95.85% |
| Enron | 2,937 | 97.65% | 99.11% | 95.90% | 97.48% |
| SMS | 516 | 97.67% | 87.14% | 95.31% | 91.04% |
| Telegram | 1,990 | 95.58% | 92.23% | 93.16% | 92.69% |

Cross-source generalisation (the tested source is left out of training):

| Tested on (unseen source) | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Enron | 87.44% | 93.60% | 78.85% | 85.59% |
| SMS | 96.12% | 78.21% | 95.31% | 85.92% |
| Telegram | 85.23% | 76.90% | 72.79% | 74.79% |

To retrain RoBERTa on the same splits, use [notebooks/train_colab.ipynb](notebooks/train_colab.ipynb).
