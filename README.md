# Project 42: Question Answering with BERT

This project demonstrates **Extractive Question Answering** utilizing a pre-trained **DistilBERT** model from Hugging Face's TensorFlow integration, fine-tuned on the SQuAD (Stanford Question Answering Dataset) v1.1.

## Core Concepts

### 1. Extractive Question Answering
Extractive Question Answering (QA) is the task of extracting a continuous span of words from a given context paragraph that directly answers a user's question. Unlike generative models (which write responses from scratch), extractive models find the precise index start and end points of the answer within the source text.

### 2. How the BERT QA Model Works
A SQuAD-finetuned BERT model processes a concatenated token sequence:
`[CLS] Question [SEP] Context [SEP]`
The model outputs two logits for each token in the context:
* **Start Logit**: The score of the token being the start of the answer span.
* **End Logit**: The score of the token being the end of the answer span.
By taking the softmax of these logits, we find the tokens that represent the highest probability span:
$$\text{Confidence Score} = P(\text{start\_idx}) \times P(\text{end\_idx})$$

### 3. DistilBERT Efficiency
`distilbert-base-cased-distilled-squad` is a distilled version of BERT-base. It has ~40% fewer parameters (~66M parameters) and runs ~60% faster, while retaining ~97% of BERT's SQuAD performance. It includes native TensorFlow weights (`tf_model.h5`), making it compatible with TensorFlow 2 without needing PyTorch conversion.

---

## Setup & Running Instructions

### 1. Install Dependencies
Make sure you have `transformers` and `tensorflow` installed. If you completed Project 40/41, these packages are already available:
```powershell
pip install transformers tensorflow matplotlib
```

### 2. Run the QA Pipeline
Execute the Python script:
```powershell
python main.py
```

### 3. Expected Outputs
* **Terminal Logs**: Detailed output showing each question, the extracted answer, span index locations, and the model's confidence score.
* **`bert_qa_results.png`**: An analytical visualization containing the context paragraph with distinct highlighted answers and a table summarizing SQuAD extraction stats.
