# Intelligent Customer Support Ticket Classification & Routing System

An NLP-based customer support intent classification system that automatically understands customer queries and predicts the most relevant support intent using a **Multi-Head Attention Deep Learning model**.

## 📌 Project Overview

Customer-support platforms receive many natural-language queries related to orders, payments, refunds, invoices, delivery, subscriptions, account issues, and other services.

This project uses **Natural Language Processing (NLP)** and **Deep Learning with Multi-Head Attention** to:

- Understand customer queries
- Convert text into numerical sequences
- Learn relationships between words using attention
- Classify queries into predefined support intents
- Provide a confidence score
- Support automated customer-support routing workflows

### End-to-End Flow

```text
Customer Query
      ↓
Text Preprocessing
      ↓
Tokenization
      ↓
Padding
      ↓
Embedding
      ↓
Multi-Head Self-Attention
      ↓
Global Average Pooling
      ↓
Dense Layer
      ↓
Softmax Classification
      ↓
Predicted Intent + Confidence
```

## 🎯 Objectives

1. Build an automated customer-support intent classification system.
2. Process natural-language customer queries using NLP.
3. Convert text into numerical representations for deep learning.
4. Use Multi-Head Attention to capture relationships between words.
5. Classify queries into **27 predefined intents**.
6. Provide a confidence score for predictions.
7. Build a Streamlit interface for interactive prediction.

## 📊 Dataset

Dataset:

`Sample_Customer_Support_Training_Dataset.csv`

| Property | Value |
|---|---:|
| Rows | 26,872 |
| Columns | 5 |
| Unique Intents | 27 |
| Categories | 11 |
| Duplicate Rows | 0 |
| Missing Values | 0 |

### Dataset Columns

| Column | Description |
|---|---|
| `flags` | Dataset flag information |
| `instruction` | Customer query/input text |
| `category` | Broad support category |
| `intent` | Target classification label |
| `response` | Example customer-support response |

The model uses **`instruction`** as the input and **`intent`** as the target.

## 🧹 Data Preparation

The project prepares the customer-support text for deep learning using:

- Text preprocessing
- Label encoding
- Tokenization
- Sequence conversion
- Padding/truncation

The target intents are converted to numerical labels using `LabelEncoder`.

## 🔤 Tokenization

The project uses the Keras `Tokenizer` with:

- `num_words = 20,000`
- `oov_token = "<OOV>"`

Sequences are padded/truncated to:

```text
MAX_LEN = 50
```

Padding and truncation use `post`.

> **Important:** The exact tokenizer used during training must be reused during Streamlit inference. Do not create a new tokenizer because its word-to-index mapping can be different.

## 🧠 Multi-Head Attention Model

The final application uses a **Multi-Head Attention model, not BERT**.

### Architecture

```text
Input Sequence
      ↓
Embedding
      ↓
Multi-Head Attention
      ↓
Global Average Pooling
      ↓
Dense (64, ReLU)
      ↓
Dropout (0.3)
      ↓
Dense (27, Softmax)
      ↓
Intent Prediction
```

### Model Configuration

| Component | Configuration |
|---|---|
| Input length | 50 |
| Vocabulary | Up to 20,000 words |
| Embedding dimension | 128 |
| Attention heads | 4 |
| Key dimension | 32 |
| Pooling | Global Average Pooling 1D |
| Dense layer | 64 neurons |
| Activation | ReLU |
| Dropout | 0.3 |
| Output classes | 27 |
| Output activation | Softmax |

## 🔍 Why Multi-Head Attention?

Multi-Head Attention allows the model to learn relationships between words in the same query.

For example:

```text
"I want to cancel my order"
```

The model can learn relationships such as:

```text
cancel ↔ order
```

Different attention heads can learn different relationships within the same sentence.

## 🧩 Global Average Pooling

After Multi-Head Attention, the model has contextual representations for multiple token positions.

**Global Average Pooling 1D** summarizes those token-level representations into a single fixed-size vector before classification.

```text
Attention Output
(sequence × features)
        ↓
Global Average Pooling
        ↓
Fixed-size feature vector
```

## 🏋️ Model Training

Training configuration:

- Validation split: `20%`
- Batch size: `32`
- Maximum epochs: `20`
- Early stopping
- Best-model checkpointing
- Validation loss monitoring

The best model is saved as:

```text
models/best_multi_head_attention.keras
```

## 📈 Evaluation

The notebook evaluates the best saved model using:

- Test loss
- Test accuracy

A traditional **TF-IDF + Logistic Regression** baseline is also included and achieved approximately:

- Accuracy: **97.26%**
- Weighted F1-score: **97.28%**

These values are used as a baseline reference.

> Multi-Head Attention performance should be reported using the actual evaluation output from the trained model rather than assuming a value.

## 💻 Streamlit Application

The Streamlit application allows a user to enter a customer-support query and receive:

- Predicted intent
- Confidence score
- Support classification information

### Application Flow

```text
Enter Customer Query
        ↓
Preprocess Text
        ↓
Load Training Tokenizer
        ↓
Convert Text to Sequence
        ↓
Pad to 50 Tokens
        ↓
Load Multi-Head Attention Model
        ↓
Predict Probabilities
        ↓
Select Highest-Probability Intent
        ↓
Display Intent + Confidence
```

### Example

```text
Input:
I want to cancel my order

Output:
Predicted Intent: cancel_order
Confidence: <model prediction>
```

## 📁 Recommended Project Structure

```text
Customer-Support-Intent-Classification/
│
├── data/
│   └── Sample_Customer_Support_Training_Dataset.csv
│
├── models/
│   ├── best_multi_head_attention.keras
│   ├── multi_head_tokenizer.pkl
│   └── multi_head_label_encoder.pkl
│
├── Customer_Analysis.ipynb
├── app.py
├── requirements.txt
└── README.md
```

## 💾 Required Model Files

The Streamlit application requires:

```text
models/
├── best_multi_head_attention.keras
├── multi_head_tokenizer.pkl
└── multi_head_label_encoder.pkl
```

The tokenizer and label encoder must be the same objects used during training.

## 💾 Save Tokenizer and Label Encoder

The notebook creates these objects during training. Save them for reuse in Streamlit:

```python
import pickle

with open("models/multi_head_tokenizer.pkl", "wb") as f:
    pickle.dump(tokenizer, f)

with open("models/multi_head_label_encoder.pkl", "wb") as f:
    pickle.dump(label_encoder, f)
```

Run this after the tokenizer and label encoder have been fitted.

## 📦 Installation

Install the required packages:

```bash
pip install tensorflow streamlit pandas numpy scikit-learn
```

Or:

```bash
pip install -r requirements.txt
```

## ▶️ Run the Streamlit Application

From the project directory:

```bash
streamlit run app.py
```

## 🧪 Example Customer Queries

```text
I want to cancel my order
```

```text
How can I check my invoice?
```

```text
I want to speak to a customer service representative
```

```text
What payment methods do you accept?
```

```text
Where is my order?
```

## 🧰 Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- TensorFlow / Keras
- NLP
- Multi-Head Attention
- Deep Learning
- Streamlit
- Jupyter Notebook

## 🏗️ Project Architecture

```text
                  Customer Query
                        │
                        ▼
               Text Preprocessing
                        │
                        ▼
                  Tokenization
                        │
                        ▼
                    Padding
                 MAX_LEN = 50
                        │
                        ▼
                   Embedding
                  128 Dimensions
                        │
                        ▼
            Multi-Head Self-Attention
                  4 Attention Heads
                        │
                        ▼
          Global Average Pooling 1D
                        │
                        ▼
                  Dense Layer
                  64 Neurons
                        │
                        ▼
                    Dropout
                      0.3
                        │
                        ▼
               Softmax Classifier
                   27 Intents
                        │
                        ▼
             Intent + Confidence
                        │
                        ▼
             Support Routing Workflow
```

## 🌐 Business Use Case

The system can act as an initial classification layer in a customer-support platform.

Example:

```text
Customer:
"I need help cancelling my purchase"

        ↓

Predicted Intent:
cancel_order

        ↓

Category:
ORDER

        ↓

Support Workflow:
Order Cancellation
```

This can reduce manual ticket classification and help route customer queries toward the appropriate support workflow.

## ⚠️ Limitations

- The model is trained on a predefined set of customer-support intents.
- Unseen intents may be classified as the closest known intent.
- Similar intents can be difficult to distinguish.
- Prediction quality depends on training data and preprocessing.
- The model is domain-specific.
- Confidence scores should not automatically be treated as certainty.

## 🚀 Future Scope

- Multilingual customer-support classification
- Human-in-the-loop review for low-confidence predictions
- Continuous learning from new support tickets
- Automatic ticket routing
- CRM/help-desk integration
- Context-aware conversation handling
- Retrieval-Augmented Generation (RAG)
- LLM integration for response generation
- Zero-shot and few-shot intent classification

## 👨‍💻 Project Information

**Project:** Intelligent Customer Support Ticket Classification & Routing System

**Primary Model:** Multi-Head Attention

**Task:** Multi-Class Customer Intent Classification

**Number of Intents:** 27

**Dataset Size:** 26,872 records

**Application:** Streamlit

**Notebook:** `Customer_Analysis.ipynb`

## 📌 Interview Explanation

> "This project is an NLP-based customer-support intent classification system. I used customer queries as the input and classified them into 27 predefined intents. The text was tokenized and padded to a maximum sequence length of 50. The final deep-learning model uses an Embedding layer followed by Multi-Head Self-Attention, Global Average Pooling, Dense and Dropout layers, and a Softmax output layer. The trained model is integrated with Streamlit so users can enter a customer query and receive the predicted intent along with its confidence score."

## 📄 License

This project is intended for educational, portfolio, and demonstration purposes.
