import os
# Suppress TensorFlow warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from transformers import AutoTokenizer, TFAutoModelForQuestionAnswering

def main():
    print("====================================================")
    print("Project 42: Question Answering with BERT")
    print("Goal: Extractive Question Answering on a Context Passage")
    print("====================================================\n")

    # 1. Define Context and Questions
    context = (
        "TensorFlow is an open-source library developed by the Google Brain team for numerical computation "
        "and large-scale machine learning. It was released under the Apache 2.0 open-source license in November 2015. "
        "TensorFlow supports execution on CPUs, GPUs, and TPUs (Tensor Processing Units) across desktop, mobile, "
        "and cloud environments. Its modern API is Keras, which provides high-level components to build and train "
        "deep neural networks. The library utilizes computation graphs where nodes represent mathematical operations "
        "and edges represent tensors (multidimensional data arrays) communicated between them."
    )

    questions = [
        "Who developed TensorFlow?",
        "When was TensorFlow released?",
        "What license was it released under?",
        "What hardware does TensorFlow support execution on?",
        "What is the modern API of TensorFlow?"
    ]

    print("--- Context Passage ---")
    print(context)
    print("-----------------------\n")

    # 2. Load Model and Tokenizer
    model_name = "distilbert-base-cased-distilled-squad"
    print(f"Loading tokenizer for {model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    print(f"Loading model weights for {model_name} (TensorFlow)...")
    model = TFAutoModelForQuestionAnswering.from_pretrained(model_name, use_safetensors=False)
    print("Model loaded successfully!\n")

    # 3. Answer Questions Extractively
    qa_results = []
    
    for idx, q in enumerate(questions):
        print(f"Question {idx+1}: \"{q}\"")
        
        # Tokenize question and context together
        # return_offsets_mapping=True maps token indices back to character spans in the original strings
        inputs = tokenizer(q, context, return_tensors="tf", return_offsets_mapping=True)
        input_ids = inputs["input_ids"]
        offset_mapping = inputs["offset_mapping"][0].numpy()
        
        # Forward pass through model to get logits (exclude offset_mapping from model call)
        model_inputs = {k: v for k, v in inputs.items() if k != "offset_mapping"}
        outputs = model(model_inputs)
        start_logits = outputs.start_logits[0].numpy()
        end_logits = outputs.end_logits[0].numpy()
        
        # Identify sequence IDs to distinguish question tokens (0) from context tokens (1)
        # We only extract answers from the context segment
        seq_ids = inputs.sequence_ids(0)
        context_mask = [1 if val == 1 else 0 for val in seq_ids]
        
        # Zero out logits for non-context tokens (special tokens and question tokens)
        masked_start_logits = start_logits * context_mask - 1e9 * (1 - np.array(context_mask))
        masked_end_logits = end_logits * context_mask - 1e9 * (1 - np.array(context_mask))
        
        # Softmax probabilities to calculate confidence
        start_probs = tf.nn.softmax(masked_start_logits).numpy()
        end_probs = tf.nn.softmax(masked_end_logits).numpy()
        
        # Get indices of highest probability span
        start_idx = np.argmax(masked_start_logits)
        end_idx = np.argmax(masked_end_logits)
        
        confidence = start_probs[start_idx] * end_probs[end_idx]
        
        # Extract span using offset mappings (ensures exact string slice from original context)
        if end_idx >= start_idx:
            start_char = offset_mapping[start_idx][0]
            end_char = offset_mapping[end_idx][1]
            answer = context[start_char:end_char].strip()
        else:
            answer = "Unable to extract answer span."
            confidence = 0.0
            
        print(f"Extracted Answer: \"{answer}\"")
        print(f"Confidence: {confidence:.2%}\n")
        
        qa_results.append({
            "question": q,
            "answer": answer,
            "confidence": confidence,
            "start_char": start_char if end_idx >= start_idx else 0,
            "end_char": end_char if end_idx >= start_idx else 0
        })

    # 4. Generate Visual Highlighting Panel
    print("Generating QA highlight panel...")
    fig = plt.figure(figsize=(15, 6))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.2, 1.8])

    # Left Panel: Context Document Viewer
    ax_doc = fig.add_subplot(gs[0])
    ax_doc.axis('off')
    ax_doc.set_xlim(0, 10)
    ax_doc.set_ylim(0, 10)

    # Document border container
    doc_bg = plt.Rectangle((0, 0), 10, 10, fill=True, color='#fcfcfc', edgecolor='#bdc3c7', lw=2, zorder=1)
    ax_doc.add_patch(doc_bg)

    # Header Bar
    doc_header = plt.Rectangle((0, 8.8), 10, 1.2, fill=True, color='#2c3e50', zorder=2)
    ax_doc.add_patch(doc_header)
    ax_doc.text(5, 9.4, "Source Document Viewer", color='white', fontsize=12, fontweight='bold', ha='center', va='center', zorder=3)

    # Format and wrap context paragraph text nicely
    wrapped_context = (
        "TensorFlow is an open-source library developed by the\n"
        "Google Brain team for numerical computation and large-scale\n"
        "machine learning. It was released under the Apache 2.0\n"
        "open-source license in November 2015.\n\n"
        "TensorFlow supports execution on CPUs, GPUs, and TPUs\n"
        "(Tensor Processing Units) across desktop, mobile, and\n"
        "cloud environments.\n\n"
        "Its modern API is Keras, which provides high-level\n"
        "components to build and train deep neural networks.\n"
        "The library utilizes computation graphs where nodes represent\n"
        "mathematical operations and edges represent tensors."
    )
    ax_doc.text(0.5, 4.3, wrapped_context, fontsize=10, fontweight='semibold', color='#34495e', va='center', linespacing=1.6, zorder=3)

    # Right Panel: Extracted Knowledge Base Cards
    ax_cards = fig.add_subplot(gs[1])
    ax_cards.axis('off')
    ax_cards.set_xlim(0, 10)
    ax_cards.set_ylim(0, 10)

    # Knowledge Header
    kb_header = plt.Rectangle((0, 8.8), 10, 1.2, fill=True, color='#16a085', zorder=2)
    ax_cards.add_patch(kb_header)
    ax_cards.text(5, 9.4, "BERT Extracted Knowledge Base", color='white', fontsize=12, fontweight='bold', ha='center', va='center', zorder=3)

    y_pos = 7.7
    colors = ["#e8f8f5", "#ebf5fb", "#fef9e7", "#f4ecf7", "#fdf2e9"]
    border_colors = ["#1abc9c", "#3498db", "#f1c40f", "#9b59b6", "#e67e22"]
    
    for i, res in enumerate(qa_results):
        # Card Background box
        card_bg = plt.Rectangle((0.2, y_pos - 1.2), 9.6, 1.1, fill=True, color=colors[i], edgecolor=border_colors[i], lw=1.5, zorder=2)
        ax_cards.add_patch(card_bg)
        
        # Question text
        ax_cards.text(0.5, y_pos - 0.3, f"Q: {res['question']}", fontsize=10, fontweight='bold', color='#2c3e50', zorder=3)
        
        # Extracted Answer text inside a small highlighted region
        ax_cards.text(0.5, y_pos - 0.7, f"Answer: {res['answer']}", fontsize=9.5, fontweight='bold', color='#111111', zorder=3)
        
        # Confidence score display
        conf_str = f"Confidence: {res['confidence']:.2%}"
        ax_cards.text(9.4, y_pos - 0.7, conf_str, ha='right', fontsize=9, fontweight='semibold', color='#566573', zorder=3)
        
        # Confidence progress bar
        bar_len = 8.8 * res['confidence']
        bg_bar = plt.Rectangle((0.5, y_pos - 1.05), 9.0, 0.08, fill=True, color='#d5dbdb', zorder=3)
        val_bar = plt.Rectangle((0.5, y_pos - 1.05), bar_len, 0.08, fill=True, color=border_colors[i], zorder=4)
        ax_cards.add_patch(bg_bar)
        ax_cards.add_patch(val_bar)
        
        y_pos -= 1.45

    plt.tight_layout()
    output_filename = "bert_qa_results.png"
    plt.savefig(output_filename, bbox_inches='tight', dpi=150)
    plt.close()
    
    print(f"Success! Visual results dashboard saved as '{output_filename}'.")
    print("====================================================")

if __name__ == "__main__":
    main()
