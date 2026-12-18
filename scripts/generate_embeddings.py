# scripts/generate_embeddings.py
import os
import pandas as pd
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModel
from tqdm import tqdm

def generate_embeddings():
    csv_path = os.path.join("data", "master_registry", "medicines.csv")
    output_path = os.path.join("data", "master_registry", "sapbert_embeddings.npy")

    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Database not found at {csv_path}")

    # Set compute device (MPS for Apple Silicon M1, CUDA for Nvidia, fallback to CPU)
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    print(f"[+] Using compute device: {device}")

    # Load SapBERT
    model_id = "cambridgeltl/SapBERT-from-PubMedBERT-fulltext"
    print(f"[+] Loading model and tokenizer: {model_id}...")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModel.from_pretrained(model_id).to(device)
    model.eval()

    # Load dataset
    df = pd.read_csv("data/master_registry/medicines.csv")
    
    # ---------------------------------------------------------
    # UPDATED: Use the original Kaggle column 'product_name'
    # Drop rows where the name is missing to prevent AI crashes
    # ---------------------------------------------------------
    df = df.dropna(subset=['product_name'])
    brand_names = df["product_name"].astype(str).tolist()
    
    print(f"[+] Processing {len(brand_names)} records from medicines.csv...")

    batch_size = 64
    all_embeddings = []

    with torch.no_grad():
        for i in tqdm(range(0, len(brand_names), batch_size), desc="Vectorizing"):
            batch = brand_names[i : i + batch_size]
            inputs = tokenizer(
                batch,
                padding=True,
                truncation=True,
                return_tensors="pt",
                max_length=64
            ).to(device)

            outputs = model(**inputs)
            # Extract [CLS] token representation (index 0)
            cls_embeddings = outputs.last_hidden_state[:, 0, :]
            all_embeddings.append(cls_embeddings.cpu().numpy())

    # Concatenate all batches and save as a single NumPy array
    final_matrix = np.vstack(all_embeddings)
    np.save(output_path, final_matrix)
    print(f"[✓] Successfully saved embedding matrix of shape {final_matrix.shape} to {output_path}")

if __name__ == "__main__":
    generate_embeddings()