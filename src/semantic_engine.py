# src/semantic_engine.py
import os
import numpy as np
import pandas as pd
from rapidfuzz import fuzz
import torch
from transformers import AutoModel, AutoTokenizer

class SemanticEngine:
    def __init__(
        self,
        csv_path="data/master_registry/medicines.csv",
        embeddings_path="data/master_registry/sapbert_embeddings.npy",
    ):
        # 1. Device selection (supports MPS on Apple Silicon)
        if torch.backends.mps.is_available():
            self.device = torch.device("mps")
        elif torch.cuda.is_available():
            self.device = torch.device("cuda")
        else:
            self.device = torch.device("cpu")

        print(f"[+] Initializing Semantic Engine on device: {self.device}")

        # 2. Load registry
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"Database CSV not found at {csv_path}")
        self.df = pd.read_csv(csv_path)
        self.df = self.df.dropna(subset=["product_name"]).reset_index(drop=True)
        self.product_names = self.df["product_name"].astype(str).tolist()

        # 3. Load precomputed SapBERT matrix
        if not os.path.exists(embeddings_path):
            raise FileNotFoundError(f"Embeddings matrix not found at {embeddings_path}")

        raw_matrix = np.load(embeddings_path)
        print(f"[+] Loaded database vectors: {raw_matrix.shape[0]} records ({raw_matrix.shape[1]}-D)")

        # Pre-normalize and move database vectors directly onto Apple Silicon GPU (MPS)
        raw_tensor = torch.from_numpy(raw_matrix).to(self.device).float()
        norms = torch.norm(raw_tensor, dim=1, keepdim=True)
        norms[norms == 0] = 1e-12
        self.db_tensor = raw_tensor / norms  # Shape: (N, 768) on MPS

        # 4. Load SapBERT pipeline
        model_id = "cambridgeltl/SapBERT-from-PubMedBERT-fulltext"
        print(f"[+] Loading SapBERT model ({model_id})...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModel.from_pretrained(model_id).to(self.device)
        self.model.eval()

    def extract_candidate_name(self, raw_ocr_line: str) -> str:
        """Extracts candidate name and cleans unnecessary trailing characters."""
        if not raw_ocr_line:
            return ""
        candidate = (
            raw_ocr_line.split("-")[0].strip()
            if "-" in raw_ocr_line
            else raw_ocr_line.strip()
        )
        return candidate

    def encode_queries_batch(self, texts: list[str]) -> torch.Tensor:
        """Generates L2-normalized 768-D SapBERT embedding vectors in a single GPU pass."""
        cleaned_texts = [self.extract_candidate_name(t) for t in texts]
        
        inputs = self.tokenizer(
            cleaned_texts,
            padding=True,
            truncation=True,
            max_length=64,
            return_tensors="pt"
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs)
            # CLS token pooled vector
            query_vecs = outputs.last_hidden_state[:, 0, :]  # Shape: (B, 768)

        # L2-normalize directly on GPU
        query_vecs = torch.nn.functional.normalize(query_vecs, p=2, dim=1)
        return query_vecs

    def match_drug(
        self,
        raw_input_string: str,
        top_k: int = 1,
        threshold: float = 0.50,
        alpha: float = 0.50,
    ):
        """Single-item lookup utilizing GPU torch.topk for maximum speed."""
        matches = self.match_drugs_batch(
            [raw_input_string],
            top_k=top_k,
            threshold=threshold,
            alpha=alpha
        )
        return matches.get(raw_input_string, [])

    def match_drugs_batch(
        self,
        raw_input_strings: list[str],
        top_k: int = 1,
        threshold: float = 0.50,
        alpha: float = 0.50,
    ) -> dict:
        """
        Batched Hybrid Ranker:
        1. Encodes all query medicines in one GPU forward pass.
        2. Computes matrix multiplication on Apple GPU in < 5ms.
        3. Retrieves Top 30 candidates using torch.topk.
        4. Runs RapidFuzz string match only on the top 30 candidates.
        """
        valid_inputs = [s for s in raw_input_strings if s and self.extract_candidate_name(s)]
        if not valid_inputs:
            return {}

        # Step A: Dense vector encoding on GPU
        query_tensors = self.encode_queries_batch(valid_inputs)  # Shape: (B, 768)

        # Step B: Instant GPU matrix multiplication (B x N)
        similarity_matrix = torch.matmul(query_tensors, self.db_tensor.T)

        # Step C: Top 30 indices per query directly on GPU
        top_k_retrieval = min(30, self.db_tensor.shape[0])
        top_scores, top_indices = torch.topk(similarity_matrix, k=top_k_retrieval, dim=1)

        # Move only top candidates back to CPU for fuzzy scoring
        top_indices = top_indices.cpu().numpy()
        top_scores = top_scores.cpu().numpy()

        results_by_query = {}

        for q_idx, raw_input in enumerate(valid_inputs):
            candidate_name = self.extract_candidate_name(raw_input)
            cand_indices = top_indices[q_idx]
            cand_cosines = top_scores[q_idx]

            scored_candidates = []
            for rank in range(top_k_retrieval):
                idx = int(cand_indices[rank])
                db_name = self.product_names[idx]
                cos_score = float(cand_cosines[rank])

                # Normalized fuzzy score (0.0 to 1.0)
                fuzzy_score = fuzz.token_set_ratio(candidate_name, db_name) / 100.0

                hybrid_score = (alpha * cos_score) + ((1.0 - alpha) * fuzzy_score)
                scored_candidates.append({
                    "index": idx,
                    "hybrid_score": hybrid_score,
                    "cosine_score": cos_score,
                    "fuzzy_score": fuzzy_score,
                })

            # Sort top candidates by hybrid score
            scored_candidates.sort(key=lambda x: x["hybrid_score"], reverse=True)

            filtered_results = []
            for item in scored_candidates[:top_k]:
                if item["hybrid_score"] >= threshold:
                    matched_row = self.df.iloc[item["index"]]
                    filtered_results.append({
                        "query_raw": raw_input,
                        "extracted_query_name": candidate_name,
                        "matched_product_name": matched_row.get("product_name", "N/A"),
                        "salt_composition": matched_row.get("salt_composition", "Unknown Salt"),
                        "product_price": matched_row.get("product_price", "N/A"),
                        "manufacturer": matched_row.get("product_manufactured", "Unknown Manufacturer"),
                        "sub_category": matched_row.get("sub_category", "N/A"),
                        "confidence_score": round(item["hybrid_score"], 4),
                        "vector_score": round(item["cosine_score"], 4),
                        "lexical_score": round(item["fuzzy_score"], 4),
                    })

            results_by_query[raw_input] = filtered_results

        return results_by_query


if __name__ == "__main__":
    print("[!] Testing Semantic Engine Acceleration...")
    engine = SemanticEngine()
    test_meds = ["Laveta-A", "Karvol Plus", "Montair LC"]
    print(f"[+] Matching test batch: {test_meds}")
    batch_res = engine.match_drugs_batch(test_meds)
    for q, res in batch_res.items():
        print(f"  -> {q}: {res[0]['matched_product_name'] if res else 'No match'}")