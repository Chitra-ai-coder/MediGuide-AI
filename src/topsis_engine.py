# src/topsis_engine.py
import pandas as pd
import numpy as np
import os

class TopsisEngine:
    def __init__(self, csv_path="data/master_registry/medicines.csv"):
        print("[+] Initializing TOPSIS Engine (Alternative Ranking)...")
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"Database CSV not found at {csv_path}")
        
        self.df = pd.read_csv(csv_path)
        
        # 1. Clean the price column: Convert to string, remove '₹' and commas
        self.df['product_price'] = self.df['product_price'].astype(str).str.replace('₹', '', regex=False).str.replace(',', '', regex=False)
        
        # 2. Convert to numeric, turning unparseable junk into NaN
        self.df['product_price'] = pd.to_numeric(self.df['product_price'], errors='coerce')
        
        # 3. Drop any rows where we don't have a valid price, so they don't get recommended
        self.df = self.df.dropna(subset=['product_price'])

    def find_alternatives(self, original_drug_data, top_n=3):
        # ... (keep your existing price extraction and salt matching logic at the top)
        target_salt = original_drug_data.get("salt_composition")
        target_price_raw = str(original_drug_data.get("product_price")).replace('₹', '').replace(',', '')
        try:
            target_price = float(target_price_raw)
        except ValueError:
            target_price = None
            
        if not target_salt or target_price is None:
            return []

        # Find all drugs with the EXACT same salt
        alternatives = self.df[self.df['salt_composition'] == target_salt].copy()
        
        original_name = original_drug_data.get("matched_product_name", "")
        alternatives = alternatives[alternatives['product_name'] != original_name]

        # --- NEW RULE: DOSAGE FORM FILTER ---
        # Determine the form of the original matched drug
        orig_lower = original_name.lower()
        if "tab" in orig_lower or "mdt" in orig_lower:
            # Only keep alternatives that are tablets
            alternatives = alternatives[alternatives['product_name'].str.lower().str.contains("tab")]
        elif "cap" in orig_lower:
            # Only keep alternatives that are capsules
            alternatives = alternatives[alternatives['product_name'].str.lower().str.contains("cap")]
        elif "inj" in orig_lower:
            # Only keep alternatives that are injections
            alternatives = alternatives[alternatives['product_name'].str.lower().str.contains("inj")]
        elif "syrup" in orig_lower or "suspension" in orig_lower:
            # Only keep liquids
            alternatives = alternatives[alternatives['product_name'].str.lower().str.contains("syrup|suspension", regex=True)]

        # CLEANUP 1: Drop duplicate product names
        alternatives = alternatives.drop_duplicates(subset=['product_name'])
        
        # CLEANUP 2: Strictly only keep alternatives that are CHEAPER
        alternatives = alternatives[alternatives['product_price'] < target_price]
        
        if alternatives.empty:
            return []

        # Rank by lowest price
        alternatives = alternatives.sort_values(by='product_price', ascending=True)
        
        # Format the top N results
        results = []
        for _, row in alternatives.head(top_n).iterrows():
            results.append({
                "product_name": row['product_name'],
                "price": round(row['product_price'], 2),
                "manufacturer": row.get('product_manufactured', 'Unknown')
            })
            
        return results