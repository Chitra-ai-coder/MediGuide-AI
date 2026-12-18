import difflib
import re

class SafetyGate:
    def __init__(self):
        print("[+] Initializing Safety Gate (Salt Verification)...")
        self.similarity_threshold = 0.55 

    def verify_match(self, ocr_candidate: str, matched_drug_data: dict) -> bool:
        salt_raw = str(matched_drug_data.get("salt_composition", "Unknown Salt")).lower()
        name_raw = str(matched_drug_data.get('matched_product_name', '')).lower()
        ocr_raw = str(ocr_candidate).lower().strip()
        score = matched_drug_data.get("confidence_score", 0)
        
        # 1. Base math check (Lowered to 0.30 to catch OTC/Supplements)
        if score < 0.30:
            return False
            
        # 2. Clean strings (Strip spaces and punctuation)
        ocr_clean = re.sub(r'[^a-z0-9]', '', ocr_raw)
        name_clean = re.sub(r'[^a-z0-9]', '', name_raw)
        salt_clean = re.sub(r'[^a-z0-9]', '', salt_raw)

        # 3. Dosage form check
        is_oral = any(w in ocr_raw for w in ["tab", "cap", "mdt", "pill"])
        is_liquid = any(w in name_raw for w in ["syrup", "susp", "drop", "liquid", "elixir"]) 
        if is_oral and is_liquid:
            return False

        # 4. DIRECT BRAND OVERRIDE (The Savior for Karvol & Otocap)
        # If the OCR perfectly matches the brand name, approve it immediately!
        if ocr_clean and ocr_clean in name_clean:
            return True
            
        # 5. If it's NOT a perfect brand match, we MUST have a valid salt to prevent hallucinations
        if salt_raw in ["unknown salt", "n/a", ""]:
            return False
            
        # 6. Lexical fuzzy check for slight typos
        brand_sim = difflib.SequenceMatcher(None, ocr_clean, name_clean).ratio()
        comp_sim = difflib.SequenceMatcher(None, ocr_clean, salt_clean).ratio()
        
        if brand_sim >= self.similarity_threshold or comp_sim >= self.similarity_threshold:
            return True

        return False