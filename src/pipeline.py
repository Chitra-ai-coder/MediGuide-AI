# src/pipeline.py
import json
import os
from ocr_engine import OCREngine
from safety_gate import SafetyGate
from semantic_engine import SemanticEngine
from topsis_engine import TopsisEngine


def run_pipeline(image_path: str):
  print("=" * 80)
  print("🏥 MEDICAL PRESCRIPTION RECOGNITION & RECOMMENDATION PIPELINE")
  print("=" * 80)

  if not os.path.exists(image_path):
    print(f"[!] Error: Image file not found at {image_path}")
    return

  # --- Stage 1: Initialization ---
  print("\n[Stage 1] Initializing Pipeline Subsystems...")
  ocr_engine = OCREngine()
  semantic_engine = SemanticEngine()
  safety_gate = SafetyGate()
  topsis_engine = TopsisEngine()

  # --- Stage 2: OCR Transcription ---
  print(f"\n[Stage 2] Transcribing prescription: {image_path}...")
  raw_ocr_json = ocr_engine.extract_text_from_image(image_path)

  if not raw_ocr_json:
    print("[!] Error: OCR extraction returned empty output.")
    return

  try:
    parsed_ocr = json.loads(raw_ocr_json)
    medicines_list = parsed_ocr.get("medicines", [])
  except json.JSONDecodeError:
    print(f"[!] Error: Failed to parse OCR response as JSON: {raw_ocr_json}")
    return

  print(f"[✓] Extracted {len(medicines_list)} prescription item(s).")

  # --- Stage 3, 4, 5: Semantic Match -> Safety Gate -> TOPSIS ---
  print("\n" + "=" * 80)
  print("PIPELINE EXECUTION RESULTS")
  print("=" * 80)

  for idx, raw_item in enumerate(medicines_list, 1):
    print(f"\n[{idx}] OCR Input: '{raw_item}'")

    # Step A: Hybrid Semantic Matching
    matches = semantic_engine.match_drug(
        raw_item, top_k=1, threshold=0.55, alpha=0.50
    )

    if not matches:
      print("    ↳ ❌ Status: No confident match found in registry (Score < 55%)")
      continue

    matched_drug = matches[0]
    candidate_name = matched_drug["extracted_query_name"]
    matched_name = matched_drug["matched_product_name"]
    salt = matched_drug["salt_composition"]
    price = matched_drug["product_price"]
    confidence = matched_drug["confidence_score"] * 100

    print(f"    ↳ 🔍 Matched Drug  : {matched_name} ({confidence:.1f}% Match)")
    print(f"    ↳ 🧪 Active Salt   : {salt}")
    # Clean the price display just in case
    clean_price = str(price).replace('₹', '')
    print(f"    ↳ 💰 Current Price : ₹{clean_price}")

    # Step B: Safety Gate Verification
    is_safe = safety_gate.verify_match(candidate_name, matched_drug)
    if not is_safe:
      print("    ↳ ⚠️ Safety Gate   : Recommendation BLOCKED by clinical rules.")
      continue

    print("    ↳ ✅ Safety Gate   : Passed. Exact salt composition verified.")

    # Step C: TOPSIS Generic / Lower-Cost Alternative Retrieval
    alternatives = topsis_engine.find_alternatives(matched_drug, top_n=3)

    if alternatives:
      print("    ↳ 💡 Recommended Equivalent Alternatives:")
      for alt_idx, alt in enumerate(alternatives, 1):
        print(
            f"       {alt_idx}. {alt['product_name']} "
            f"| Maker: {alt['manufacturer']} "
            f"| Price: ₹{alt['price']}"
        )
    else:
      print(
          "    ↳ ℹ️ No cheaper alternatives found with the exact same active"
          " salt."
      )


if __name__ == "__main__":
  target_image = "data/test_images/sample_prescription.jpg"
  run_pipeline(target_image)