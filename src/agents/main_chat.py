# src/agents/main_chat.py
import os
import sys

# Add project root directory to path so it can find the src folder
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if project_root not in sys.path:
    sys.path.append(project_root)

from src.agents.tools import run_ocr_tool, run_matching_and_safety_tool, run_topsis_pricing_tool

def run_multi_agent_workflow(image_path: str) -> dict:
    print("\n🤖 Supervisor Agent: Hello! I am your clinical and financial assistant.")
    print("🤖 Supervisor Agent: Analyzing your prescription image and initiating multi-agent workflow...")

    print("\n[Agent 1: OCR Specialist] Reading handwriting...")
    medicine_list = run_ocr_tool(image_path)
    print(f"[Agent 1] Successfully extracted {len(medicine_list)} items:")
    
    for i, med in enumerate(medicine_list):
        if isinstance(med, dict):
            name = med.get('brand_name_hypotheses', 'Unknown')
            strength = med.get('strength', '')
            form = med.get('form', '')
            inst = med.get('instructions', '')
            print(f"   {i+1}. {name} | {strength} | {form} | {inst}")
        else:
            print(f"   {i+1}. {med}")

    print("\n[Agent 2: Pharmacist AI] Running SapBERT vector search & safety checks...")
    verified_meds = run_matching_and_safety_tool(medicine_list)
    print(f"[Agent 2] Verified {len(verified_meds)} medications safely.")

    print("\n[Agent 3: Cost Optimizer] Computing cheaper generic alternatives...")
    financial_data = run_topsis_pricing_tool(verified_meds)

    print("\n" + "="*80)
    print("📋 FINAL MULTI-AGENT REPORT")
    print("="*80)
    
    for item in financial_data:
        orig = item["original"]
        clean_price = str(orig.get('product_price', '')).replace('₹', '')
        if clean_price.lower() == 'nan':
            clean_price = "Data not available"
        
        print(f"\n💊 Prescribed : {orig.get('matched_product_name', 'Unknown')} ({orig.get('salt_composition', 'Unknown')})")
        print(f"   💰 Price        : ₹{clean_price}")
        print(f"   ⚠️ Side Effects : {orig.get('side_effects', 'Not listed')}")
        alts = item.get("alternatives", [])
        if alts:
            print("   💡 Cheaper Alternatives Found:")
            for alt in alts:
                print(f"      - {alt.get('product_name')} by {alt.get('manufacturer')} -> ₹{alt.get('price')}")
        else:
            print("   ℹ️ No cheaper alternatives available.")

    # --- NEW: Return data for FastAPI ---
    return {
        "status": "success",
        "medications_found": len(medicine_list),
        "results": financial_data
    }

if __name__ == "__main__":
    target_image = os.path.join(project_root, "data", "test_images", "sample_prescription.jpg")
    if os.path.exists(target_image):
        run_multi_agent_workflow(target_image)
    else:
        print(f"[!] Target image not found at {target_image}.")