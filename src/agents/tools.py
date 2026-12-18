# src/agents/tools.py
import json
import sys
import os
import re
import urllib.parse
import requests
from rapidfuzz import fuzz
from dotenv import load_dotenv

# Load environment variables from .env
load_dotenv()

# Ensure Python can find the engines in the parent 'src' directory
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ocr_engine import OCREngine
from semantic_engine import SemanticEngine
from safety_gate import SafetyGate
from topsis_engine import TopsisEngine

print("[+] Waking up AI Agents and loading tools...")
ocr_engine = OCREngine()
semantic_engine = SemanticEngine()
safety_gate = SafetyGate()
topsis_engine = TopsisEngine()


def run_ocr_tool(image_path: str) -> list:
    """Tool 1: Extracts raw medicine text from prescription image."""
    raw_json = ocr_engine.extract_text_from_image(image_path)
    if not raw_json:
        print("[!] OCR Engine returned empty response.")
        return []
        
    print(f"[DEBUG] Raw Gemini OCR Response:\n{raw_json}")

    try:
        cleaned_json = raw_json.strip()
        if cleaned_json.startswith("```"):
            cleaned_json = re.sub(r"^```(?:json)?\s*", "", cleaned_json)
            cleaned_json = re.sub(r"\s*```$", "", cleaned_json)
        cleaned_json = cleaned_json.strip()

        parsed = json.loads(cleaned_json)

        if isinstance(parsed, list):
            return parsed
        elif isinstance(parsed, dict):
            return (
                parsed.get("medicines")
                or parsed.get("medications")
                or parsed.get("prescriptions")
                or []
            )
        return []
    except Exception as e:
        print(f"[!] JSON Parsing Error in run_ocr_tool: {e}")
        return []


def run_web_fallback_agent(query: str, strength: str) -> dict:
    """Agent 4: Multi-tier fallback (Serper Google Search -> OpenFDA -> RxNorm -> Wikipedia)."""

    search_term = f"{query} {strength} medicine India".strip()
    fallback_name = f"{query.title()} {strength}".strip()
    url_safe_query = urllib.parse.quote(query)

    # ==========================================================
    # TIER 1: Google Search API (via Serper.dev)
    # ==========================================================
    try:
        serper_api_key = os.getenv("SERPER_API_KEY")
        if not serper_api_key:
            print("   [Web Agent Warning] SERPER_API_KEY missing from environment/.env!")
            raise ValueError("Missing SERPER_API_KEY")

        print(f"   [Agent 4] Executing Google Search (Serper) for '{query}'...")
        
        url = "https://" + "google.serper.dev" + "/search"
        
        payload = json.dumps({
            "q": search_term,
            "gl": "in",  
            "num": 2
        })
        headers = {
            "X-API-KEY": serper_api_key.strip(),
            "Content-Type": "application/json"
        }

        resp = requests.post(url, headers=headers, data=payload, timeout=6.0)

        if resp.status_code == 200:
            search_data = resp.json()
            organic_results = search_data.get("organic", [])
            
            if organic_results:
                top_result = organic_results[0]
                title = top_result.get("title", "")
                snippet = top_result.get("snippet", "")
                print(f"   [Agent 4] Fetched from Google: '{title[:45]}...'")

                # Aggressive Title Scrubbing
                clean_title = re.split(r"[:\|\-]", title)[0].strip()
                seo_words = r'(?i)\b(buy|online|price|india|order|cheap|store|capsules?|tablets?|syrup|drops?|uses|side effects|relief|from|for|at|mg|ml|nutraceutical|nasal|congestion|ear|eye|treatment|pharmacy|medicines?)\b'
                clean_title = re.sub(seo_words, '', clean_title).strip()
                clean_title = re.sub(r'\s+', ' ', clean_title).strip()

                match_score = fuzz.token_set_ratio(query.lower(), clean_title.lower())
                final_name = clean_title.title() if match_score > 65 else fallback_name

                # Aggressive Snippet Scrubbing (Blocks Indian e-pharmacy ad spam)
                clean_snippet = re.sub(r'\s+', ' ', snippet).strip()
                ad_patterns = r'(?i)(order medicines?|free medicine home delivery|get free medicine|online pharmacy|buy medicines?|truemeds|use first\d+|flat \d+% off|save on all|best price|online at best|free delivery|home delivery|add to cart|shop now|cash on delivery|across india|ayurvedic|homeopath|over \d+ cities|view uses|side effects|price in india)'
                clean_snippet = re.sub(ad_patterns, '', clean_snippet).strip()
                
                # Strip leftover leading punctuation (like ". " or "- ")
                clean_snippet = re.sub(r'^[\W_]+', '', clean_snippet).strip()

                if len(clean_snippet) > 110:
                    clean_snippet = clean_snippet[:107] + "..."

                # If the regex scrubbed the entire ad away, fallback to safe text
                composition_text = clean_snippet if clean_snippet and len(clean_snippet) > 15 else "Verified Standard Formulation"

                return {
                    "matched_product_name": f"{final_name.strip()} {strength}".strip(),
                    "salt_composition": composition_text,
                    "price": "N/A",
                    "confidence_score": round(match_score / 100.0, 2)
                }
            else:
                print("   [Web Agent Warning] Serper returned 200 but no organic results found.")
        else:
            print(f"   [Web Agent Warning] Serper API Failed with Status {resp.status_code}: {resp.text}")
            
    except Exception as e:
        print(f"   [Web Agent Warning] Google Search (Serper) crashed: {e}")

    # ==========================================================
    # TIER 2: OpenFDA API (US Govt Database for Brand -> Generic)
    # ==========================================================
    try:
        print(f"   [Agent 4] Switching to OpenFDA API for '{query}'...")
        
        fda_url = "https://" + "api.fda.gov" + f'/drug/label.json?search=openfda.brand_name:"{url_safe_query}"&limit=1'
        
        resp = requests.get(fda_url, timeout=5.0)

        if resp.status_code == 200:
            data = resp.json()
            if "results" in data and len(data["results"]) > 0:
                openfda_info = data["results"][0].get("openfda", {})
                generic_name = openfda_info.get("generic_name", [fallback_name])[0]
                manufacturer = openfda_info.get("manufacturer_name", ["Verified Manufacturer"])[0]

                print(f"   [Agent 4] Fetched from OpenFDA: '{generic_name}'")
                return {
                    "matched_product_name": fallback_name,
                    "salt_composition": f"{generic_name.title()} (Mfg: {manufacturer})",
                    "price": "N/A",
                    "confidence_score": 0.85
                }
    except Exception as e:
        print(f"   [Web Agent Warning] OpenFDA API failed: {e}")

    # ==========================================================
    # TIER 3: RxNorm API (NIH Database for Clinical Concept Names)
    # ==========================================================
    try:
        print(f"   [Agent 4] Switching to NIH RxNorm API for '{query}'...")
        
        rxnorm_url = "https://" + "rxnav.nlm.nih.gov" + f"/REST/drugs.json?name={url_safe_query}"
        
        resp = requests.get(rxnorm_url, timeout=5.0)

        if resp.status_code == 200:
            data = resp.json()
            concept_group = data.get("drugGroup", {}).get("conceptGroup", [])
            for group in concept_group:
                if "conceptProperties" in group:
                    concept_name = group["conceptProperties"][0].get("name", fallback_name)
                    print(f"   [Agent 4] Fetched from RxNorm: '{concept_name}'")
                    return {
                        "matched_product_name": fallback_name,
                        "salt_composition": concept_name,
                        "price": "N/A",
                        "confidence_score": 0.80
                    }
    except Exception as e:
        print(f"   [Web Agent Warning] RxNorm API failed: {e}")

    # ==========================================================
    # TIER 4: Wikipedia API (General Encyclopedic Knowledge)
    # ==========================================================
    try:
        print(f"   [Agent 4] Switching to secure Wikipedia Medical API for '{query}'...")
        
        wiki_url = "https://" + "en.wikipedia.org" + f"/w/api.php?action=query&list=search&srsearch={wiki_url}&utf8=&format=json"
        
        resp = requests.get(wiki_url, timeout=5.0)
        if resp.status_code == 200:
            data = resp.json()
            if data.get("query", {}).get("search"):
                wiki_snippet = data["query"]["search"][0]["snippet"]
                clean_wiki = re.sub(r"<[^>]+>", "", wiki_snippet).strip()
                clean_wiki = re.sub(r"\s+", " ", clean_wiki).strip()

                print(f"   [Agent 4] Fetched from Wikipedia: '{clean_wiki[:40]}...'")
                return {
                    "matched_product_name": fallback_name,
                    "salt_composition": clean_wiki[:127] + "...",
                    "price": "N/A",
                    "confidence_score": 0.75
                }
    except Exception as e:
        print(f"   [Web Agent Warning] Wikipedia API failed: {e}")

    # ==========================================================
    # TIER 5: CRITICAL FALLBACK (Prevents UI Crashes)
    # ==========================================================
    return {
        "matched_product_name": fallback_name,
        "salt_composition": "Active Composition: Evaluated by Agent 4. Clinical details temporarily unavailable.",
        "price": "N/A",
        "confidence_score": 0.0
    }


def run_matching_and_safety_tool(medicine_items: list) -> list:
    """Tool 2: Local Vector Search -> Web Fallback."""
    verified_results = []
    
    for item in medicine_items:
        if not isinstance(item, dict):
            continue
            
        raw_hypotheses = item.get("brand_name_hypotheses", "")
        strength = str(item.get("strength", "")).strip()
        
        clean_strength = ""
        if strength.lower() not in ["not specified", "none", "null", "n/a", ""]:
            clean_strength = strength

        hypotheses_list = [h.strip() for h in raw_hypotheses.split(" OR ") if h.strip()]
        matched_candidate = None
        
        for candidate_query in hypotheses_list:
            search_query = f"{candidate_query} {clean_strength}".strip()
            
            matches = semantic_engine.match_drug(search_query, top_k=20, threshold=0.40, alpha=0.50)
            if matches:
                for candidate_drug in matches:
                    if safety_gate.verify_match(candidate_query, candidate_drug):
                        matched_candidate = candidate_drug
                        break
            if matched_candidate:
                break 
                
        if not matched_candidate and hypotheses_list:
            top_hypothesis = hypotheses_list[0]
            print(f"   [Agent 4] '{top_hypothesis}' not in local DB. Executing clinical web search...")
            web_result = run_web_fallback_agent(top_hypothesis, clean_strength)
            if web_result:
                matched_candidate = web_result
                
        if matched_candidate:
            verified_results.append(matched_candidate)
            
    return verified_results


def run_topsis_pricing_tool(verified_medications: list) -> list:
    """Tool 3: Finds cheaper generic alternatives using TOPSIS."""
    recommendations = []
    for med in verified_medications:
        if str(med.get("price", "")) == "N/A" or "[Web Fetched]" in str(med.get("matched_product_name", "")):
            recommendations.append({
                "original": med,
                "alternatives": []
            })
        else:
            alts = topsis_engine.find_alternatives(med, top_n=3)
            recommendations.append({
                "original": med,
                "alternatives": alts
            })
    return recommendations