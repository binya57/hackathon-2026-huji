from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Literal, List, Dict
import subprocess
import os
import json
from google import genai
from google.genai import types
from tavily import TavilyClient

# ==========================================
# CONFIGURATION & INITIALIZATION
# ==========================================
app = FastAPI()

# 1. API Keys
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
TAVILY_API_KEY = os.environ.get("TAVILY_API_KEY")

# 2. Clients
gemini_client = genai.Client(api_key=GEMINI_API_KEY)
tavily_client = TavilyClient(api_key=TAVILY_API_KEY)

model_id = 'gemini-2.5-flash-lite'
# model_id = "gemini-2.5-flash"

# ==========================================
# DATA SCHEMAS
# ==========================================
class ExtensionRequest(BaseModel):
    url: str

# Schema for Step 2 (Extraction)
class VerifiableClaim(BaseModel):
    claim: str = Field(description='The extracted statement, claim, or opinion.')
    context: str = Field(description='A natural, descriptive sentence summarizing the core event.')
    category: Literal['scientific', 'historical', 'opinion', 'other'] = Field(description='Category of the claim.')
    explanation: str = Field(description='Explanation of why this category was chosen.')

class ClaimExtractionResult(BaseModel):
    claims: List[VerifiableClaim]

# Schema for Step 4 (Final Judgment)
class FactCheckResultItem(BaseModel):
    claim: str = Field(description="The original claim string.")
    likelihood_true: str = Field(description="A percentage like '75%' or the word 'Inconclusive'.")
    sources: List[str] = Field(description="An array of source URLs consulted.")
    explanation: str = Field(description="A concise one-sentence rationale.")

class FinalVerdictSchema(BaseModel):
    results: List[FactCheckResultItem]


# ==========================================
# PIPELINE HELPER FUNCTIONS
# ==========================================

def extract_and_compress_claims(text: str) -> List[dict]:
    """Step 2: Uses Gemini to extract claims and compress contexts into search queries."""
    print("[Pipeline] Extracting claims via Gemini 2.5 Flash...")
    
    prompt = f"""Extract 3-4 verifiable factual claims from the text below. Prioritize suspicious, dubious, or likely-false statements over mundane ones.
Rules:
Strip attribution and framing. ("My father says the earth is flat" → "The earth is flat")
Prefer claims that are specific and checkable (statistics, historical facts, scientific assertions)
Return fewer than 3 only if the text genuinely lacks verifiable claims
Output: a plain bulleted list, no preamble.
Text to analyze:
{text}"""
    
    # Extract claims
    try:
        response = gemini_client.models.generate_content(
            model=model_id,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=ClaimExtractionResult,
                temperature=0.1, 
            ),
        )
        extraction_result = json.loads(response.text)
        claims = extraction_result.get("claims", [])
    except Exception as e:
        print(f"[Error] Gemini extraction failed: {e}")
        return []

    # Compress contexts into search queries
    print("[Pipeline] Compressing contexts into search queries...")
    for claim_obj in claims:
        compress_prompt = f"""Convert the provided text into a highly concise, 5-word Google search query. Do not write full sentences.
Text to compress: {claim_obj['context']}
Return only a JSON object: {{"query": "string"}}"""
        try:
            comp_response = gemini_client.models.generate_content(
                model=model_id, 
                contents=compress_prompt,
                config=types.GenerateContentConfig(temperature=0.1)
            )
            if comp_response.text:
                comp_result = json.loads(comp_response.text)
                claim_obj["search_query"] = comp_result.get("query", claim_obj["context"])
        except Exception as e:
            claim_obj["search_query"] = claim_obj["context"]

    return claims

def gather_tavily_context(claims: List[dict]) -> List[dict]:
    """Step 3: Filters out opinions and searches Tavily for verifiable claims."""
    print("[Pipeline] Gathering web context via Tavily...")
    enriched_claims = []
    
    for claim_obj in claims:
        category = claim_obj.get('category', '').lower().strip()
        
        # Skip opinions and other non-verifiable statements
        if category in ['opinion', 'other']:
            continue
            
        search_query = claim_obj.get("search_query", claim_obj.get("claim"))
        print(f" -> Searching: '{search_query}'")
        
        try:
            tavily_response = tavily_client.search(
                query=search_query,
                search_depth="advanced",
                max_results=3, 
                include_answer=False 
            )
            
            # Clean up and format sources
            sources = tavily_response.get('results', [])
            formatted_sources = []
            for s in sources:
                formatted_sources.append({"title": s.get("title", ""), "url": s.get("url", ""), "content": s.get("content", "")})
            
            claim_obj["web_context"] = formatted_sources
            enriched_claims.append(claim_obj)
            
        except Exception as e:
            print(f" -> [Warning] Tavily search failed for '{search_query}': {e}")
            claim_obj["web_context"] = []
            enriched_claims.append(claim_obj)
            
    return enriched_claims

def judge_with_gemini(enriched_claims: List[dict]) -> dict:
    """Step 4: Sends the enriched claims to Gemini 2.5 Flash for a final verdict."""
    if not enriched_claims:
        return {"results": []}

    print(f"[Pipeline] Sending {len(enriched_claims)} claims to Gemini judge...")
    
    # Prepare the payload for Gemini
    payload_data = []
    for item in enriched_claims:
        payload_data.append({
            "claim": item.get("claim"),
            "context": item.get("web_context")
        })
        
    prompt = f"""You are an expert Fact-Checking AI with access to a vast knowledge base and web search capabilities.
For each claim, you receive a short 'claim' and a brief 'context' representing web search results.
Use the provided context as a starting point.
Provide a concise answer with 'likelihood_true' as a percentage (e.g., '75%') or the word 'Inconclusive' if evidence is insufficient.
Include a list of source URLs or references you consulted in the 'sources' array.

Here are the claims and their web contexts:
{json.dumps(payload_data, indent=2)}"""
    
    try:
        response = gemini_client.models.generate_content(
            model=model_id,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=FinalVerdictSchema,
                temperature=0.0,
            ),
        )
        return json.loads(response.text)
    except Exception as e:
        print(f"[Error] Gemini judging failed: {e}")
        return {"error": str(e), "results": []}

# ==========================================
# MAIN API ENDPOINT
# ==========================================

@app.post("/api/factcheck")
async def run_pipeline(request: ExtensionRequest):
    print(f"\n{'='*50}\nStarting Fact-Check Pipeline for: {request.url}\n{'='*50}")
    
    output_dir = os.path.join(os.getcwd(), "my_transcripts")
    os.makedirs(output_dir, exist_ok=True)
    transcript_file = os.path.join(output_dir, "transcription.txt")
    
    try:
        # STEP 1: Docker Audio Extraction & Transcription
        print("[Pipeline] Step 1: Triggering Docker extractor...")
        subprocess.run([
            "docker", "run", "--rm", 
            "-v", f"{output_dir}:/app/output", 
            "tiktok-transcriber", "python", "extractor.py", request.url
        ], check=True)
        
        if not os.path.exists(transcript_file):
            raise Exception("Transcription file was not generated by Docker.")
            
        with open(transcript_file, "r", encoding="utf-8") as f:
            transcript = f.read()
            
        if not transcript.strip():
            raise Exception("Transcript is empty.")
            
        # Clean up transcript file immediately
        os.remove(transcript_file)
        print(f"[Pipeline] Transcript acquired. Length: {len(transcript)} chars.")

        # STEP 2: Extract Claims (Gemini)
        all_claims = extract_and_compress_claims(transcript)
        if not all_claims:
             return {"status": "success", "message": "No verifiable claims found in the video.", "results": []}

        # STEP 3: Gather Web Context (Tavily)
        enriched_claims = gather_tavily_context(all_claims)
        if not enriched_claims:
            return {"status": "success", "message": "Only opinions found; nothing to objectively verify.", "results": []}

        # STEP 4: Final Judgment (Gemini)
        final_verdict = judge_with_gemini(enriched_claims)
        
        print("\n[Pipeline] Complete! Returning data to extension.")
        return {
            "status": "success",
            "data": final_verdict
        }

    except subprocess.CalledProcessError as e:
        print(f"[Error] Docker execution failed: {e}")
        raise HTTPException(status_code=500, detail="Failed to download or transcribe media.")
    except Exception as e:
        print(f"[Error] Pipeline failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))