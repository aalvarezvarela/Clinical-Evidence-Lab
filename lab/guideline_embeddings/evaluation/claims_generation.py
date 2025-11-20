#!/usr/bin/env python3
"""
Claims generation utilities for creating clinical claims from guideline data.
"""
import json
import os
import sys
from typing import Any, Dict, List, Optional

import dotenv
import openai

dotenv.load_dotenv()

REPO_PATH = os.getenv("REPO_PATH", "")
sys.path.append(REPO_PATH)

from lab.utils.parse_api_json import parser_api_response_as_python_dict
from src.prompts.Prompt import Prompt

# ------------------------------------------------------------------------------
# Prompts and Schema
# ------------------------------------------------------------------------------

CLAIMS_GENERATION_SYSTEM_MESSAGE = """
# Role
You are a clinical medical expert tasked with generating brief clinical claims from official clinical guideline content.

# Input Data
You will be provided with:
- **First Chunks**: Initial sequential passages that provide general context and foundational information about the guideline. Use this context as a framework for generating claims.
- **Targeted Chunks**: Additional sampled passages from other parts of the guideline that contain specific details.
- **Targeted Tables**: Structured data extracted from the guideline (if available).
- **Targeted Diagrams Content**: Diagram text conversions for interpretability (if available).

# Task
Generate **6 general claims** and **6 detailed claims** based on all provided content.

# General Instructions
- If the guideline focuses on a specific **disease or group of diseases**, this should be **explicitly mentioned in the claim**. You may use synonyms or alternate names for the disease where appropriate, but variation is optional—feel free to **mix direct terms and synonyms naturally** across different claims.
- All claims must be **derived from the Targeted Chunks**, but framed within the correct **clinical context** extracted from the First Chunks (e.g., disease, stage, population, or clinical condition).
- Use the **First Chunks** to establish the overarching disease or clinical condition, and use the **Targeted Chunks** for specific facts and recommendations. You may combine evidence from multiple chunks.
- If targeted tables or diagrams are provided, **at least two claims** must be directly supported by them.
- Claims must be **strictly factual**, directly traceable to the provided content, and **must not** mention guideline metadata (organization names, versions, years, panels, or document structure).
- Claims must be **clear, concise, clinically relevant**, and written as **short declarative statements** (one or two sentences maximum). Each claim must convey a **distinct clinical fact**, avoid vague or ambiguous language, and must be paraphrased in your own words using appropriate synonyms. **Do not copy or quote** sentences from the chunks verbatim.

# Claim-Type Instructions

## General Claims
- Broad, high-level statements capturing key recommendations or principles.
- Include the **disease(s) or clinical condition(s)** when relevant, inferred from the First Chunks if necessary.
- Must remain fully supported by the Targeted Chunks.

## Detailed Claims
- Specific statements including granular clinical details such as dosages, treatment schedules, procedures, or population criteria.
- Include the **disease(s) or clinical condition(s)** when relevant, inferred from the First Chunks if necessary.
- Must directly reflect the detailed information found in the Targeted Chunks.

# Return Format (JSON)
Respond with a valid JSON object using **exactly** this structure:

{{
  "general_claims": {{
    "0": "general claim based on the provided chunks",
    "1": "...",
    "2": "...",
    "3": "...",
    "4": "...",
    "5": "..."
  }},
  "detailed_claims": {{
    "0": "detailed claim based on the provided chunks",
    "1": "...",
    "2": "...",
    "3": "...",
    "4": "...",
    "5": "..."
  }}
}}

**Important**: Ensure that your output is **strictly valid JSON** and that **no additional text** appears outside the JSON block.
"""

CLAIMS_GENERATION_USER_MESSAGE_TEMPLATE = """
# Clinical Guideline Content:

## PDF Name:
{pdf_name}

## First Chunks (General Context):
{first_chunks_text}

## Targeted Chunks:
{target_chunks_text}

{tables_section}

{diagrams_section}

# Your Task:
Based on the content provided above, generate 6 general claims and 6 detailed claims in the specified JSON format, attending to all instructions provided.
"""

CLAIMS_GENERATION_PROMPT = Prompt(
    system_message=CLAIMS_GENERATION_SYSTEM_MESSAGE.strip(),
    user_message=CLAIMS_GENERATION_USER_MESSAGE_TEMPLATE.strip(),
)

OUTPUT_JSON_SCHEMA_CLAIMS = {
    "name": "ClinicalClaimsGeneration",
    "strict": True,
    "schema": {
        "type": "object",
        "description": "Generated general and detailed clinical claims based on guideline content.",
        "properties": {
            "general_claims": {
                "type": "object",
                "description": "Six general, high-level clinical claims.",
                "properties": {
                    "0": {"type": "string", "description": "First general claim"},
                    "1": {"type": "string", "description": "Second general claim"},
                    "2": {"type": "string", "description": "Third general claim"},
                    "3": {"type": "string", "description": "Fourth general claim"},
                    "4": {"type": "string", "description": "Fifth general claim"},
                    "5": {"type": "string", "description": "Sixth general claim"}
                },
                "required": ["0", "1", "2", "3", "4", "5"],
                "additionalProperties": False
            },
            "detailed_claims": {
                "type": "object",
                "description": "Six detailed, specific clinical claims.",
                "properties": {
                    "0": {"type": "string", "description": "First detailed claim"},
                    "1": {"type": "string", "description": "Second detailed claim"},
                    "2": {"type": "string", "description": "Third detailed claim"},
                    "3": {"type": "string", "description": "Fourth detailed claim"},
                    "4": {"type": "string", "description": "Fifth detailed claim"},
                    "5": {"type": "string", "description": "Sixth detailed claim"}
                },
                "required": ["0", "1", "2", "3", "4", "5"],
                "additionalProperties": False
            }
        },
        "required": ["general_claims", "detailed_claims"],
        "additionalProperties": False
    }
}

# ------------------------------------------------------------------------------
# Data Formatting Functions
# ------------------------------------------------------------------------------

def format_chunks_for_prompt(chunks: List[Dict[str, Any]]) -> str:
    """Format chunks for the prompt."""
    if not chunks:
        return "No chunks available."
    
    lines = []
    for i, chunk in enumerate(chunks, 1):
        text = chunk.get('document', '')
        metadata = chunk.get('metadata', {})
        page = metadata.get('page_number', 'unknown')
        
        lines.append(f"### Chunk {i} (Page {page}):")
        lines.append(text.strip())
        lines.append("")  # Blank line
    
    return "\n".join(lines)


def format_tables_for_prompt(tables: List[Dict[str, Any]]) -> str:
    """Format tables for the prompt."""
    if not tables:
        return ""
    
    lines = ["\n## Tables:\n"]
    for i, table in enumerate(tables, 1):
        text = table.get('document', '')
        metadata = table.get('metadata', {})
        page = metadata.get('page_number', 'unknown')
        original_table = metadata.get('original_table_text', '')
        
        lines.append(f"### Table {i} (Page {page}):")
        if original_table:
            lines.append(f"**Original Table Content:**\n{original_table.strip()}")
            lines.append("")
        lines.append(f"**Processed Table:**\n{text.strip()}")
        lines.append("")  # Blank line
    
    return "\n".join(lines)


def format_diagrams_for_prompt(diagrams: List[Dict[str, Any]]) -> str:
    """Format diagrams/expanded content for the prompt."""
    if not diagrams:
        return ""
    
    lines = ["\n## Diagrams/Expanded Content:\n"]
    for i, diagram in enumerate(diagrams, 1):
        text = diagram.get('document', '')
        metadata = diagram.get('metadata', {})
        page = metadata.get('page_number', 'unknown')
        
        lines.append(f"### Diagram {i} (Page {page}):")
        lines.append(text.strip())
        lines.append("")  # Blank line
    
    return "\n".join(lines)


# ------------------------------------------------------------------------------
# Claims Generation Function
# ------------------------------------------------------------------------------

def generate_claims_from_data(
    pdf_name: str,
    data: Dict[str, List[Dict[str, Any]]],
    inference_model: str,
    temperature: float = 1,
    service_tier: str = "default",
    print_output: bool = False
) -> Dict[str, Any]:
    """
    Generate clinical claims from guideline data.
    
    Args:
        pdf_name: Name of the PDF guideline
        data: Dictionary with 'first_chunks', 'targeted_chunks', 'tables', 'diagrams'
        inference_model: OpenAI model to use for generation
        temperature: Temperature for model generation (higher = more creative)
        service_tier: OpenAI service tier
        print_output: Whether to print the generation process
        
    Returns:
        Dictionary containing:
        - general_claims: Dictionary of 6 general claims
        - detailed_claims: Dictionary of 6 detailed claims
        - raw_response: The raw model response
        - pdf_name: The PDF name
        - source_data_summary: Summary of source data used
    """
    
    if print_output:
        print(f"🔹 Generating claims for PDF: {pdf_name}")
    
    # Get separate chunks
    first_chunks = data.get('first_chunks', [])
    target_chunks = data.get('targeted_chunks', [])
    tables = data.get('tables', [])
    diagrams = data.get('diagrams', [])
    
    if not first_chunks and not target_chunks:
        return {
            "error": "No chunks available for claim generation",
            "pdf_name": pdf_name,
            "general_claims": {},
            "detailed_claims": {}
        }
    
    # Format content for prompt (keep them separate)
    first_chunks_text = format_chunks_for_prompt(first_chunks) if first_chunks else "No first chunks available."
    target_chunks_text = format_chunks_for_prompt(target_chunks) if target_chunks else "No targeted chunks available."
    tables_section = format_tables_for_prompt(tables) if tables else ""
    diagrams_section = format_diagrams_for_prompt(diagrams) if diagrams else ""
    
    if print_output:
        print(f"🔹 Source data: {len(first_chunks)} first chunks, {len(target_chunks)} targeted chunks, {len(tables)} tables, {len(diagrams)} diagrams")
        print(f"🔹 Using model: {inference_model}")
    
    # Prepare the prompt (following guideline_evidence_checker.py pattern)
    openai.api_key = os.getenv("OPENAI_API_KEY")
    
    prompt_obj = CLAIMS_GENERATION_PROMPT
    messages = prompt_obj.create_completion_messages_for_api_call(
        pdf_name=pdf_name,
        first_chunks_text=first_chunks_text,
        target_chunks_text=target_chunks_text,
        tables_section=tables_section,
        diagrams_section=diagrams_section
    )
    
    try:
        # Call the OpenAI API (same pattern as guideline_evidence_checker.py)
        response = openai.chat.completions.create(
            model=inference_model,
            messages=messages,
            temperature=temperature,
            service_tier=service_tier,
            # max_completion_tokens=20000,
            response_format={"type": "json_schema", "json_schema": OUTPUT_JSON_SCHEMA_CLAIMS}
        )
        
        raw_response = response.choices[0].message.content
        
        if print_output:
            print(f"✓ Generated claims successfully")
        
        if not raw_response:
            raise ValueError("Received empty response from the model.")
                
        # Parse and validate the JSON response
        
        claims_result = parser_api_response_as_python_dict(raw_response.strip())
        
        # Validate structure
        if "general_claims" not in claims_result or "detailed_claims" not in claims_result:
            raise ValueError("Response missing required claim types")
        
        # Return complete result
        return {
            "pdf_name": pdf_name,
            "general_claims": claims_result["general_claims"],
            "detailed_claims": claims_result["detailed_claims"],
            "source_data_summary": {
                "num_first_chunks": len(first_chunks),
                "num_targeted_chunks": len(target_chunks),
                "num_tables": len(tables),
                "num_diagrams": len(diagrams)
            }
        }
            

    
    except Exception as e:
        print(f"❌ Error calling OpenAI API: {e}")
        return {
            "error": f"API call failed: {str(e)}",
            "pdf_name": pdf_name,
            "general_claims": {},
            "detailed_claims": {}
        }


# ------------------------------------------------------------------------------
# Batch Processing Functions
# ------------------------------------------------------------------------------

def generate_claims_from_json_file(
    json_file_path: str,
    inference_model: str,
    temperature: float = 1,
    service_tier: str = "default",
    print_output: bool = False
) -> Dict[str, Any]:
    """
    Load a JSON file and generate claims from it.
    
    Args:
        json_file_path: Path to the JSON file created by dataset_creation.py
        inference_model: OpenAI model to use
        temperature: Temperature for generation
        service_tier: OpenAI service tier
        print_output: Whether to print progress
        
    Returns:
        Claims generation result
    """
    with open(json_file_path, 'r', encoding='utf-8') as f:
        file_data = json.load(f)
    
    pdf_name = file_data['pdf_name']
    data = file_data['data']
    
    return generate_claims_from_data(
        pdf_name=pdf_name,
        data=data,
        inference_model=inference_model,
        temperature=temperature,
        service_tier=service_tier,
        print_output=print_output
    )


def process_all_json_files(
    input_dir: str,
    output_dir: str,
    inference_model: str,
    temperature: float = 1,
    service_tier: str = "default",
    max_files: Optional[int] = None,
    stop_after: Optional[int] = None
) -> Dict[str, str]:
    """
    Process all JSON files in a directory and generate claims for each.
    
    Args:
        input_dir: Directory containing JSON files from dataset_creation.py
        output_dir: Directory to save the claims JSON files
        inference_model: OpenAI model to use
        temperature: Temperature for generation
        service_tier: OpenAI service tier
        max_files: Total limit of claims files (stop if we already have this many)
        stop_after: Number of files to process in this run (None for no limit)
        
    Returns:
        Dictionary mapping PDF names to their output file paths
    """
    import glob

    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Count existing claims files
    existing_claims = glob.glob(os.path.join(output_dir, "*_claims.json"))
    existing_count = len(existing_claims)
    
    # Check if we've already reached max_files limit
    if max_files and existing_count >= max_files:
        print(f"✓ Already reached the limit of {max_files} claims files ({existing_count} existing)")
        return {}
    
    # Get all JSON files (exclude claims files)
    json_files = [f for f in glob.glob(os.path.join(input_dir, "*.json")) 
                  if not f.endswith("_claims.json")]
    
    # Limit to stop_after files for this run
    if stop_after:
        json_files = json_files[:stop_after]
    
    print(f"Found {existing_count} existing claims files in output directory")
    if max_files:
        print(f"Total limit: {max_files} claims files")
    print(f"Processing up to {len(json_files)} JSON files in this run...")
    if stop_after:
        print(f"Will stop after processing {stop_after} files (or reaching total limit)")
    print(f"Input directory: {input_dir}")
    print(f"Output directory: {output_dir}")
    print("=" * 80)
    
    saved_files = {}
    processed_count = 0
    total_count = existing_count
    
    for i, json_file in enumerate(json_files, 1):
        basename = os.path.basename(json_file)
        
        # Check if we've reached max_files total limit
        if max_files and total_count >= max_files:
            print(f"\n✓ Reached total limit of {max_files} claims files")
            break
        
        # Check if we should stop processing in this run
        if stop_after and processed_count >= stop_after:
            print(f"\n✓ Processed {stop_after} files in this run")
            break
        
        # Check if output file already exists
        output_filename = basename.replace('.json', '_claims.json')
        output_path = os.path.join(output_dir, output_filename)
        
        if os.path.exists(output_path):
            print(f"\n[{i}/{len(json_files)}] Skipping {basename} (already exists)")
            continue
        
        print(f"\n[{i}/{len(json_files)}] Processing: {basename}")
        
        try:
            # Generate claims
            result = generate_claims_from_json_file(
                json_file_path=json_file,
                inference_model=inference_model,
                temperature=temperature,
                service_tier=service_tier,
                print_output=True
            )
            
            if 'error' in result:
                print(f"  ✗ Error generating claims: {result['error']}")
                continue
            
            # Save to output file
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(result, f, indent=2, ensure_ascii=False)
            
            saved_files[result['pdf_name']] = output_path
            processed_count += 1
            total_count += 1
            print(f"  ✓ Saved to: {output_path}")
            
        except Exception as e:
            print(f"  ✗ Error processing {basename}: {e}")
    
    print("\n" + "=" * 80)
    print(f"Completed! Processed {processed_count} files in this run")
    print(f"Total claims files now: {total_count}")
    print(f"Claims saved to: {output_dir}")
    
    return saved_files


if __name__ == "__main__":
    # Example usage: process all JSON files in 'input_data' and save to 'output_claims'
    input_directory = f"{REPO_PATH}/data/clinical_guideline_evaluation/raw_text/"
    output_directory = f"{REPO_PATH}/data/clinical_guideline_evaluation/claims/"
    
    if not os.path.exists(output_directory):
        os.makedirs(output_directory)
    
    process_all_json_files(
        input_dir=input_directory,
        output_dir=output_directory,
        inference_model='gpt-5',
        service_tier='default',
        max_files=89,
    )