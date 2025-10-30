import json
import os
import sys
import time
from typing import Any, Dict, List, Literal

import dotenv
import openai

dotenv.load_dotenv()

REPO_PATH = os.getenv("REPO_PATH", os.path.dirname(os.path.abspath(__file__)))
sys.path.append(REPO_PATH)

from pdf_diagram_extractor_v2 import schema_analysis


def convert_diagram_to_text(
    image_base64: str,
    diagram_text: str = "",
    model: str = "gpt-4o",
    temperature: float = 0.3,
    service_tier: Literal['auto', 'default', 'flex', 'scale', 'priority'] = "default",
    print_conversion: bool = False,
    max_retries: int = 3,
    retry_delay: float = 1.0
) -> Dict[str, Any]:
    """
    Convert a diagram image to text description using OpenAI's vision model.
    
    Args:
        image_base64: Base64-encoded image of the diagram
        diagram_text: Existing text extracted from the diagram area (may help the model)
        model: OpenAI model to use for conversion
        temperature: Temperature for model generation
        service_tier: Service tier for API call
        print_conversion: Whether to print the conversion process
        max_retries: Maximum number of retry attempts for API calls
        retry_delay: Delay in seconds between retry attempts
        
    Returns:
        Dictionary containing the text conversion result with keys:
        - schema_description: Detailed text description of the diagram
        - raw_response: The raw model response
        - success: Boolean indicating if conversion was successful
    """
    
    if print_conversion:
        print("🔹 Converting diagram to text using OpenAI vision model...")
        print(f"🔹 Using model: {model}")
        if diagram_text:
            print(f"🔹 Including extracted text: {diagram_text[:100]}...")
    
    # Prepare the system prompt
    system_prompt = """
You are an expert medical writer and analyst. Your task is to read and interpret medical diagrams, flowcharts, and schemas, and rewrite them as coherent explanatory text that could appear in a medical textbook.

Guidelines:
- Focus on the **meaning and logic** conveyed by the diagram, not its visual layout or columns.
- Express the relationships, sequences, and decision pathways in natural, fluent prose.
- Summarize the medical reasoning, main concepts, and key actions or recommendations.
- Ignore formatting details such as colors, shapes, or diagram structure.
- Keep factual fidelity to the content visible; do not invent missing data.
- Use concise paragraphs suitable for a textbook explanation.
- Avoid listing or bullet points—write continuous text.
- Do not provide medical advice; simply describe what the diagram communicates.

You must respond with a valid JSON object in this exact format:
{"diagram_text": "your coherent explanatory text here"}
"""

    if diagram_text:
        text_context = (
            f"The following text was extracted from the diagram area and may provide additional context: "
            f"{diagram_text.strip()} "
            f"(Note: this text may be incomplete or partially inaccurate)."
        )
    else:
        text_context = ""

    # Prepare the user message with image and optional text context
    user_content = [
        {
            "type": "text",
            "text": (
                "Please convert this medical diagram into a coherent explanatory text that captures its meaning and logic, "
                "as if writing a textbook passage. "
                f"{text_context}"
            )
        },
        {
            "type": "image_url",
            "image_url": {
                "url": f"data:image/png;base64,{image_base64}",
                "detail": "high"
            }
        }
    ]

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content}
    ]

    # Configure OpenAI API
    openai.api_key = os.getenv("OPENAI_API_KEY")

    # Retry mechanism for API calls
    last_error = None
    for attempt in range(max_retries + 1):  # +1 because we want max_retries + 1 total attempts
        try:
            if attempt > 0:
                if print_conversion:
                    print(f"🔄 Retry attempt {attempt}/{max_retries} after {retry_delay}s delay...")
                time.sleep(retry_delay)
            
            # Call the OpenAI API with JSON object format
            response = openai.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
                service_tier=service_tier,
                max_completion_tokens=5000,
                response_format={"type": "json_object"}
            )
            
            raw_response = response.choices[0].message.content
            
            if not raw_response:
                raise ValueError("Received empty response from the model.")
            
            raw_response = raw_response.strip()
            
            # Parse JSON response to extract diagram_text
            try:
                parsed_response = json.loads(raw_response)
                diagram_text_result = parsed_response.get("diagram_text", "")
                
                if not diagram_text_result:
                    raise ValueError("No diagram_text found in response")
                    
            except json.JSONDecodeError as e:
                raise ValueError(f"Failed to parse JSON response: {e}")
            
            # Success - return the result
            if print_conversion:
                print(f"\n📋 Diagram conversion result:")
                print(diagram_text_result[:500] + "..." if len(diagram_text_result) > 500 else diagram_text_result)
                print("\n" + "─" * 80 + "\n")
            
            return {
                "schema_description": diagram_text_result,
                "success": True
            }
            
        except Exception as e:
            last_error = e
            
            # If this is not the last attempt, continue to retry
            if attempt < max_retries:
                if print_conversion:
                    print(f"⚠️ Attempt {attempt + 1} failed: {str(e)}")
                continue
            
            # If we've exhausted all retries, break and return failure
            break
    
    # All retries failed
    error_message = f"Failed after {max_retries + 1} attempts. Last error: {str(last_error)}"
    if print_conversion:
        print(f"❌ {error_message}")
    
    return {
        "schema_description": "",
        "success": False
    }


def process_pdf_diagrams(
    pdf_path: str,
    model: str = "gpt-5-nano",
    temperature: float = 1,
    service_tier: Literal['default', 'flex'] = "default",
    print_conversion: bool = True,
    save_annotated: bool = False,
    max_retries: int = 3,
    retry_delay: float = 1.0
) -> List[Dict[str, Any]]:
    """
    Process all diagrams in a PDF and convert them to text descriptions.
    
    Args:
        pdf_path: Path to the PDF file
        model: OpenAI model to use for conversion
        temperature: Temperature for model generation
        service_tier: Service tier for API call
        print_conversion: Whether to print the conversion process
        save_annotated: Whether to save annotated diagrams
        max_retries: Maximum number of retry attempts for API calls
        retry_delay: Delay in seconds between retry attempts
        
    Returns:
        List of diagram results with text conversions
    """
    
    print(f"🔍 Analyzing PDF: {pdf_path}")
    
    # Extract diagrams using the existing schema_analysis function
    diagrams_info = schema_analysis(pdf_path, save_annotated=save_annotated)
    
    if not diagrams_info:
        print("No diagrams found in the PDF.")
        return []
    
    print(f"📊 Found {len(diagrams_info)} diagram(s). Converting to text...")
    
    results = []
    
    for i, diagram in enumerate(diagrams_info):
        print(f"\n🔄 Processing diagram {i+1}/{len(diagrams_info)} (Page {diagram['page']})...")
        
        # Convert diagram to text
        conversion_result = convert_diagram_to_text(
            image_base64=diagram['image_base64'],
            diagram_text=diagram.get('diagram_text', ''),
            model=model,
            temperature=temperature,
            service_tier=service_tier,
            print_conversion=print_conversion,
            max_retries=max_retries,
            retry_delay=retry_delay
        )
        
        # Combine diagram info with conversion result
        result = {
            **diagram,  # Include all original diagram info
            **conversion_result  # Add conversion results
        }
        
        results.append(result)
        
        if conversion_result['success']:
            print(f"✅ Successfully converted diagram {i+1}")
        else:
            print(f"❌ Failed to convert diagram {i+1}")
    
    return results


def print_conversion_summary(results: List[Dict[str, Any]]) -> None:
    """
    Print a formatted summary of the diagram conversion results.
    
    Args:
        results: List of diagram conversion results
    """
    print("\n" + "=" * 80)
    print("DIAGRAM TO TEXT CONVERSION SUMMARY")
    print("=" * 80)
    
    successful_conversions = [r for r in results if r.get('success', False)]
    failed_conversions = [r for r in results if not r.get('success', False)]
    
    print(f"\n📊 Total diagrams processed: {len(results)}")
    print(f"✅ Successful conversions: {len(successful_conversions)}")
    print(f"❌ Failed conversions: {len(failed_conversions)}")
    
    for i, result in enumerate(results):
        print(f"\n📋 DIAGRAM {i+1} (Page {result['page']}):")
        print(f"   📐 Coordinates: {result['coordinates']}")
        print(f"   📏 Size: {result['width']}x{result['height']}")
        print(f"   📊 Ratio: {result['diag_ratio']:.3f}")
        print(f"   📱 Area: {result['area']:.0f}")
        
        if result.get('success', False):
            description = result.get('schema_description', '')
            preview = description[:200] + "..." if len(description) > 200 else description
            print(f"   ✅ Status: SUCCESS")
            print(f"   📝 Description preview: {preview}")
        else:
            print(f"   ❌ Status: FAILED")
            print(f"   🚫 Error: {result.get('schema_description', 'Unknown error')}")
        
        if result.get('diagram_text'):
            extracted_text = result['diagram_text'][:100] + "..." if len(result['diagram_text']) > 100 else result['diagram_text']
            print(f"   📄 Extracted text: {extracted_text}")
    
    print("\n" + "=" * 80 + "\n")


# Example usage and testing
if __name__ == "__main__":
    # Test with a sample PDF
    REPO_PATH = os.getenv("REPO_PATH", "")
    pdf_name = "bladder.pdf"
    pdf_path = f"{REPO_PATH}/data/clinical_guidelines/NCCN/{pdf_name}"
    
    print("🧪 Testing Schema to Text Conversion...")
    
    # Process all diagrams in the PDF
    results = process_pdf_diagrams(
        pdf_path=pdf_path,
        print_conversion=True,
        save_annotated=False
    )
    
    # Print formatted results
    print_conversion_summary(results)
    
