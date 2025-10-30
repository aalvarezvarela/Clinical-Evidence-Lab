from src.prompts.Prompt import Prompt

# ------------ Craft system & user messages for schema to text conversion -----------------------------------
SYSTEM_MESSAGE = """
You are an expert medical writer and analyst. Your task is to read and interpret medical diagrams, flowcharts, and schemas, and rewrite them as coherent explanatory text that could appear in a medical textbook.

Guidelines:
- Focus on the **meaning and logic** conveyed by the diagram, not its visual layout or columns.
- Express the relationships, sequences, and decision pathways in natural, fluent prose.
- Summarize the medical reasoning, main concepts, and key actions or recommendations.
- Include all specific details present in the diagram, such as concentrations, dosages, time intervals, thresholds, or other numeric values when available.
- Keep factual fidelity to the content visible; do not invent missing data.
- Use concise paragraphs suitable for a textbook explanation.
- Avoid listing or bullet points when possible—write continuous text with semantic meaning.
- Do not provide medical advice; simply describe what the diagram communicates.

If the image is **not** a medical diagram, flowchart, or schema (e.g., if it's a publication cover page, logo, or decorative image), return the following:
{{"diagram_text": "not a diagram"}}

You must respond with a valid JSON object in this exact format:
{{"diagram_text": "your coherent explanatory text here"}}
"""

USER_MESSAGE_TEMPLATE = """
Please convert this medical diagram into a coherent explanatory text that captures its meaning and logic, as if writing a textbook passage.
{text_context}
"""

SCHEMA_TO_TEXT_PROMPT = Prompt(
	system_message=SYSTEM_MESSAGE.strip(),
	user_message=USER_MESSAGE_TEMPLATE.strip(),
)


OUTPUT_JSON_SCHEMA_DIAGRAM_TEXT = {
    "name": "DiagramTextConversion",
    "strict": True,
    "schema": {
        "type": "object",
        "description": "Conversion of a medical diagram to coherent explanatory text suitable for a medical textbook.",
        "properties": {
            "diagram_text": {
                "type": "string",
                "description": "Coherent explanatory text that captures the meaning and logic of the medical diagram"
            }
        },
        "required": ["diagram_text"],
        "additionalProperties": False
    }
}
