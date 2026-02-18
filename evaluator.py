import json
from google import genai


def evaluate_output(client, text):
    prompt = f"""
    Rate the following resume improvement suggestions from 1-10 on:
    - Relevance: Are the suggestions relevant to improving the resume?
    - Clarity: Are the suggestions clearly written and easy to understand?
    - Specificity: Are the suggestions specific and actionable?

    Resume improvements to evaluate:
    {text}

    Return ONLY valid JSON in this exact format, no markdown formatting:
    {{"relevance": <score>, "clarity": <score>, "specificity": <score>, "overall": <score>, "summary": "<one sentence summary>"}}
    """

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt
    )
    result = response.text.strip()

    # Try to parse as JSON
    try:
        return json.loads(result)
    except json.JSONDecodeError:
        # Try to extract JSON from markdown code blocks
        if "```" in result:
            json_str = result.split("```")[1]
            if json_str.startswith("json"):
                json_str = json_str[4:]
            return json.loads(json_str.strip())
        return {"raw_response": result}
