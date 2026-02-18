from google import genai


def generate_post(client, summary):
    prompt = f"""
    Generate a professional LinkedIn-style post (5-7 sentences)
    explaining how this resume was optimized using an AI agent.

    Here is a summary of the improvements made:
    {summary}

    Mention these techniques used by the agent:
    - Retrieval-Augmented Generation (RAG) for best practices
    - Self-reflection to ensure feedback quality
    - Tool-based scoring for structured evaluation
    - Ciklum AI Academy

    Make it engaging and professional. Use relevant emojis sparingly.
    """

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt
    )
    return response.text
