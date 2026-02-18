from google import genai


def reflect_on_feedback(client, feedback):
    reflection_prompt = f"""
    You are a strict hiring manager reviewing AI-generated resume feedback.

    Review the following resume feedback:
    {feedback}

    Evaluate whether the suggestions are:
    - Specific enough (not vague or generic)?
    - Quantifiable (do they suggest adding numbers/metrics)?
    - Actionable (can the candidate implement them immediately)?
    - Too generic (e.g., "improve your resume" without specifics)?

    If any suggestions are weak, rewrite them to be stronger and more actionable.
    Return the improved feedback.
    """

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=reflection_prompt
    )
    return response.text
