import json
from google import genai
from google.genai import types


def score_resume(clarity_score: int, impact_score: int, ats_alignment: int) -> dict:
    """Score a resume's quality on three dimensions.

    Args:
        clarity_score: How clear and well-written the resume is (1-10)
        impact_score: How impactful the achievements and bullet points are (1-10)
        ats_alignment: How well the resume is optimized for ATS systems (1-10)

    Returns:
        dict with scores and average
    """
    return {
        "clarity_score": clarity_score,
        "impact_score": impact_score,
        "ats_alignment": ats_alignment,
        "average": round((clarity_score + impact_score + ats_alignment) / 3, 1)
    }


def get_resume_scores(client, resume):
    """Use Gemini function calling to get structured resume scores."""
    prompt = f"""
    Analyze the following resume and score it using the score_resume function.

    Resume:
    {resume}

    You MUST call the score_resume function with your scores.
    """

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt,
        config=types.GenerateContentConfig(
            tools=[score_resume],
        )
    )

    # Extract function call result
    for part in response.candidates[0].content.parts:
        fn = part.function_call
        if fn:
            args = dict(fn.args)
            return score_resume(
                clarity_score=int(args.get("clarity_score", 0)),
                impact_score=int(args.get("impact_score", 0)),
                ats_alignment=int(args.get("ats_alignment", 0))
            )

    return None
