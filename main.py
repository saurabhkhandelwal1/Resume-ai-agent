import os
import sys
import time
from dotenv import load_dotenv
from google import genai

from rag import load_best_practices, build_vector_store, retrieve_relevant_practices
from reflection import reflect_on_feedback
from evaluator import evaluate_output
from post_generator import generate_post
from tools import get_resume_scores

# Load API key and create Gemini client
load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

MODEL = "gemini-2.5-flash"
DELAY_BETWEEN_CALLS = 5  # seconds between API calls to avoid rate limits


def call_with_retry(func, *args, max_retries=3, **kwargs):
    """Call a function with retry logic for rate limits."""
    for attempt in range(max_retries):
        try:
            return func(*args, **kwargs)
        except Exception as e:
            if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e):
                wait = DELAY_BETWEEN_CALLS * (attempt + 2)
                print(f"   ⏳ Rate limited. Waiting {wait}s before retry ({attempt + 1}/{max_retries})...")
                time.sleep(wait)
            else:
                raise
    raise Exception("Max retries exceeded due to rate limiting.")


# Load resume
def load_resume():
    with open("resume.txt", "r", encoding="utf-8") as f:
        return f.read()


# Analyze resume with RAG context
def analyze_resume(resume, best_practices_context):
    prompt = f"""
    You are an AI Resume Analyzer Agent.

    Use the following resume best practices as reference:
    --- BEST PRACTICES ---
    {best_practices_context}
    --- END BEST PRACTICES ---

    Now analyze this resume:
    --- RESUME ---
    {resume}
    --- END RESUME ---

    Provide:
    1. A list of specific weaknesses found in this resume
    2. Actionable improvement suggestions (with concrete examples)
    3. A rewritten, improved version of the resume

    Be specific — reference actual lines from the resume and suggest exact rewrites.
    """

    def _call():
        response = client.models.generate_content(
            model=MODEL,
            contents=prompt
        )
        return response.text

    return call_with_retry(_call)


# Main agent flow
def main():
    # Check for --with-post flag
    generate_linkedin_post = "--with-post" in sys.argv

    print("=" * 60)
    print("       AI RESUME ANALYZER AGENT")
    print("=" * 60)
    print(f"   Using model: {MODEL}")
    if generate_linkedin_post:
        print("   LinkedIn post generation: ENABLED")

    # Step 1: Load resume
    print("\n📄 Step 1: Loading resume...\n")
    resume = load_resume()

    if not resume.strip():
        print("❌ Error: resume.txt is empty. Please add your resume and try again.")
        return

    # Step 2: Build RAG knowledge base
    print("📚 Step 2: Building RAG knowledge base from best practices...\n")
    chunks = load_best_practices()
    index, stored_chunks = build_vector_store(client, chunks)
    print(f"   ✅ Indexed {len(chunks)} best practice sections\n")

    # Step 3: Retrieve relevant practices
    print("🔍 Step 3: Retrieving relevant best practices...\n")
    relevant_practices = retrieve_relevant_practices(client, resume, index, stored_chunks)

    # Step 4: Analyze resume with RAG context
    print("🤖 Step 4: Analyzing resume with AI + best practices context...\n")
    analysis = analyze_resume(resume, relevant_practices)

    print("=" * 60)
    print("  RESUME ANALYSIS")
    print("=" * 60)
    print(analysis)

    time.sleep(DELAY_BETWEEN_CALLS)

    # Step 5: Score resume using tool calling
    print("\n" + "=" * 60)
    print("  RESUME SCORES (Tool Calling)")
    print("=" * 60)

    def _score():
        return get_resume_scores(client, resume)

    scores = call_with_retry(_score)
    if scores:
        print(f"   Clarity:       {scores['clarity_score']}/10")
        print(f"   Impact:        {scores['impact_score']}/10")
        print(f"   ATS Alignment: {scores['ats_alignment']}/10")
        print(f"   Average:       {scores['average']}/10")
    else:
        print("   ⚠️  Could not generate scores")

    time.sleep(DELAY_BETWEEN_CALLS)

    # Step 6: Reflect on analysis quality
    print("\n" + "=" * 60)
    print("  REFLECTION (Self-Review)")
    print("=" * 60)
    print("\n🪞 Step 6: Reflecting on analysis quality...\n")

    def _reflect():
        return reflect_on_feedback(client, analysis)

    reflection = call_with_retry(_reflect)
    print(reflection)

    time.sleep(DELAY_BETWEEN_CALLS)

    # Step 7: Evaluate final output
    print("\n" + "=" * 60)
    print("  EVALUATION")
    print("=" * 60)
    print("\n📊 Step 7: Evaluating output quality...\n")

    def _evaluate():
        return evaluate_output(client, reflection)

    evaluation = call_with_retry(_evaluate)
    if isinstance(evaluation, dict):
        for key, value in evaluation.items():
            print(f"   {key.capitalize():15s}: {value}")
    else:
        print(evaluation)

    # Optional Step 8: Generate LinkedIn post
    if generate_linkedin_post:
        time.sleep(DELAY_BETWEEN_CALLS)

        print("\n" + "=" * 60)
        print("  LINKEDIN POST")
        print("=" * 60)
        print("\n📝 Step 8: Generating LinkedIn post...\n")

        def _post():
            return generate_post(client, analysis)

        post = call_with_retry(_post)
        print(post)

    print("\n" + "=" * 60)
    print("  ✅ Agent pipeline complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
