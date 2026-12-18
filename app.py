
import os
import json

from flask import Flask, request, jsonify
from flask_cors import CORS
from dotenv import load_dotenv
from google import genai
from pypdf import PdfReader
from docx import Document
from google.genai.types import HttpOptions
from google import genai
from google.genai.types import HttpOptions
# Load environment variables from .env
load_dotenv()

app = Flask(__name__)
CORS(app)

# Gemini API configuration
API_KEY = os.getenv("GEMINI_API_KEY")

MODEL = os.getenv(
    "GEMINI_MODEL",
    "gemini-3.5-flash-lite"
).strip()

# Remove models/ prefix if accidentally included
if MODEL.startswith("models/"):
    MODEL = MODEL[len("models/"):]

print("CURRENT GEMINI MODEL:", repr(MODEL))

if not API_KEY:
    raise ValueError("GEMINI_API_KEY missing in .env")

client = genai.Client(
    api_key=API_KEY,
    http_options=HttpOptions(api_version="v1")
)

MODEL = "gemini-3.8-flash"

print("CURRENT GEMINI MODEL:", MODEL)


# Extract text from PDF or DOCX
def extract_text(file):
    name = file.filename.lower()

    if name.endswith(".pdf"):
        reader = PdfReader(file)
        return "\n".join(
            page.extract_text() or ""
            for page in reader.pages
        )

    elif name.endswith(".docx"):
        doc = Document(file)
        return "\n".join(
            paragraph.text
            for paragraph in doc.paragraphs
        )

    else:
        raise ValueError("Upload only PDF or DOCX files")


# Backend home route
@app.route("/")
def home():
    return jsonify({
        "message": "AI Resume Analyzer Backend is running!"
    })


# Resume analysis API
@app.route("/api/analyze", methods=["POST"])
def analyze():

    try:
        # Check uploaded resume
        if "resume" not in request.files:
            return jsonify({
                "error": "Resume file is required"
            }), 400

        file = request.files["resume"]

        job_role = request.form.get("job_role", "")
        job_description = request.form.get("job_description", "")

        # Validate input
        if not job_role.strip():
            return jsonify({
                "error": "Job role is required"
            }), 400

        if not job_description.strip():
            return jsonify({
                "error": "Job description is required"
            }), 400

        # Extract resume text
        resume_text = extract_text(file)

        if not resume_text.strip():
            return jsonify({
                "error": "No text found in resume"
            }), 400

        # Gemini AI prompt
        prompt = f"""
        You are an expert ATS resume analyzer.

        Analyze the following resume against the job description.

        Job Role:
        {job_role}

        Job Description:
        {job_description}

        Resume:
        {resume_text}

        Return valid JSON with these fields:

        {{
          "ats_score": 75,
          "matched_skills": ["Python", "SQL"],
          "missing_skills": ["Flask"],
          "strengths": ["Good technical knowledge"],
          "weaknesses": ["Few projects"],
          "suggestions": ["Add measurable achievements"],
          "keywords": ["Python", "API"],
          "feedback": "Overall feedback"
        }}

        Rules:
        - ATS score must be between 0 and 100.
        - Do not invent qualifications.
        - Evaluate only information present in the resume.
        - Return valid JSON only.
        """

        # Generate Gemini response
        response = client.models.generate_content(
            model=MODEL,
            contents=prompt,
            config={
                "response_mime_type": "application/json"
            }
        )

        # Convert AI response into Python dictionary
        result = json.loads(response.text)

        return jsonify(result)

    except Exception as e:

        print("ANALYSIS ERROR:", str(e))

        return jsonify({
            "error": str(e)
        }), 500


# Start Flask server
if __name__ == "__main__":
    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True
    )
