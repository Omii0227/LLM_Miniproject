from flask import Flask, render_template, request, session, Response, stream_with_context
from sentence_transformers import SentenceTransformer
from pinecone import Pinecone
from src.prompt import prompt_template
from evaluate import evaluate_question, TEST_QUESTIONS
from dotenv import load_dotenv
import requests
import base64
import json
import os

load_dotenv()

app = Flask(__name__)
app.secret_key = "medical_chatbot_secret_123"

PINECONE_API_KEY = os.environ.get("PINECONE_API_KEY")
GROQ_API_KEY = os.environ.get("GROQ_API_KEY")

print("Loading embedding model...")
embed_model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
print("Embedding model loaded.")

pc = Pinecone(api_key=PINECONE_API_KEY)
index = pc.Index("medical-chatbot")
print("Connected to Pinecone.")


def get_relevant_docs(query, k=5):
    query_vec = embed_model.encode(query).tolist()
    results = index.query(vector=query_vec, top_k=k, include_metadata=True)
    return [m['metadata'].get('text', '') for m in results['matches']]


def ask_groq(context, question, history):
    """Call Groq with full conversation history."""
    system_msg = {
        "role": "system",
        "content": (
            "You are a warm, friendly medical assistant. Follow these rules strictly:\n"
            "1. For greetings or simple questions (hi, hello, how are you, thanks): reply in 1 short sentence only.\n"
            "2. For simple medical questions: answer in 2-3 sentences max, plain text, no bullets.\n"
            "3. Use bullet points ONLY when the answer genuinely has multiple distinct steps or items (e.g. list of symptoms, treatment steps).\n"
            "4. Never use bullets for a single idea or short answers.\n"
            "5. Use emojis sparingly — only 1 per response max.\n"
            "6. Never write long paragraphs. Be concise and natural like a friend who happens to be a doctor."
        )
    }

    # Build messages: system + history + current question with context
    messages = [system_msg]

    # Add previous conversation turns
    for turn in history:
        messages.append({"role": "user", "content": turn["user"]})
        messages.append({"role": "assistant", "content": turn["assistant"]})

    # Add current question with retrieved context
    current_prompt = f"""Context from medical book:
{context}

Question: {question}

Provide a clear, helpful and detailed medical answer:"""
    messages.append({"role": "user", "content": current_prompt})

    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json"
    }
    payload = {
        "model": "llama-3.3-70b-versatile",
        "messages": messages,
        "max_tokens": 250,
        "temperature": 0.8
    }
    response = requests.post(
        "https://api.groq.com/openai/v1/chat/completions",
        headers=headers,
        json=payload,
        timeout=60
    )
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"]


@app.route("/")
def index_route():
    session.clear()
    return render_template('chat.html')


@app.route("/get", methods=["GET", "POST"])
def chat():
    msg = request.form["msg"]
    print(f"Question: {msg}")

    # Load history from session
    if "history" not in session:
        session["history"] = []

    # Build enriched search query using last user message for context
    if session["history"]:
        last_question = session["history"][-1]["user"]
        search_query = f"{last_question} {msg}"
    else:
        search_query = msg

    # Get relevant docs using enriched query
    docs = get_relevant_docs(search_query)
    context = "\n".join(docs)

    # Get answer with history
    answer = ask_groq(context, msg, session["history"])
    print(f"Response: {answer}")

    # Save this turn to history (keep last 10 turns to avoid token limits)
    session["history"] = session["history"][-9:] + [{"user": msg, "assistant": answer}]
    session.modified = True

    return str(answer)


@app.route("/analyze-image", methods=["POST"])
def analyze_image():
    """Analyze medical image using Groq vision model."""
    if 'image' not in request.files:
        return "No image provided", 400
    
    image_file = request.files['image']
    question = request.form.get('question', 'What medical condition is shown in this image?')
    
    # Read and encode image to base64
    image_data = image_file.read()
    base64_image = base64.b64encode(image_data).decode('utf-8')
    
    # Determine image type
    content_type = image_file.content_type or 'image/jpeg'
    
    # Call Groq vision model
    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json"
    }
    
    payload = {
        "model": "llama-3.2-90b-vision-preview",
        "messages": [
            {
                "role": "system",
                "content": "You are a medical image analysis assistant. Analyze medical images and provide detailed observations about visible conditions, symptoms, or abnormalities. Always remind users to consult healthcare professionals for proper diagnosis."
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": question
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:{content_type};base64,{base64_image}"
                        }
                    }
                ]
            }
        ],
        "max_tokens": 500,
        "temperature": 0.7
    }
    
    try:
        response = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers=headers,
            json=payload,
            timeout=60
        )
        response.raise_for_status()
        answer = response.json()["choices"][0]["message"]["content"]
        print(f"Image analysis: {answer}")
        
        # Save to history
        if "history" not in session:
            session["history"] = []
        session["history"] = session["history"][-9:] + [
            {"user": f"[Image uploaded] {question}", "assistant": answer}
        ]
        session.modified = True
        
        return str(answer)
    except Exception as e:
        print(f"Error analyzing image: {e}")
        return f"Sorry, I couldn't analyze the image. Error: {str(e)}", 500


@app.route("/test")
def test_page():
    return render_template('test.html')


@app.route("/run-evaluation")
def run_evaluation():
    """Stream evaluation results question by question as SSE."""
    def generate():
        for i, question in enumerate(TEST_QUESTIONS):
            try:
                result = evaluate_question(question, embed_model, index)
                data = json.dumps({"index": i, "total": len(TEST_QUESTIONS), **result})
                yield f"data: {data}\n\n"
            except Exception as e:
                err = json.dumps({"index": i, "error": str(e), "question": question})
                yield f"data: {err}\n\n"
        yield "data: {\"done\": true}\n\n"

    return Response(stream_with_context(generate()), mimetype="text/event-stream")


if __name__ == '__main__':
    app.run(host="0.0.0.0", port=8080, debug=False)
