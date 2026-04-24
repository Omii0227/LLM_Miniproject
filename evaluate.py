import time
import requests
import numpy as np
import os
from dotenv import load_dotenv
from sklearn.metrics.pairwise import cosine_similarity

load_dotenv()
GROQ_API_KEY = os.environ.get("GROQ_API_KEY")

TEST_QUESTIONS = [
    "What are the symptoms of diabetes?",
    "How is hypertension treated?",
    "What causes a heart attack?",
    "What are the stages of cancer?",
    "How does pneumonia affect the lungs?",
    "What is the difference between Type 1 and Type 2 diabetes?",
    "What are common symptoms of dengue fever?",
    "How is tuberculosis diagnosed?",
    "What medications are used for asthma?",
    "What are the risk factors for stroke?"
]

MEDICAL_TERMS = [
    "diagnosis", "treatment", "symptoms", "chronic", "acute", "therapy",
    "medication", "dosage", "prognosis", "pathology", "inflammation",
    "infection", "syndrome", "disorder", "condition", "disease", "patient",
    "clinical", "medical", "health", "blood", "pressure", "glucose",
    "insulin", "antibiotics", "vaccine", "immune", "organ", "tissue"
]

HEDGE_PHRASES = [
    "i'm not sure", "i don't know", "cannot say", "not certain",
    "unclear", "hard to say", "difficult to determine"
]


def call_groq(messages, max_tokens=300):
    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json"
    }
    payload = {
        "model": "llama-3.3-70b-versatile",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.7
    }
    response = requests.post(
        "https://api.groq.com/openai/v1/chat/completions",
        headers=headers,
        json=payload,
        timeout=60
    )
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"]


def run_rag(question, embed_model, pinecone_index):
    """Run RAG pipeline: retrieve context then answer."""
    start = time.time()

    # Retrieve context
    query_vec = embed_model.encode(question).tolist()
    results = pinecone_index.query(vector=query_vec, top_k=5, include_metadata=True)
    docs = [m['metadata'].get('text', '') for m in results['matches']]
    context = "\n".join(docs)

    messages = [
        {"role": "system", "content": "You are a helpful medical assistant. Use the provided context to answer accurately."},
        {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}\n\nProvide a detailed medical answer:"}
    ]
    answer = call_groq(messages)
    latency = round(time.time() - start, 2)
    return answer, context, latency


def run_vanilla(question):
    """Run vanilla LLM: no context, no RAG."""
    start = time.time()
    messages = [
        {"role": "system", "content": "You are a helpful medical assistant."},
        {"role": "user", "content": question}
    ]
    answer = call_groq(messages)
    latency = round(time.time() - start, 2)
    return answer, latency


def score_relevance(question, answer, embed_model):
    """Cosine similarity between question and answer embeddings."""
    q_vec = embed_model.encode([question])
    a_vec = embed_model.encode([answer])
    return round(float(cosine_similarity(q_vec, a_vec)[0][0]), 3)


def score_faithfulness(context, answer, embed_model):
    """Cosine similarity between retrieved context and answer."""
    if not context.strip():
        return 0.0
    c_vec = embed_model.encode([context[:512]])  # cap context length
    a_vec = embed_model.encode([answer])
    return round(float(cosine_similarity(c_vec, a_vec)[0][0]), 3)


def score_specificity(answer):
    """Score based on medical term presence and absence of hedge phrases."""
    answer_lower = answer.lower()
    term_hits = sum(1 for t in MEDICAL_TERMS if t in answer_lower)
    hedge_hits = sum(1 for h in HEDGE_PHRASES if h in answer_lower)
    score = min(term_hits / 10.0, 1.0) - (hedge_hits * 0.1)
    return round(max(score, 0.0), 3)


def evaluate_question(question, embed_model, pinecone_index):
    """Run both pipelines on one question and return scored result."""
    rag_answer, context, rag_latency = run_rag(question, embed_model, pinecone_index)
    vanilla_answer, vanilla_latency = run_vanilla(question)

    return {
        "question": question,
        "rag": {
            "answer": rag_answer,
            "latency": rag_latency,
            "relevance": score_relevance(question, rag_answer, embed_model),
            "faithfulness": score_faithfulness(context, rag_answer, embed_model),
            "specificity": score_specificity(rag_answer),
            "word_count": len(rag_answer.split())
        },
        "vanilla": {
            "answer": vanilla_answer,
            "latency": vanilla_latency,
            "relevance": score_relevance(question, vanilla_answer, embed_model),
            "faithfulness": score_faithfulness("", vanilla_answer, embed_model),
            "specificity": score_specificity(vanilla_answer),
            "word_count": len(vanilla_answer.split())
        }
    }
