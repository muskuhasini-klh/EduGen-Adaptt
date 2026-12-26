import os, json, re
from pathlib import Path
from flask import Flask, render_template, request, jsonify, session, redirect, url_for
import pandas as pd

BASE = Path(__file__).resolve().parent
app = Flask(__name__)
app.secret_key = os.environ.get("EDUGEN_SECRET_KEY", "change-this-development-secret")

MODEL = None
FEATURE_COLUMNS = None
MODEL_ERROR = None

def load_predictor():
    global MODEL, FEATURE_COLUMNS, MODEL_ERROR
    if MODEL is not None:
        return MODEL
    try:
        import joblib
        MODEL = joblib.load(BASE / "models" / "early_prediction_rf.pkl")
        FEATURE_COLUMNS = joblib.load(BASE / "models" / "feature_columns.pkl")
        return MODEL
    except Exception as exc:
        MODEL_ERROR = str(exc)
        return None

def learner_prediction(form):
    model = load_predictor()
    if model is None:
        return "On Track", {}, "The saved model could not be loaded; a neutral demo profile is being used."
    raw = {
        "num_of_prev_attempts": int(form.get("attempts", 0) or 0),
        "studied_credits": int(form.get("credits", 60) or 60),
        "early_clicks": int(form.get("clicks", 0) or 0),
        "early_active_days": int(form.get("active_days", 0) or 0),
        "early_activity_records": int(form.get("activity_records", 0) or 0),
    }
    categories = {
        "gender": form.get("gender", "F"),
        "age_band": form.get("age_band", "0-35"),
        "highest_education": form.get("education", "A Level or Equivalent"),
        "disability": form.get("disability", "N"),
        "region": form.get("region", "East Anglian Region"),
    }
    row = {c: 0 for c in FEATURE_COLUMNS}
    row.update(raw)
    # Match the original pandas get_dummies(drop_first=True) schema.
    for col, val in categories.items():
        dummy = f"{col}_{val}"
        if dummy in row:
            row[dummy] = 1
    X = pd.DataFrame([[row.get(c, 0) for c in FEATURE_COLUMNS]], columns=FEATURE_COLUMNS)
    pred = model.predict(X)[0]
    probabilities = {}
    if hasattr(model, "predict_proba"):
        probabilities = {str(k): round(float(v)*100, 1) for k,v in zip(model.classes_, model.predict_proba(X)[0])}
    return str(pred), probabilities, None

def retrieve(topic, top_k=3):
    kb_path = BASE / "knowledge_base.json"
    docs = json.loads(kb_path.read_text(encoding="utf-8"))
    words = set(re.findall(r"[a-zA-Z]+", topic.lower()))
    scored = []
    for doc in docs:
        overlap = len(words & set(re.findall(r"[a-zA-Z]+", doc.lower())))
        scored.append((overlap, doc))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [d for score,d in scored[:top_k] if score > 0] or docs[:3]

def make_learning_content(topic, level):
    refs = retrieve(topic)
    guidance = {
        "Support Needed": ("Beginner", "Use short sentences, define basic terms, and explain one idea at a time."),
        "On Track": ("Intermediate", "Give a clear explanation, practical examples, and a little more detail."),
        "Advanced": ("Advanced", "Include deeper concepts, edge cases, and a challenging application.")
    }
    difficulty, instruction = guidance.get(level, guidance["On Track"])
    # Deterministic retrieval-grounded fallback so the application works without a hosted API.
    # The original notebook's Qwen model was run in Colab; model weights are not part of the uploaded ZIP.
    return {
        "topic": topic, "difficulty": difficulty, "level": level,
        "explanation": f"{topic} — {instruction}\n\n" + " ".join(refs),
        "key_points": refs,
        "example": f"Try explaining the main idea of {topic} in your own words, then create a small example that demonstrates it.",
        "questions": [
            {"q": f"What is the main purpose of {topic}?", "options": ["To solve a problem related to the topic", "To decorate a program", "To remove all data", "None of these"], "answer": 0, "why": "The best answer connects the concept to its intended use."},
            {"q": f"Which approach is best when learning {topic}?", "options": ["Memorize without understanding", "Study an example and practise", "Skip the basics", "Avoid feedback"], "answer": 1, "why": "Examples and practice help build understanding."},
            {"q": f"What should you do if your first attempt involving {topic} is incorrect?", "options": ["Give up", "Repeat the same answer", "Review the explanation and try a simpler example", "Ignore the result"], "answer": 2, "why": "Reviewing feedback and trying a simpler example supports learning."}
        ],
        "sources": refs,
        "notice": "Retrieval-grounded demo mode: Qwen weights were not included in the uploaded ZIP. Add the Qwen model/runtime to enable live LLM generation."
    }

def adapt(score):
    if score < 40:
        return "Simple", "Support Needed", "Basic explanations, worked examples and extra practice."
    if score < 75:
        return "Moderate", "On Track", "Detailed explanations and targeted practice questions."
    return "Advanced", "Advanced", "Advanced concepts and challenging application questions."

@app.route("/")
def index():
    if "student" not in session:
        return render_template("login.html")
    return redirect(url_for("dashboard"))

@app.post("/login")
def login():
    name = request.form.get("name", "").strip() or "Student"
    session["student"] = name
    session["level"] = "On Track"
    session["history"] = []
    return redirect(url_for("dashboard"))

@app.get("/logout")
def logout():
    session.clear()
    return redirect(url_for("index"))

@app.route("/dashboard")
def dashboard():
    if "student" not in session: return redirect(url_for("index"))
    history = session.get("history", [])
    return render_template("dashboard.html", student=session["student"], level=session.get("level","On Track"), history=history, latest=history[-1] if history else None)

@app.route("/profile", methods=["GET","POST"])
def profile():
    if "student" not in session: return redirect(url_for("index"))
    if request.method == "POST":
        level, probs, warning = learner_prediction(request.form)
        session["level"] = level
        session["probabilities"] = probs
        session["profile_warning"] = warning
        session["profile_ready"] = True
        return redirect(url_for("dashboard"))
    return render_template("profile.html", student=session["student"], probabilities=session.get("probabilities",{}), level=session.get("level","On Track"), warning=session.get("profile_warning"))

@app.route("/learn", methods=["GET","POST"])
def learn():
    if "student" not in session: return redirect(url_for("index"))
    content = None
    if request.method == "POST":
        topic = request.form.get("topic","").strip() or "Python loops"
        level = session.get("level","On Track")
        content = make_learning_content(topic, level)
        session["last_content"] = content
    return render_template("learn.html", content=content, level=session.get("level","On Track"))

@app.route("/quiz", methods=["GET","POST"])
def quiz():
    if "student" not in session: return redirect(url_for("index"))
    content = session.get("last_content")
    if not content:
        content = make_learning_content("Python loops", session.get("level","On Track"))
        session["last_content"] = content
    result = None
    if request.method == "POST":
        qs = content["questions"]
        answers = [request.form.get(f"q{i}", "") for i in range(len(qs))]
        correct = sum(1 for i,a in enumerate(answers) if a == str(qs[i]["answer"]))
        score = round(correct/len(qs)*100)
        difficulty, new_level, recommendation = adapt(score)
        history = session.get("history", [])
        history.append({"topic": content["topic"], "score": score, "level": new_level, "difficulty": difficulty})
        session["history"] = history[-20:]
        session["level"] = new_level
        result = {"score": score, "correct": correct, "total": len(qs), "difficulty": difficulty, "level": new_level, "recommendation": recommendation,
                  "feedback": [{"question":q["q"],"correct": answers[i] == str(q["answer"]), "explanation":q["why"], "correct_answer":q["options"][q["answer"]]} for i,q in enumerate(qs)]}
    return render_template("quiz.html", content=content, result=result)

@app.get("/api/health")
def health():
    return jsonify({"status":"ok", "model_loaded": load_predictor() is not None, "model_error": MODEL_ERROR})

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", 5000)), debug=True)
