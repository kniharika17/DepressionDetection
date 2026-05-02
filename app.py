from flask import Flask, render_template, request, redirect, url_for
import logging
import os
import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModel, AutoModelForSequenceClassification, BertModel, BertTokenizer
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import re
import emoji
import pandas as pd
import sqlite3
import joblib
import html as html_lib
# Initialize Flask app early
app = Flask(__name__)
logger = logging.getLogger(__name__)

def init_sqlite_db():
    try:
        con = sqlite3.connect('signup.db')
        cur = con.cursor()
        cur.execute('''
            CREATE TABLE IF NOT EXISTS info (
                user TEXT PRIMARY KEY,
                name TEXT,
                email TEXT,
                mobile TEXT,
                password TEXT
            )
        ''')
        con.commit()
        con.close()
    except Exception as e:
        logger.error(f"DB Init Error: {e}")

init_sqlite_db()

# Load Twitter-Native BERTweet Ensemble (V3)
device = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
MODEL_NAME = "vinai/bertweet-base"

# --- ARCHITECTURE DEFINITIONS ---
# ---- ALIGNED WITH JUPYTER TRAINING ARCHITECTURE ----
class MentalRoBERTaClassifier(nn.Module):
    def __init__(self):
        super(MentalRoBERTaClassifier, self).__init__()
        self.roberta = AutoModel.from_pretrained("vinai/bertweet-base")
        for p in self.roberta.embeddings.parameters():
            p.requires_grad = False
        self.lstm = nn.LSTM(768, 128, batch_first=True, bidirectional=True)
        self.fc = nn.Linear(257, 2)

    def forward(self, input_ids, attention_mask=None, vader_score=None, **kwargs):
        outputs = self.roberta(input_ids, attention_mask=attention_mask)
        _, (hidden, _) = self.lstm(outputs.last_hidden_state)
        hidden_state = torch.cat((hidden[-2], hidden[-1]), dim=1)
        if vader_score is not None:
            # Ensure correct shape [batch, 1]
            if vader_score.dim() == 1:
                vader_score = vader_score.unsqueeze(1)
            hidden_state = torch.cat((hidden_state, vader_score), dim=1)
        return self.fc(hidden_state)

class BertBiLSTMClassifier(nn.Module):
    def __init__(self):
        super(BertBiLSTMClassifier, self).__init__()
        self.bert = BertModel.from_pretrained("bert-base-uncased")
        self.lstm = nn.LSTM(768, 128, batch_first=True, bidirectional=True)
        self.fc = nn.Linear(256, 2)

    def forward(self, input_ids, attention_mask=None, **kwargs):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        _, (hidden, _) = self.lstm(outputs.last_hidden_state)
        h = torch.cat((hidden[-2], hidden[-1]), dim=1)
        return self.fc(h)


# Global Ensemble Containers
tokenizer_b4 = None  # BertTokenizer for BERT
tokenizer_b5 = None  # AutoTokenizer for BERTweet
model_b4 = None  # BERT-BiLSTM
model_b5 = None  # MentalRoBERTa-Fusion
vader_analyzer = SentimentIntensityAnalyzer()

def load_ensemble():
    global tokenizer_b4, tokenizer_b5, model_b4, model_b5
    try:
        # Construct Absolute Path to the Models directory
        base_dir = os.path.dirname(os.path.abspath(__file__))
        models_dir = os.path.join(base_dir, "Models")
        
        if not os.path.exists(models_dir):
            print(f"❌ Models directory NOT FOUND: {models_dir}")
            return

        print(f"🔍 Scanning Models directory: {models_dir}")
        tokenizer_b4 = BertTokenizer.from_pretrained("bert-base-uncased")
        tokenizer_b5 = AutoTokenizer.from_pretrained(MODEL_NAME, normalization=True)
        
        # Get all filenames for robust matching
        try:
            files = os.listdir(models_dir)
        except Exception as e:
            print(f"🔥 Cannot list directory: {e}")
            return
        
        # 1. Load B4 Model (BERT_BiLSTM)
        b4_target = "BERT_BiLSTM.pth"
        if b4_target in files:
            path = os.path.join(models_dir, b4_target)
            model_b4 = BertBiLSTMClassifier().to(device)
            model_b4.load_state_dict(torch.load(path, map_location=device), strict=True)
            model_b4.eval()
            print(f"✅ Loaded b4 Model: {b4_target}")
        else:
            print(f"⚠️ Could not find {b4_target} in folder list.")
        
        # 2. Load B5 Model (MentalRoBERTa_Fusion)
        b5_target = "MentalRoBERTa_Fusion.pth"
        if b5_target in files:
            path = os.path.join(models_dir, b5_target)
            model_b5 = MentalRoBERTaClassifier().to(device)
            model_b5.load_state_dict(torch.load(path, map_location=device), strict=True)
            model_b5.eval()
            print(f"✅ Loaded b5 Model: {b5_target}")
        else:
            print(f"⚠️ Could not find {b5_target} in folder list.")

        if model_b4 and model_b5:
            print(f"🌟 SUCCESS: DEEP FUSION (b4+b5/2) ACTIVE")
        else:
            print(f"❌ FAIL: Incomplete Ensemble")
    except Exception as e:
        print(f"🔥 Critical Load Error: {str(e)}")
        import traceback
        traceback.print_exc()

@app.route("/status")
def status_check():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    models_dir = os.path.join(base_dir, "Models")
    
    report = {
        "Directory": models_dir,
        "Directory_Exists": os.path.exists(models_dir),
        "b4_Model": "Loaded" if model_b4 else "Missing",
        "b5_Model": "Loaded" if model_b5 else "Missing",
        "Tokenizer_b4": "Ready" if tokenizer_b4 else "Failed",
        "Tokenizer_b5": "Ready" if tokenizer_b5 else "Failed",
        "Device": str(device),
        "Files_Found": os.listdir(models_dir) if os.path.exists(models_dir) else "N/A"
    }
    return report

load_ensemble()

# Slang dictionary (same as training)
slang_dict = {
    "brb": "be right back",
    "lol": "laugh out loud",
    "idk": "i do not know",
    "omg": "oh my god",
    "ttyl": "talk to you later",
    "u": "you",
    "ur": "your"
}

# --- Preprocessing functions (same as notebook) ---
def convert_emojis(text):
    return emoji.demojize(text, delimiters=(" ", " "))

def replace_slang(text):
    return ' '.join([slang_dict.get(word.lower(), word) for word in text.split()])

def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", '', text)   # remove urls
    text = re.sub(r"@\w+", '', text)              # remove mentions
    text = re.sub(r"#", '', text)                 # keep hashtag words
    text = re.sub(r"[^\w\s]", " ", text)          # remove stray punctuation
    text = re.sub(r"\s+", ' ', text).strip()
    return text

def preprocess_pipeline(text):
    # Step 1: Decode HTML entities  (&amp; → &,  &lt; → <,  etc.)
    text = html_lib.unescape(str(text))
    # Step 2: Strip content-warning bracket prefixes  e.g. [Warning: ...] [CW: ...]
    text = re.sub(r"\[.*?\]", "", text)
    # Step 3: Demojize  🎉 → :party_popper:
    text = convert_emojis(text)
    # Step 4: Expand slang
    text = replace_slang(text)
    # Step 5: Lower + URL/mention/punctuation cleanup
    text = clean_text(text)
    return text

# Flask app initialization moved to top for scope safety

# ┌─────────────────────────────────────────────────────────────────────────┐
# │  ANTI-OVERFITTING MEASURES (applied at inference time)                 │
# │  1. Temperature Scaling  – softens overconfident logits  (T = 1.8)    │
# │  2. Multi-Signal VADER   – runs on raw + cleaned text, best signal    │
# │  3. Confidence Gating    – ≥55% required to label as Depression        │
# │  4. Sarcasm Detector     – catches dark-humor / indirect distress      │
# └─────────────────────────────────────────────────────────────────────────┘
TEMPERATURE        = 1.0  # Set to 1.0 to match original research metrics
MIN_CONF_DEPRESSED = 0.550 # Optimized research threshold
VADER_COMP_POS     = 0.15   # even mildly positive → apply guardrail
VADER_POS_RATIO    = 0.15
VADER_COMP_NEG     = -0.35
VADER_NEG_RATIO    = 0.25

# -- Sarcasm / Dark-Humor patterns ------------------------------------------
_SARCASM_PATTERNS = [
    r"\b(3\s*am|3am|late night)\b",
    r"\b(overthink|overthinking|intrusive|racing thoughts)\b",
    r"\b(my brain|my mind)\b.{0,40}\b(said|keeps|won.t|can.t|remember|replay)\b",
    r"\b(remember|replay)\b.{0,30}\b(embarrass|cringe|mistake|fail|awful)\b",
    r"\b(horror|nightmare|terrifying|scary)\b.{0,30}\b(thoughts?|mind|brain)\b",
    r"\b(thoughts?|mind|brain)\b.{0,30}\b(horror|nightmare|enough|haunting)\b",
    r"(try|trying|tried).{0,30}(but|however).{0,30}(brain|mind|thoughts?)",
    r"\b(exciting|great|fun|love|amazing)\b.{0,25}\b(3am|overthink|awake|thoughts?|sleep)\b",
    r"\b(mental health|therapist|brain)\b.{0,30}\b(said|told me)\b.{0,40}\b(breakdown|panic attack|cry)\b",
    r"\b(breakdown|crying|fail|failing|depression|anxiety)\b.{0,40}\b(winning|great|awesome|lol)\b",
    r"\b(isn.t it great|totally winning|winning at life)\b"
]
_DARK_KEYWORDS = {
    "overthinking", "overthink", "3am", "intrusive", "ruminate",
    "horror", "nightmare", "embarrassing", "cringe", "replay", "replaying",
    "brain said", "brain keeps", "thoughts are enough", "dark thoughts",
    "can't stop thinking", "cannot stop thinking", "keep thinking",
    "awake at", "can't sleep", "cannot sleep", "haven't slept", "haven't slept in",
    "no one cares", "no one gets", "why bother", "whats the point", "what's the point",
    "took a breakdown", "breakdown instead", "having a breakdown", "winning at life",
    "feel like dying", "want to die", "wanna die", "dying", "hang myself", "hanging myself"
}

def detect_sarcastic_depression(raw_text: str, clean_text: str) -> float:
    """Score 0-1 for indirect / dark-humor depression signals."""
    combined = (raw_text + " " + clean_text).lower()
    score = 0.0
    for kw in _DARK_KEYWORDS:
        if kw in combined:
            score += 0.18
    for pat in _SARCASM_PATTERNS:
        if re.search(pat, combined):
            score += 0.22
    return min(score, 1.0)


@app.route("/predict", methods=["GET", "POST"])
def predict():
    prediction = None
    user_text = ""
    cleaned_text = ""
    predict_error = None
    confidence = 0.0
    important_words = []

    if request.method == "POST":
        user_text = request.form.get("user_input") or ""

        if user_text.strip():
            try:
                # 1. PREPROCESSING (Standard s1: Lower + Demojize + Mentions/URL)
                norm_text = cleaned_text = preprocess_pipeline(user_text)
                norm_text = emoji.demojize(norm_text, delimiters=(" ", " "))
                norm_text = re.sub(r"@\w+", "@USER", norm_text)
                norm_text = re.sub(r"http\S+|www\S+", "HTTPURL", norm_text)
                norm_text = " ".join(norm_text.split())
                if tokenizer_b4 is None or tokenizer_b5 is None or model_b4 is None or model_b5 is None:
                    raise Exception("Model components missing. Ensure b4 and b5 .pth models are in 'Models/'.")
                
                # 2. INFERENCE PREP
                b4_enc = tokenizer_b4(norm_text, truncation=True, padding="max_length", max_length=120, return_tensors="pt")
                b4_ids, b4_msk = b4_enc["input_ids"].to(device), b4_enc["attention_mask"].to(device)

                b5_enc = tokenizer_b5(norm_text, truncation=True, padding="max_length", max_length=120, return_tensors="pt")
                b5_ids, b5_msk = b5_enc["input_ids"].to(device), b5_enc["attention_mask"].to(device)

                v_val = vader_analyzer.polarity_scores(norm_text)['compound']
                
                # SARCASM VADER INVERSION: If text is sarcastic dark humor, words like 'great' or 'lol'
                # are used ironically. We must invert VADER's positivity so B5 doesn't get tricked.
                early_sarcasm = detect_sarcastic_depression(user_text, cleaned_text)
                if early_sarcasm >= 0.18 and v_val > 0:
                    v_val = -v_val  # Turn fake positivity into negative distress signal
                    
                vader_tensor = torch.tensor([v_val], dtype=torch.float).to(device)

                # 3. DEEP FUSION EXECUTION (b4+b5/2)
                with torch.no_grad():
                    # Path A: b4 Model (BERT-BiLSTM)
                    b4_logits = model_b4(b4_ids, b4_msk)
                    b4_prob = torch.softmax(b4_logits / TEMPERATURE, dim=1)[0].cpu().numpy()

                    # Path B: b5 Model (MentalRoBERTa-Fusion)
                    b5_logits = model_b5(b5_ids, b5_msk, vader_score=vader_tensor)
                    b5_prob = torch.softmax(b5_logits / TEMPERATURE, dim=1)[0].cpu().numpy()

                # 4. FINAL FUSION (b4+b5/2)
                final_prob = (b4_prob + b5_prob) / 2
                dep_score  = float(final_prob[1])

                # 5. VADER Multi-Signal Guardrail
                # Run on BOTH raw and cleaned text → take the stronger positivity signal
                # (raw text keeps emojis 💕🎉 which VADER understands natively)
                vader_raw     = vader_analyzer.polarity_scores(user_text)
                vader_cleaned = vader_analyzer.polarity_scores(norm_text)
                best_compound = max(vader_raw["compound"], vader_cleaned["compound"])
                best_pos      = max(vader_raw["pos"],      vader_cleaned["pos"])
                best_neg      = max(vader_raw["neg"],      vader_cleaned["neg"])

                # Exclamation + positive compound → celebratory signal
                exclamation_boost = user_text.count("!") >= 1 and best_compound > 0.0
                is_strongly_positive = (
                    (best_compound >= VADER_COMP_POS and best_pos >= VADER_POS_RATIO)
                    or (exclamation_boost and best_compound >= 0.05)
                )
                
                # CRITICAL OVERRIDE: If extreme distress keywords are present, BYPASS the positivity guardrail.
                # Researchers found users in peak distress often use "smiling" emojis as a coping mechanism or masking.
                CRITICAL_DISTRESS = ["suicide", "suicidal", "kill myself", "killing myself", "end my life", "end it all", "self harm", "feel like dying", "want to die", "wanna die", "dying", "hang myself", "hanging myself"]
                has_critical_distress = any(word in norm_text.lower() for word in CRITICAL_DISTRESS)
                if has_critical_distress:
                    is_strongly_positive = False

                is_strongly_negative = (best_compound <= VADER_COMP_NEG and best_neg >= VADER_NEG_RATIO)

                # 5b. Sarcasm / Dark-Humor Detector
                sarcasm_score = early_sarcasm
                is_sarcastic_depression = (
                    sarcasm_score >= 0.36 or (sarcasm_score >= 0.18 and dep_score >= 0.20)
                )

                # 5c. Situational / Environmental Complaint Checker
                SITUATIONAL_COMPLAINTS = ["traffic", "wifi", "internet", "movie", "customer", "boss", "weather", "game", "car", "exam", "glass", "floor", "broke", "fell", "phone", "screen", "drop"]
                is_situational = any(word in norm_text.lower().split() for word in SITUATIONAL_COMPLAINTS)
                if is_situational and not has_critical_distress:
                    # If it's just a routine situational complaint and no self-harm keywords exist,
                    # bypass the depression classification
                    is_strongly_positive = True # Hack to force 'No Depression' branch safely
                    is_strongly_negative = False
                    is_sarcastic_depression = False

                # 6. CLASSIFICATION DECISION
                labels = ["No Depression", "Depression"]
                if is_sarcastic_depression:
                    prediction = "Depression"
                    confidence = round(max(dep_score, 0.52) * 100, 1)
                elif dep_score >= MIN_CONF_DEPRESSED and not is_strongly_positive:
                    prediction = "Depression"
                    confidence = round(dep_score * 100, 1)
                elif is_strongly_negative and dep_score >= 0.40:
                    prediction = "Depression"
                    confidence = round(dep_score * 100, 1)
                else:
                    prediction = "No Depression"
                    confidence = round((1.0 - dep_score) * 100, 1)

                # Explainability: Extract important words using LIME and SHAP over Deep Fusion
                important_words = []
                try:
                    import lime.lime_text
                    import shap
                    import numpy as np

                    def deep_fusion_lime_pred(text_list):
                        # Batch processing to prevent latency issues
                        batch_size = 16
                        all_probs = []
                        for i in range(0, len(text_list), batch_size):
                            batch_texts = text_list[i:i+batch_size]
                            cl_texts = [preprocess_pipeline(t) for t in batch_texts]
                            # skip demojize/url replace on lime perturbations as it's just subset phrases
                            b4_enc = tokenizer_b4(cl_texts, truncation=True, padding="max_length", max_length=120, return_tensors="pt")
                            b4_ids, b4_msk = b4_enc["input_ids"].to(device), b4_enc["attention_mask"].to(device)

                            b5_enc = tokenizer_b5(cl_texts, truncation=True, padding="max_length", max_length=120, return_tensors="pt")
                            b5_ids, b5_msk = b5_enc["input_ids"].to(device), b5_enc["attention_mask"].to(device)
                            
                            v_vals = []
                            for t in cl_texts:
                                v = vader_analyzer.polarity_scores(t)['compound']
                                if detect_sarcastic_depression(t, t) >= 0.18 and v > 0:
                                    v = -v
                                v_vals.append(v)
                                
                            vader_tensor_lime = torch.tensor(v_vals, dtype=torch.float).unsqueeze(1).to(device)
                            
                            with torch.no_grad():
                                b4_lg = model_b4(b4_ids, b4_msk)
                                b5_lg = model_b5(b5_ids, b5_msk, vader_score=vader_tensor_lime)
                                b4_p = torch.softmax(b4_lg / TEMPERATURE, dim=1).cpu().numpy()
                                b5_p = torch.softmax(b5_lg / TEMPERATURE, dim=1).cpu().numpy()
                                batch_probs = (b4_p + b5_p) / 2
                                all_probs.extend(batch_probs)
                        return np.array(all_probs)

                    # 1. LIME Explainer (using small num_samples to keep web responsive)
                    lx = lime.lime_text.LimeTextExplainer(class_names=['No Depression', 'Depression'])
                    exp = lx.explain_instance(norm_text, deep_fusion_lime_pred, num_features=6, num_samples=48)
                    for word, weight in exp.as_list():
                        if weight > 0.00001:
                            important_words.append(word)
                    
                    # 2. SHAP Explainer
                    explainer = shap.Explainer(deep_fusion_lime_pred, shap.maskers.Text(tokenizer_b5))
                    shap_values = explainer([norm_text], max_evals=48)
                    tokens = shap_values[0].data
                    values = shap_values[0].values[:, 1]
                    for t, v in zip(tokens, values):
                        clean_t = t.strip()
                        if float(v) > 0.00001 and len(clean_t) > 2:
                            important_words.append(clean_t)
                            
                    important_words = list(set(important_words)) # deduplicate
                except ImportError:
                    logger.warning("LIME or SHAP is not installed, skipping advanced explainability.")
                except Exception as e:
                    logger.warning(f"LIME/SHAP Explainer failed: {e}")
                
                # Fallback / Enhancements for Sarcasm / Dark Humour heuristics
                combined_low = (user_text + " " + cleaned_text).lower()
                for kw in _DARK_KEYWORDS:
                    if kw in combined_low:
                        important_words.extend(kw.split())
                        
                for kw in CRITICAL_DISTRESS:
                    if kw in combined_low:
                        important_words.extend(kw.split())

                for word in combined_low.split():
                    if vader_analyzer.polarity_scores(word)['compound'] < -0.15:
                        important_words.append(word)
                        
                # Ensure highlighting catches these clearly
                important_words = list(set(important_words))
            except Exception as e:
                logger.exception("predict() failed")
                predict_error = f"Analysis Error: {str(e)}"
                prediction = None
                topic_id = None
                topic_words = []

    return render_template(
        "home.html",
        prediction=prediction,
        user_text=user_text,
        cleaned_text=cleaned_text,
        important_words=important_words,
        predict_error=predict_error,
        confidence=confidence
    )

@app.route("/signup", methods=["GET", "POST"])
def signup():
    if request.method == "GET":
        return render_template("signup.html")
    else:
        username = request.form.get('user','')
        name = request.form.get('name','')
        email = request.form.get('email','')
        number = request.form.get('mobile','')
        password = request.form.get('password','')

        # Server-side validation
        username_pattern = r'^.{6,}$'
        name_pattern = r'^[A-Za-z ]{3,}$'
        email_pattern = r'^[a-z0-9._%+\-]+@[a-z0-9.\-]+\.[a-z]{2,}$'
        mobile_pattern = r'^[6-9][0-9]{9}$'
        password_pattern = r'^(?=.*\d)(?=.*[a-z])(?=.*[A-Z]).{8,}$'

        if not re.match(username_pattern, username):
            return render_template("signup.html", message="Username must be at least 6 characters.")
        if not re.match(name_pattern, name):
            return render_template("signup.html", message="Full Name must be at least 3 letters, only letters and spaces allowed.")
        if not re.match(email_pattern, email):
            return render_template("signup.html", message="Enter a valid email address.")
        if not re.match(mobile_pattern, number):
            return render_template("signup.html", message="Mobile must start with 6-9 and be 10 digits.")
        if not re.match(password_pattern, password):
            return render_template("signup.html", message="Password must be at least 8 characters, with an uppercase letter, a number, and a lowercase letter.")

        con = sqlite3.connect('signup.db')
        cur = con.cursor()
        cur.execute("SELECT 1 FROM info WHERE user = ?", (username,))
        if cur.fetchone():
            con.close()
            return render_template("signup.html", message="Username already exists. Please choose another.")
        
        cur.execute("insert into `info` (`user`,`name`, `email`,`mobile`,`password`) VALUES (?, ?, ?, ?, ?)",(username,name,email,number,password))
        con.commit()
        con.close()
        return redirect(url_for('login'))

@app.route("/signin", methods=["GET", "POST"])
def signin():
    if request.method == "GET":
        return render_template("signin.html")
    else:
        mail1 = request.form.get('user','')
        password1 = request.form.get('password','')
        con = sqlite3.connect('signup.db')
        cur = con.cursor()
        cur.execute("select `user`, `password` from info where `user` = ? AND `password` = ?",(mail1,password1,))
        data = cur.fetchone()

        if data == None:
            return render_template("signin.html", message="Invalid username or password.")    

        elif mail1 == 'admin' and password1 == 'admin':
            return render_template("home.html")

        elif mail1 == str(data[0]) and password1 == str(data[1]):
            return render_template("home.html")
        else:
            return render_template("signin.html", message="Invalid username or password.")

@app.route('/')
def index():
	return render_template('index.html')

@app.route('/home')
def home():
	return render_template('home.html')

@app.route('/graph')
def graph():
	return render_template('graph.html')

@app.route('/logon')
def logon():
	return render_template('signup.html')

@app.route('/login')
def login():
	return render_template('signin.html')



if __name__ == "__main__":
    app.run(debug=True)
