from flask import Flask, render_template, request
import pandas as pd
from sklearn.svm import LinearSVC
from sklearn.feature_extraction.text import TfidfVectorizer
import PyPDF2

app = Flask(__name__)

# =========================
df = pd.read_csv("dataset/career_data.csv")


# =========================
def normalize(text):
    text = text.lower()
    text = text.replace("ml", "machine learning")
    text = text.replace("ai", "artificial intelligence")
    text = text.replace("dsa", "data structures algorithms")
    text = text.replace(",", " ")
    return text


# =========================
def extract_resume_text(file):
    text = ""
    if file:
        pdf = PyPDF2.PdfReader(file)
        for page in pdf.pages:
            text += page.extract_text() or ""
    return text
# =========================
df["Skills"] = df["Skills"].apply(normalize)
df["Interest"] = df["Interest"].apply(normalize)

# skills ko double weight diya (accuracy boost)
df["Input"] = df["Skills"] + " " + df["Skills"] + " " + df["Interest"]


# =========================
# 5️⃣ VECTOR + MODEL
# =========================
cv = TfidfVectorizer(
    ngram_range=(1,3),
    min_df=2,
    stop_words="english"
)

X_vector = cv.fit_transform(df["Input"])
model = LinearSVC()
model.fit(X_vector, df["Career"])


# =========================
# 6️⃣ CAREER DATABASE
# =========================
career_info = {

    "AI Engineer": {
        "skills": "Python, Machine Learning, Deep Learning",
        "salary": "₹8-20 LPA",
        "roadmap": "Python → ML → DL → Projects",
        "skills_list": ["Python","Machine Learning","Deep Learning"]
    },

    "Data Analyst": {
        "skills": "Python, SQL, Excel, Power BI",
        "salary": "₹6-12 LPA",
        "roadmap": "Excel → SQL → Python → Power BI",
        "skills_list": ["Python","SQL","Excel","Power BI"]
    },

    "Software Developer": {
        "skills": "Python, DSA, OOP, Git",
        "salary": "₹5-18 LPA",
        "roadmap": "DSA → OOP → Projects",
        "skills_list": ["Python","DSA","OOP","Git"]
    },

    "Cloud Engineer": {
        "skills": "AWS, Azure, Linux, Docker",
        "salary": "₹6-25 LPA",
        "roadmap": "Linux → Cloud → AWS",
        "skills_list": ["AWS","Azure","Linux","Docker"]
    },

    "Data Scientist": {
        "skills": "Python, Pandas, NumPy, Statistics",
        "salary": "₹8-22 LPA",
        "roadmap": "Python → Statistics → ML → Projects",
        "skills_list": ["Python","Pandas","NumPy","Statistics"]
    },

    "ML Engineer": {
        "skills": "Python, TensorFlow, PyTorch, ML",
        "salary": "₹8-25 LPA",
        "roadmap": "Python → ML → DL → Deployment",
        "skills_list": ["Python","TensorFlow","PyTorch","Machine Learning"]
    },

    "Frontend Developer": {
        "skills": "HTML, CSS, JavaScript, React",
        "salary": "₹4-15 LPA",
        "roadmap": "HTML → CSS → JS → React",
        "skills_list": ["HTML","CSS","JavaScript","React"]
    },

    "Backend Developer": {
        "skills": "Python, Django, Flask, SQL",
        "salary": "₹5-18 LPA",
        "roadmap": "Python → Flask → Django → APIs",
        "skills_list": ["Python","Django","Flask","SQL"]
    },

    "Business Analyst": {
        "skills": "SQL, Power BI, Excel, Reporting",
        "salary": "₹6-15 LPA",
        "roadmap": "Excel → SQL → BI Tools",
        "skills_list": ["SQL","Power BI","Excel","Reporting"]
    },

    "DevOps Engineer": {
        "skills": "AWS, Docker, Kubernetes, CI/CD",
        "salary": "₹7-25 LPA",
        "roadmap": "Linux → Docker → Kubernetes → AWS",
        "skills_list": ["AWS","Docker","Kubernetes","CI/CD"]
    }
}



# =========================
# 7️⃣ ROUTES
# =========================
@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    skills = request.form.get("skills") or ""
    interest = request.form.get("interest") or ""

    resume = request.files.get("resume")
    resume_text = extract_resume_text(resume)

    input_text = normalize(skills + " " + interest + " " + resume_text)

    # SKILL EXTRACTION
    skill_keywords = [
        "python", "machine learning", "deep learning",
        "tensorflow", "pytorch", "sql", "excel",
        "power bi", "aws", "docker", "kubernetes",
        "linux", "react", "javascript", "html",
        "css", "django", "flask", "statistics",
        "pandas", "numpy", "git", "devops", "cloud"
    ]

    found_skills = []

    for skill in skill_keywords:
        if skill in input_text:
            found_skills.append(skill)

    # CAREER SCORING
    career_scores = {
        "AI Engineer": 0,
        "Data Analyst": 0,
        "Software Developer": 0,
        "Cloud Engineer": 0,
        "Data Scientist": 0,
        "ML Engineer": 0,
        "Frontend Developer": 0,
        "Backend Developer": 0,
        "Business Analyst": 0,
        "DevOps Engineer": 0
    }

    # career_map yahan rahega...

    career_map = {
    "python": ["AI Engineer", "Data Scientist", "ML Engineer", "Backend Developer"],
    "machine learning": ["AI Engineer", "ML Engineer", "Data Scientist"],
    "deep learning": ["AI Engineer", "ML Engineer"],
    "tensorflow": ["AI Engineer", "ML Engineer"],
    "pytorch": ["AI Engineer", "ML Engineer"],
    "sql": ["Data Analyst", "Business Analyst", "Backend Developer", "Data Scientist"],
    "excel": ["Data Analyst", "Business Analyst"],
    "power bi": ["Data Analyst", "Business Analyst"],
    "aws": ["Cloud Engineer", "DevOps Engineer"],
    "docker": ["Cloud Engineer", "DevOps Engineer"],
    "kubernetes": ["Cloud Engineer", "DevOps Engineer"],
    "linux": ["Cloud Engineer", "DevOps Engineer"],
    "react": ["Frontend Developer"],
    "javascript": ["Frontend Developer"],
    "html": ["Frontend Developer"],
    "css": ["Frontend Developer"],
    "django": ["Backend Developer"],
    "flask": ["Backend Developer"],
    "statistics": ["Data Scientist", "Data Analyst"],
    "pandas": ["Data Scientist", "Data Analyst"],
    "numpy": ["Data Scientist"],
    "git": ["Software Developer", "DevOps Engineer"],
    "cloud": ["Cloud Engineer"],
    "devops": ["DevOps Engineer"]
}

    for skill in found_skills:
        if skill in career_map:
            for career in career_map[skill]:
                career_scores[career] += 1

    input_vector = cv.transform([input_text])
    ml_prediction = model.predict(input_vector)[0]

    if ml_prediction in career_scores:
        career_scores[ml_prediction] += 2

    result = max(career_scores, key=career_scores.get)

    top_careers = sorted(
        career_scores.items(),
        key=lambda x: x[1],
        reverse=True
    )[:3]

    confidence = round(
        (max(career_scores.values()) /
         (sum(career_scores.values()) + 1)) * 100,
        2
    )

    details = career_info.get(result, {
        "skills": "N/A",
        "salary": "N/A",
        "roadmap": "N/A",
        "skills_list": []
    })

    # matched skills code
    from flask import Flask, render_template, request
import pandas as pd
from sklearn.svm import LinearSVC
from sklearn.feature_extraction.text import TfidfVectorizer
import PyPDF2

app = Flask(__name__)

# =========================
# 1️⃣ LOAD DATA
# =========================
df = pd.read_csv("dataset/career_data.csv")


# =========================
# 2️⃣ TEXT NORMALIZATION
# =========================
def normalize(text):
    text = text.lower()
    text = text.replace("ml", "machine learning")
    text = text.replace("ai", "artificial intelligence")
    text = text.replace("dsa", "data structures algorithms")
    text = text.replace(",", " ")
    return text


# =========================
# 3️⃣ RESUME TEXT EXTRACTION
# =========================
def extract_resume_text(file):
    text = ""
    if file:
        pdf = PyPDF2.PdfReader(file)
        for page in pdf.pages:
            text += page.extract_text() or ""
    return text


# =========================
# 4️⃣ PREPROCESS DATASET
# =========================
df["Skills"] = df["Skills"].apply(normalize)
df["Interest"] = df["Interest"].apply(normalize)

# skills ko double weight diya (accuracy boost)
df["Input"] = df["Skills"] + " " + df["Skills"] + " " + df["Interest"]


# =========================
# 5️⃣ VECTOR + MODEL
# =========================
cv = TfidfVectorizer(
    ngram_range=(1,3),
    min_df=2,
    stop_words="english"
)

X_vector = cv.fit_transform(df["Input"])
model = LinearSVC()
model.fit(X_vector, df["Career"])


# =========================
# 6️⃣ CAREER DATABASE
# =========================
career_info = {

    "AI Engineer": {
        "skills": "Python, Machine Learning, Deep Learning",
        "salary": "₹8-20 LPA",
        "roadmap": "Python → ML → DL → Projects",
        "skills_list": ["Python","Machine Learning","Deep Learning"]
    },

    "Data Analyst": {
        "skills": "Python, SQL, Excel, Power BI",
        "salary": "₹6-12 LPA",
        "roadmap": "Excel → SQL → Python → Power BI",
        "skills_list": ["Python","SQL","Excel","Power BI"]
    },

    "Software Developer": {
        "skills": "Python, DSA, OOP, Git",
        "salary": "₹5-18 LPA",
        "roadmap": "DSA → OOP → Projects",
        "skills_list": ["Python","DSA","OOP","Git"]
    },

    "Cloud Engineer": {
        "skills": "AWS, Azure, Linux, Docker",
        "salary": "₹6-25 LPA",
        "roadmap": "Linux → Cloud → AWS",
        "skills_list": ["AWS","Azure","Linux","Docker"]
    },

    "Data Scientist": {
        "skills": "Python, Pandas, NumPy, Statistics",
        "salary": "₹8-22 LPA",
        "roadmap": "Python → Statistics → ML → Projects",
        "skills_list": ["Python","Pandas","NumPy","Statistics"]
    },

    "ML Engineer": {
        "skills": "Python, TensorFlow, PyTorch, ML",
        "salary": "₹8-25 LPA",
        "roadmap": "Python → ML → DL → Deployment",
        "skills_list": ["Python","TensorFlow","PyTorch","Machine Learning"]
    },

    "Frontend Developer": {
        "skills": "HTML, CSS, JavaScript, React",
        "salary": "₹4-15 LPA",
        "roadmap": "HTML → CSS → JS → React",
        "skills_list": ["HTML","CSS","JavaScript","React"]
    },

    "Backend Developer": {
        "skills": "Python, Django, Flask, SQL",
        "salary": "₹5-18 LPA",
        "roadmap": "Python → Flask → Django → APIs",
        "skills_list": ["Python","Django","Flask","SQL"]
    },

    "Business Analyst": {
        "skills": "SQL, Power BI, Excel, Reporting",
        "salary": "₹6-15 LPA",
        "roadmap": "Excel → SQL → BI Tools",
        "skills_list": ["SQL","Power BI","Excel","Reporting"]
    },

    "DevOps Engineer": {
        "skills": "AWS, Docker, Kubernetes, CI/CD",
        "salary": "₹7-25 LPA",
        "roadmap": "Linux → Docker → Kubernetes → AWS",
        "skills_list": ["AWS","Docker","Kubernetes","CI/CD"]
    }
}



# =========================
# 7️⃣ ROUTES
# =========================
@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    skills = request.form.get("skills") or ""
    interest = request.form.get("interest") or ""

    resume = request.files.get("resume")
    resume_text = extract_resume_text(resume)

    input_text = normalize(skills + " " + interest + " " + resume_text)

    # SKILL EXTRACTION
    skill_keywords = [
        "python", "machine learning", "deep learning",
        "tensorflow", "pytorch", "sql", "excel",
        "power bi", "aws", "docker", "kubernetes",
        "linux", "react", "javascript", "html",
        "css", "django", "flask", "statistics",
        "pandas", "numpy", "git", "devops", "cloud"
    ]

    found_skills = []

    for skill in skill_keywords:
        if skill in input_text:
            found_skills.append(skill)

    # CAREER SCORING
    career_scores = {
        "AI Engineer": 0,
        "Data Analyst": 0,
        "Software Developer": 0,
        "Cloud Engineer": 0,
        "Data Scientist": 0,
        "ML Engineer": 0,
        "Frontend Developer": 0,
        "Backend Developer": 0,
        "Business Analyst": 0,
        "DevOps Engineer": 0
    }

    # career_map yahan rahega...

    career_map = {
    "python": ["AI Engineer", "Data Scientist", "ML Engineer", "Backend Developer"],
    "machine learning": ["AI Engineer", "ML Engineer", "Data Scientist"],
    "deep learning": ["AI Engineer", "ML Engineer"],
    "tensorflow": ["AI Engineer", "ML Engineer"],
    "pytorch": ["AI Engineer", "ML Engineer"],
    "sql": ["Data Analyst", "Business Analyst", "Backend Developer", "Data Scientist"],
    "excel": ["Data Analyst", "Business Analyst"],
    "power bi": ["Data Analyst", "Business Analyst"],
    "aws": ["Cloud Engineer", "DevOps Engineer"],
    "docker": ["Cloud Engineer", "DevOps Engineer"],
    "kubernetes": ["Cloud Engineer", "DevOps Engineer"],
    "linux": ["Cloud Engineer", "DevOps Engineer"],
    "react": ["Frontend Developer"],
    "javascript": ["Frontend Developer"],
    "html": ["Frontend Developer"],
    "css": ["Frontend Developer"],
    "django": ["Backend Developer"],
    "flask": ["Backend Developer"],
    "statistics": ["Data Scientist", "Data Analyst"],
    "pandas": ["Data Scientist", "Data Analyst"],
    "numpy": ["Data Scientist"],
    "git": ["Software Developer", "DevOps Engineer"],
    "cloud": ["Cloud Engineer"],
    "devops": ["DevOps Engineer"]
}

    for skill in found_skills:
        if skill in career_map:
            for career in career_map[skill]:
                career_scores[career] += 1

    input_vector = cv.transform([input_text])
    ml_prediction = model.predict(input_vector)[0]

    if ml_prediction in career_scores:
        career_scores[ml_prediction] += 2

    result = max(career_scores, key=career_scores.get)

    top_careers = sorted(
        career_scores.items(),
        key=lambda x: x[1],
        reverse=True
    )[:3]

    confidence = round(
        (max(career_scores.values()) /
         (sum(career_scores.values()) + 1)) * 100,
        2
    )

    details = career_info.get(result, {
        "skills": "N/A",
        "salary": "N/A",
        "roadmap": "N/A",
        "skills_list": []
    })

    career_skills = [normalize(s) for s in details["skills_list"]]

    matched = []
    missing = []

    for skill in career_skills:
        if skill in input_text:
            matched.append(skill)
        else:
            missing.append(skill)

    total = len(career_skills)

    match_percent = round(
        (len(matched) / total) * 100,
        2
    ) if total else 0
    # salary code

    if match_percent < 40:
        details["salary"] = "₹2-5 LPA"
    elif match_percent < 70:
        details["salary"] = "₹5-12 LPA"
    else:
        details["salary"] = "₹12-25 LPA"

    return render_template(
        "index.html",
        result=result,
        details=details,
        matched=matched,
        missing=missing,
        match_percent=match_percent,
        confidence=confidence,
        top_careers=top_careers,
        found_skills=found_skills
    )

# =========================
# 8️⃣ RUN APP
# =========================
if __name__ == "__main__":
    app.run(debug=True)