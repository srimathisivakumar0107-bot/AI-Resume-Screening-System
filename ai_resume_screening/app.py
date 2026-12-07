
from flask import Flask, render_template, request, redirect, url_for, flash, session, send_file
import mysql.connector
import os
from dotenv import load_dotenv
load_dotenv()
import re
import PyPDF2

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename


app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET_KEY")

UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024


# ---------------- DATABASE CONNECTION ----------------

def get_db_connection():
    return mysql.connector.connect(
        host=os.environ.get("DB_HOST"),
        port=int(os.environ.get("DB_PORT", 4000)),
        user=os.environ.get("DB_USER"),
        password=os.environ.get("DB_PASSWORD"),
        database=os.environ.get("DB_NAME"),
        ssl_ca=os.path.join(os.path.dirname(__file__), "isrgrootx1.pem"),
        ssl_verify_cert=True
    )

# ---------------- SKILL DATABASE ----------------

SKILL_ALIASES = {
    "python": ["python programming"],
    "sql": ["structured query language"],
    "machine learning": ["ml"],
    "deep learning": [],
    "data analysis": ["data analytics"],
    "excel": ["microsoft excel"],
    "power bi": ["powerbi"],
    "tableau": [],
    "java": ["java programming"],
    "c++": ["cpp"],
    "c": ["c programming", "c language"],
    "html": [],
    "css": [],
    "javascript": ["js"],
    "flask": [],
    "django": [],
    "tensorflow": [],
    "pandas": [],
    "numpy": [],
    "opencv": ["open cv"],
    "data visualization": [],
    "statistics": ["statistical analysis"],
    "mysql": [],
    "mongodb": [],
    "git": ["github"],
    "aws": ["amazon web services"],
    "cloud computing": [],
    "artificial intelligence": ["ai"],
    "scikit-learn": ["sklearn"],
    "nlp": ["natural language processing"],
    "computer vision": [],
    "pytorch": [],
    "linux": [],
    "rest api": ["restful api"],
    "php": [],
    "react": ["react.js"],
    "node.js": ["nodejs"],
    "bootstrap": [],
    "powerpoint": ["microsoft powerpoint"],
    "word": ["microsoft word", "ms word"]
}


LEARNING_RESOURCES = {
    "python": "Learn Python basics, functions, OOP and build practical projects.",
    "sql": "Practice SQL queries, joins, subqueries and database design.",
    "machine learning": "Study supervised learning, unsupervised learning and model evaluation.",
    "deep learning": "Learn neural networks, CNN, RNN and TensorFlow.",
    "data analysis": "Practice data cleaning, Pandas and data visualization.",
    "excel": "Learn formulas, Pivot Tables and Excel dashboards.",
    "power bi": "Learn Power BI dashboards, DAX and data modeling.",
    "tableau": "Practice Tableau charts and interactive dashboards.",
    "java": "Study Java programming and object-oriented concepts.",
    "c++": "Practice C++ programming and data structures.",
    "c": "Learn C programming, pointers and data structures.",
    "html": "Learn HTML structure, forms and semantic elements.",
    "css": "Practice CSS, Flexbox, Grid and responsive design.",
    "javascript": "Learn JavaScript fundamentals and DOM manipulation.",
    "flask": "Build Python web applications using Flask.",
    "django": "Learn Django models, views and templates.",
    "tensorflow": "Build machine learning models using TensorFlow.",
    "pandas": "Learn Pandas dataframes and data manipulation.",
    "numpy": "Practice NumPy arrays and numerical operations.",
    "opencv": "Learn image processing and computer vision.",
    "data visualization": "Learn charts, dashboards and data storytelling.",
    "statistics": "Study probability, statistics and hypothesis testing.",
    "mysql": "Practice MySQL queries and database management.",
    "mongodb": "Learn MongoDB collections and document databases.",
    "git": "Practice Git version control and GitHub workflows.",
    "aws": "Study AWS cloud fundamentals and core services.",
    "cloud computing": "Learn cloud infrastructure and deployment.",
    "artificial intelligence": "Study AI concepts and practical applications.",
    "scikit-learn": "Practice machine learning algorithms using Scikit-learn.",
    "nlp": "Learn text processing, tokenization and NLP models.",
    "computer vision": "Study image processing and computer vision projects.",
    "pytorch": "Learn tensors, neural networks and model training.",
    "linux": "Practice Linux commands and system administration.",
    "rest api": "Learn API development, HTTP methods and JSON.",
    "php": "Learn PHP fundamentals and database connectivity.",
    "react": "Learn React components, props and state.",
    "node.js": "Practice backend development using Node.js.",
    "bootstrap": "Learn responsive web design using Bootstrap.",
    "powerpoint": "Practice professional presentations and slide design.",
    "word": "Learn document formatting and professional report creation."
}


# ---------------- SKILL HELPERS ----------------

def split_skills(skill_text):
    if not skill_text:
        return []

    skills = re.split(r"[,;\n|]+", skill_text)

    return list(dict.fromkeys(
        skill.strip() for skill in skills if skill.strip()
    ))


def normalize_skill(skill):
    return re.sub(r"\s+", " ", str(skill).lower().strip())


def canonical_skill(skill):
    normalized = normalize_skill(skill)

    for canonical, aliases in SKILL_ALIASES.items():
        for alias in [canonical] + aliases:
            if normalized == normalize_skill(alias):
                return canonical

    return None


def get_recognized_skills(skill_text):
    recognized = []

    for skill in split_skills(skill_text):
        canonical = canonical_skill(skill)

        if canonical and canonical not in recognized:
            recognized.append(canonical)

    return recognized


def skill_matches_resume(skill, resume_text):
    skill = normalize_skill(skill)
    resume_text = normalize_skill(resume_text)

    aliases = SKILL_ALIASES.get(skill, []) + [skill]

    for alias in aliases:
        alias = normalize_skill(alias)

        pattern = (
            r"(?<![a-z0-9])"
            + re.escape(alias)
            + r"(?![a-z0-9])"
        )

        if re.search(pattern, resume_text):
            return True

    return False


def get_learning_recommendation(skill):
    return LEARNING_RESOURCES.get(
        normalize_skill(skill),
        "Study " + skill + " and practice it with a practical project."
    )


# ---------------- HYBRID AI & ML SCORING ----------------

def calculate_resume_score(resume_text, required_skills, job_text):

    if required_skills:
        matched = [
            skill for skill in required_skills
            if skill_matches_resume(skill, resume_text)
        ]

        skill_score = (
            len(matched) / len(required_skills)
        ) * 100
    else:
        skill_score = 0

    try:
        if not resume_text.strip() or not job_text.strip():
            ml_score = 0
        else:
            vectorizer = TfidfVectorizer(
                stop_words="english",
                ngram_range=(1, 2)
            )

            vectors = vectorizer.fit_transform([
                resume_text,
                job_text
            ])

            similarity = cosine_similarity(
                vectors[0:1],
                vectors[1:2]
            )[0][0]

            ml_score = float(similarity) * 100

    except ValueError:
        ml_score = 0

    if required_skills:
        final_score = (
            (skill_score * 0.60) +
            (ml_score * 0.40)
        )
    else:
        final_score = ml_score

    return round(final_score, 2)


def get_recommendation(score):
    if score >= 70:
        return "Highly Recommended"
    elif score >= 40:
        return "Moderate Match"
    return "Low Match"


def allowed_file(filename):
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() == "pdf"
    )


def get_latest_resume(candidate_id):
    db = get_db_connection()
    cursor = db.cursor(dictionary=True)

    try:
        cursor.execute("""
            SELECT *
            FROM resumes
            WHERE candidate_id = %s
            ORDER BY uploaded_at DESC, id DESC
            LIMIT 1
        """, (candidate_id,))

        return cursor.fetchone()

    finally:
        cursor.close()
        db.close()


# ---------------- HOME ----------------

@app.route("/")
def home():
    return render_template("index.html")


# ---------------- CANDIDATE REGISTER ----------------

@app.route("/candidate-register", methods=["GET", "POST"])
def candidate_register():

    if request.method == "POST":
        name = request.form.get("name", "").strip()
        email = request.form.get("email", "").strip()
        password = request.form.get("password", "")
        phone = request.form.get("phone", "").strip()

        if not name or not email or not password:
            flash("Please fill all required fields.")
            return redirect(url_for("candidate_register"))

        db = get_db_connection()
        cursor = db.cursor()

        try:
            hashed_password = generate_password_hash(password)

            cursor.execute("""
                INSERT INTO users (name, email, password, role)
                VALUES (%s, %s, %s, %s)
            """, (name, email, hashed_password, "candidate"))

            user_id = cursor.lastrowid

            cursor.execute("""
                INSERT INTO candidate
                (id, name, email, phone, skills, experience)
                VALUES (%s, %s, %s, %s, %s, %s)
            """, (user_id, name, email, phone, "", 0))

            db.commit()

            flash("Candidate registration successful!")
            return redirect(url_for("candidate_login"))

        except mysql.connector.Error:
            db.rollback()
            flash("Registration failed. Email may already exist.")

        finally:
            cursor.close()
            db.close()

    return render_template("candidate_register.html")


# ---------------- CANDIDATE LOGIN ----------------

@app.route("/candidate-login", methods=["GET", "POST"])
def candidate_login():

    if request.method == "POST":
        email = request.form.get("email", "").strip()
        password = request.form.get("password", "")

        db = get_db_connection()
        cursor = db.cursor(dictionary=True)

        try:
            cursor.execute("""
                SELECT *
                FROM users
                WHERE email = %s AND role = 'candidate'
            """, (email,))

            user = cursor.fetchone()

        finally:
            cursor.close()
            db.close()

        if user and check_password_hash(user["password"], password):
            session["user_id"] = user["id"]
            session["name"] = user["name"]
            session["role"] = "candidate"

            return redirect(url_for("candidate_dashboard"))

        flash("Invalid email or password.")

    return render_template("candidate_login.html")


# ---------------- CANDIDATE DASHBOARD ----------------

@app.route("/candidate-dashboard")
def candidate_dashboard():

    if session.get("role") != "candidate":
        return redirect(url_for("candidate_login"))

    return render_template(
        "candidate_dashboard.html",
        name=session.get("name")
    )


# ---------------- CANDIDATE PROFILE ----------------

@app.route("/candidate-profile", methods=["GET", "POST"])
def candidate_profile():

    if session.get("role") != "candidate":
        return redirect(url_for("candidate_login"))

    db = get_db_connection()
    cursor = db.cursor(dictionary=True)

    candidate_id = session["user_id"]

    try:
        if request.method == "POST":
            name = request.form.get("name", "").strip()
            phone = request.form.get("phone", "").strip()
            skills = request.form.get("skills", "").strip()
            experience = request.form.get("experience", "0")

            try:
                experience = max(0, int(experience))
            except (ValueError, TypeError):
                experience = 0

            cursor.execute("""
                UPDATE candidate
                SET name = %s,
                    phone = %s,
                    skills = %s,
                    experience = %s
                WHERE id = %s
            """, (name, phone, skills, experience, candidate_id))

            cursor.execute("""
                UPDATE users
                SET name = %s
                WHERE id = %s
            """, (name, candidate_id))

            db.commit()
            session["name"] = name
            flash("Profile updated successfully!")

        cursor.execute("""
            SELECT *
            FROM candidate
            WHERE id = %s
        """, (candidate_id,))

        candidate = cursor.fetchone()

    finally:
        cursor.close()
        db.close()

    return render_template(
        "candidate_profile.html",
        candidate=candidate
    )


# ---------------- UPLOAD RESUME ----------------

@app.route("/upload-resume", methods=["GET", "POST"])
def upload_resume():

    if session.get("role") != "candidate":
        return redirect(url_for("candidate_login"))

    if request.method == "POST":

        if "resume" not in request.files:
            flash("Please select a PDF resume.")
            return redirect(url_for("upload_resume"))

        file = request.files["resume"]

        if file.filename == "":
            flash("No file selected.")
            return redirect(url_for("upload_resume"))

        if not allowed_file(file.filename):
            flash("Only PDF files are allowed.")
            return redirect(url_for("upload_resume"))

        filename = secure_filename(file.filename)
        filename = str(session["user_id"]) + "_" + filename

        filepath = os.path.join(
            app.config["UPLOAD_FOLDER"],
            filename
        )

        file.save(filepath)

        extracted_text = ""

        try:
            with open(filepath, "rb") as pdf_file:
                reader = PyPDF2.PdfReader(pdf_file)

                for page in reader.pages:
                    extracted_text += page.extract_text() or ""

        except Exception:
            if os.path.exists(filepath):
                os.remove(filepath)

            flash("Could not read this PDF file.")
            return redirect(url_for("upload_resume"))

        if not extracted_text.strip():
            if os.path.exists(filepath):
                os.remove(filepath)

            flash("No readable text found. Please upload a text-based PDF.")
            return redirect(url_for("upload_resume"))

        db = get_db_connection()
        cursor = db.cursor()

        try:
            cursor.execute("""
                INSERT INTO resumes
                (candidate_id, file_name, file_path, extracted_text)
                VALUES (%s, %s, %s, %s)
            """, (
                session["user_id"],
                filename,
                filepath,
                extracted_text
            ))

            db.commit()

        finally:
            cursor.close()
            db.close()

        flash("Resume uploaded successfully!")
        return redirect(url_for("candidate_dashboard"))

    return render_template("upload_resume.html")


# ---------------- HR REGISTER ----------------

@app.route("/hr-register", methods=["GET", "POST"])
def hr_register():

    if request.method == "POST":
        name = request.form.get("name", "").strip()
        email = request.form.get("email", "").strip()
        password = request.form.get("password", "")
        company_name = request.form.get("company_name", "").strip()
        designation = request.form.get("designation", "").strip()

        if not name or not email or not password:
            flash("Please fill all required fields.")
            return redirect(url_for("hr_register"))

        db = get_db_connection()
        cursor = db.cursor()

        try:
            hashed_password = generate_password_hash(password)

            cursor.execute("""
                INSERT INTO users (name, email, password, role)
                VALUES (%s, %s, %s, %s)
            """, (name, email, hashed_password, "hr"))

            user_id = cursor.lastrowid

            cursor.execute("""
                INSERT INTO hr_profiles
                (user_id, company_name, designation)
                VALUES (%s, %s, %s)
            """, (user_id, company_name, designation))

            db.commit()

            flash("HR registration successful!")
            return redirect(url_for("hr_login"))

        except mysql.connector.Error:
            db.rollback()
            flash("Registration failed. Email may already exist.")

        finally:
            cursor.close()
            db.close()

    return render_template("hr_register.html")


# ---------------- HR LOGIN ----------------

@app.route("/hr-login", methods=["GET", "POST"])
def hr_login():

    if request.method == "POST":
        email = request.form.get("email", "").strip()
        password = request.form.get("password", "")

        db = get_db_connection()
        cursor = db.cursor(dictionary=True)

        try:
            cursor.execute("""
                SELECT *
                FROM users
                WHERE email = %s AND role = 'hr'
            """, (email,))

            user = cursor.fetchone()

        finally:
            cursor.close()
            db.close()

        if user and check_password_hash(user["password"], password):
            session["user_id"] = user["id"]
            session["name"] = user["name"]
            session["role"] = "hr"

            return redirect(url_for("hr_dashboard"))

        flash("Invalid email or password.")

    return render_template("hr_login.html")


# ---------------- HR DASHBOARD ----------------

@app.route("/hr-dashboard")
def hr_dashboard():

    if "user_id" not in session or session.get("role") != "hr":
        return redirect(url_for("hr_login"))

    return render_template(
        "hr_dashboard.html",
        name=session.get("name")
    )

# ---------------- COMPANY PROFILE ----------------

@app.route("/company-profile", methods=["GET", "POST"])
def company_profile():

    if session.get("role") != "hr":
        return redirect(url_for("hr_login"))

    db = get_db_connection()
    cursor = db.cursor(dictionary=True)

    user_id = session["user_id"]

    try:
        if request.method == "POST":
            company_name = request.form.get("company_name", "").strip()
            designation = request.form.get("designation", "").strip()
            company_details = request.form.get("company_details", "").strip()

            cursor.execute("""
                UPDATE hr_profiles
                SET company_name = %s,
                    designation = %s,
                    company_details = %s
                WHERE user_id = %s
            """, (company_name, designation, company_details, user_id))

            db.commit()
            flash("Company profile updated successfully!")

        cursor.execute("""
            SELECT *
            FROM hr_profiles
            WHERE user_id = %s
        """, (user_id,))

        profile = cursor.fetchone()

    finally:
        cursor.close()
        db.close()

    return render_template("company_profile.html", profile=profile)


# ---------------- POST JOB ----------------

@app.route("/post-job", methods=["GET", "POST"])
def post_job():

    if session.get("role") != "hr":
        return redirect(url_for("hr_login"))

    if request.method == "POST":
        job_title = request.form.get("job_title", "").strip()
        company_name = request.form.get("company_name", "").strip()
        required_skills = request.form.get("required_skills", "").strip()
        experience_required = request.form.get("experience_required", "0")
        location = request.form.get("location", "").strip()
        salary = request.form.get("salary", "").strip()

        if not job_title or not company_name:
            flash("Please enter job title and company name.")
            return redirect(url_for("post_job"))

        try:
            experience_required = max(0, int(experience_required))
        except (ValueError, TypeError):
            experience_required = 0

        db = get_db_connection()
        cursor = db.cursor()

        try:
            cursor.execute("""
                INSERT INTO jobs
                (job_title, company_name, required_skills,
                 experience_required, location, salary)
                VALUES (%s, %s, %s, %s, %s, %s)
            """, (
                job_title,
                company_name,
                required_skills,
                experience_required,
                location,
                salary
            ))

            db.commit()
            flash("Job posted successfully!")

        finally:
            cursor.close()
            db.close()

        return redirect(url_for("manage_jobs"))

    return render_template("post_job.html")


# ---------------- MANAGE JOBS ----------------

@app.route("/manage-jobs")
def manage_jobs():

    if session.get("role") != "hr":
        return redirect(url_for("hr_login"))

    db = get_db_connection()
    cursor = db.cursor(dictionary=True)

    try:
        cursor.execute("SELECT * FROM jobs ORDER BY id DESC")
        jobs = cursor.fetchall()

    finally:
        cursor.close()
        db.close()

    return render_template("manage_jobs.html", jobs=jobs)
# ---------------- DELETE JOB ----------------

@app.route("/delete-job/<int:job_id>", methods=["POST"])
def delete_job(job_id):

    if session.get("role") != "hr":
        return redirect(url_for("hr_login"))

    db = get_db_connection()
    cursor = db.cursor()

    try:
        cursor.execute(
            "DELETE FROM jobs WHERE id = %s",
            (job_id,)
        )
        db.commit()
        flash("Job deleted successfully!")

    except mysql.connector.Error as e:
        db.rollback()
        print("Delete Job Error:", e)
        flash("Cannot delete this job because applications or screening results are linked to it.")

    finally:
        cursor.close()
        db.close()

    return redirect(url_for("manage_jobs"))

# ---------------- FIND JOBS ----------------

@app.route("/find-jobs")
def find_jobs():

    if session.get("role") != "candidate":
        return redirect(url_for("candidate_login"))

    title = request.args.get("title", "").strip()
    location = request.args.get("location", "").strip()
    skills = request.args.get("skills", "").strip()

    query = "SELECT * FROM jobs WHERE 1=1"
    values = []

    if title:
        query += " AND job_title LIKE %s"
        values.append("%" + title + "%")

    if location:
        query += " AND location LIKE %s"
        values.append("%" + location + "%")

    if skills:
        query += " AND required_skills LIKE %s"
        values.append("%" + skills + "%")

    query += " ORDER BY id DESC"

    db = get_db_connection()
    cursor = db.cursor(dictionary=True)

    try:
        cursor.execute(query, tuple(values))
        jobs = cursor.fetchall()

    finally:
        cursor.close()
        db.close()

    return render_template("find_jobs.html", jobs=jobs)


# ---------------- APPLY JOB ----------------

@app.route("/apply-job/<int:job_id>", methods=["POST"])
def apply_job(job_id):

    if session.get("role") != "candidate":
        return redirect(url_for("candidate_login"))

    candidate_id = session["user_id"]

    db = get_db_connection()
    cursor = db.cursor(dictionary=True)

    try:
        cursor.execute("""
            SELECT id
            FROM applications
            WHERE candidate_id = %s AND job_id = %s
            LIMIT 1
        """, (candidate_id, job_id))

        existing = cursor.fetchone()

        if existing:
            flash("You have already applied for this job.")
        else:
            cursor.execute("""
                INSERT INTO applications
                (candidate_id, job_id, status)
                VALUES (%s, %s, %s)
            """, (candidate_id, job_id, "Pending"))

            db.commit()
            flash("Job application submitted successfully!")

    finally:
        cursor.close()
        db.close()

    return redirect(url_for("my_applications"))


# ---------------- MY APPLICATIONS ----------------

@app.route("/my-applications")
def my_applications():

    if session.get("role") != "candidate":
        return redirect(url_for("candidate_login"))

    db = get_db_connection()
    cursor = db.cursor(dictionary=True)

    try:
        cursor.execute("""
            SELECT
                applications.id,
                applications.status,
                applications.applied_at,
                jobs.job_title,
                jobs.company_name,
                jobs.location,
                jobs.salary
            FROM applications
            JOIN jobs ON applications.job_id = jobs.id
            WHERE applications.candidate_id = %s
            ORDER BY applications.applied_at DESC
        """, (session["user_id"],))

        applications = cursor.fetchall()

    finally:
        cursor.close()
        db.close()

    return render_template(
        "my_applications.html",
        applications=applications
    )


# ---------------- VIEW CANDIDATES ----------------

@app.route("/view-candidates")
def view_candidates():

    if session.get("role") != "hr":
        return redirect(url_for("hr_login"))

    db = get_db_connection()
    cursor = db.cursor(dictionary=True)

    try:
        cursor.execute("""
            SELECT
                applications.id AS application_id,
                applications.status,
                applications.applied_at,
                candidate.id AS candidate_id,
                candidate.name,
                candidate.email,
                candidate.phone,
                candidate.skills,
                candidate.experience,
                jobs.job_title,
                jobs.company_name
            FROM applications
            JOIN candidate
                ON applications.candidate_id = candidate.id
            JOIN jobs
                ON applications.job_id = jobs.id
            ORDER BY applications.applied_at DESC
        """)

        candidates = cursor.fetchall()

    finally:
        cursor.close()
        db.close()

    return render_template(
        "view_candidates.html",
        candidates=candidates
    )


# ---------------- SHORTLIST / REJECT ----------------

@app.route(
    "/update-application-status/<int:application_id>/<status>",
    methods=["GET", "POST"]
)
def update_application_status(application_id, status):

    if session.get("role") != "hr":
        return redirect(url_for("hr_login"))

    if status not in ["Shortlisted", "Rejected"]:
        flash("Invalid application status.")
        return redirect(url_for("view_candidates"))

    db = get_db_connection()
    cursor = db.cursor()

    try:
        cursor.execute("""
            UPDATE applications
            SET status = %s
            WHERE id = %s
        """, (status, application_id))

        db.commit()

        if cursor.rowcount == 0:
            flash("Application not found.")
        else:
            flash("Application status updated successfully!")

    except Exception as e:
        db.rollback()
        print("Status Update Error:", e)
        flash("Unable to update application status.")

    finally:
        cursor.close()
        db.close()

    return redirect(url_for("view_candidates"))


# ---------------- AI RESUME SCREENING ----------------

@app.route("/run-screening")
def run_screening():

    if session.get("role") != "candidate":
        return redirect(url_for("candidate_login"))

    candidate_id = session["user_id"]
    resume = get_latest_resume(candidate_id)

    if not resume or not resume.get("extracted_text"):
        flash("Please upload a readable PDF resume first.")
        return redirect(url_for("upload_resume"))

    resume_text = resume["extracted_text"]

    db = get_db_connection()
    cursor = db.cursor(dictionary=True)

    try:
        cursor.execute("SELECT * FROM jobs ORDER BY id DESC")
        jobs = cursor.fetchall()

    finally:
        cursor.close()
        db.close()

    if not jobs:
        flash("No jobs are available for screening.")
        return redirect(url_for("candidate_dashboard"))

    db = get_db_connection()
    cursor = db.cursor()

    try:
        cursor.execute("""
            DELETE FROM screening_results
            WHERE resume_id = %s
        """, (resume["id"],))

        for job in jobs:
            required_skills = get_recognized_skills(
                job.get("required_skills", "")
            )

            job_text = " ".join([
                str(job.get("job_title") or ""),
                str(job.get("required_skills") or ""),
                str(job.get("company_name") or "")
            ])

            score = calculate_resume_score(
                resume_text,
                required_skills,
                job_text
            )

            recommendation = get_recommendation(score)

            cursor.execute("""
                INSERT INTO screening_results
                (resume_id, job_id, match_percentage, score, recommendation)
                VALUES (%s, %s, %s, %s, %s)
            """, (
                resume["id"],
                job["id"],
                score,
                score,
                recommendation
            ))

        db.commit()

    except Exception:
        db.rollback()
        raise

    finally:
        cursor.close()
        db.close()

    flash("Hybrid AI Resume Screening completed!")
    return redirect(url_for("screening_results"))


# ---------------- CANDIDATE SCREENING RESULTS ----------------

@app.route("/screening-results")
def screening_results():

    if session.get("role") != "candidate":
        return redirect(url_for("candidate_login"))

    db = get_db_connection()
    cursor = db.cursor(dictionary=True)

    try:
        cursor.execute("""
            SELECT
                sr.job_id,
                sr.match_percentage,
                sr.score,
                sr.recommendation,
                j.job_title,
                j.company_name
            FROM screening_results sr
            JOIN resumes r ON sr.resume_id = r.id
            JOIN jobs j ON sr.job_id = j.id
            WHERE r.id = (
                SELECT id
                FROM resumes
                WHERE candidate_id = %s
                ORDER BY uploaded_at DESC, id DESC
                LIMIT 1
            )
            ORDER BY sr.match_percentage DESC
        """, (session["user_id"],))

        results = cursor.fetchall()

    finally:
        cursor.close()
        db.close()

    return render_template(
        "screening_results.html",
        results=results
    )


# ---------------- AI RESUME IMPROVEMENT SUGGESTIONS ----------------

@app.route("/resume-suggestions/<int:job_id>")
def resume_suggestions(job_id):

    if session.get("role") != "candidate":
        return redirect(url_for("candidate_login"))

    candidate_id = session["user_id"]
    resume = get_latest_resume(candidate_id)

    if not resume or not resume.get("extracted_text"):
        flash("Please upload your resume first.")
        return redirect(url_for("upload_resume"))

    resume_text = resume["extracted_text"]

    db = get_db_connection()
    cursor = db.cursor(dictionary=True)

    try:
        cursor.execute("""
            SELECT *
            FROM jobs
            WHERE id = %s
        """, (job_id,))

        job = cursor.fetchone()

    finally:
        cursor.close()
        db.close()

    if not job:
        flash("Job not found.")
        return redirect(url_for("screening_results"))

    required_skills = get_recognized_skills(
        job.get("required_skills", "")
    )

    matched_skills = []
    missing_skills = []

    for skill in required_skills:
        if skill_matches_resume(skill, resume_text):
            matched_skills.append(skill)
        else:
            missing_skills.append(skill)

    total_skills = len(required_skills)

    match_percentage = (
        round((len(matched_skills) / total_skills) * 100, 2)
        if total_skills > 0 else 0
    )

    suggestions = []

    for skill in missing_skills:
        suggestions.append({
            "skill": skill,
            "suggestion": get_learning_recommendation(skill)
        })

    improvement_tips = [
        "Add a clear professional summary at the top of your resume.",
        "Include technical skills that are relevant to this job.",
        "Describe your projects with the technologies you used.",
        "Mention measurable achievements wherever possible.",
        "Use clear headings such as Education, Skills, Projects and Experience.",
        "Check spelling, grammar and formatting before submitting your resume."
    ]

    if not matched_skills:
        improvement_tips.append(
            "Add relevant technical skills only after learning and practicing them."
        )

    return render_template(
        "resume_suggestions.html",
        job_title=job.get("job_title"),
        company_name=job.get("company_name"),
        match_percentage=match_percentage,
        matched_skills=matched_skills,
        missing_skills=missing_skills,
        suggestions=suggestions,
        improvement_tips=improvement_tips
    )


# ---------------- HR SCREENING RESULTS ----------------

@app.route("/hr-screening-results")
def hr_screening_results():

    if session.get("role") != "hr":
        return redirect(url_for("hr_login"))

    db = get_db_connection()
    cursor = db.cursor(dictionary=True)

    try:
        cursor.execute("""
            SELECT
                sr.id,
                sr.match_percentage,
                sr.score,
                sr.recommendation,
                c.name AS name,
                c.email AS email,
                j.job_title AS job_title,
                j.company_name AS company_name,
                r.id AS resume_id
            FROM screening_results sr
            JOIN resumes r ON sr.resume_id = r.id
            JOIN candidate c ON r.candidate_id = c.id
            JOIN jobs j ON sr.job_id = j.id
            WHERE r.id = (
                SELECT MAX(r2.id)
                FROM resumes r2
                WHERE r2.candidate_id = c.id
            )
            ORDER BY sr.match_percentage DESC
        """)

        results = cursor.fetchall()

        return render_template(
            "hr_screening_results.html",
            results=results
        )

    except Exception as e:
        print("HR Screening Results Error:", e)
        return "Error loading HR screening results. Check VS Code terminal."

    finally:
        cursor.close()
        db.close()


# ---------------- CANDIDATE RANKING ----------------

@app.route("/candidate-ranking")
def candidate_ranking():

    if session.get("role") != "hr":
        return redirect(url_for("hr_login"))

    db = get_db_connection()
    cursor = db.cursor(dictionary=True)

    try:
        cursor.execute("""
            SELECT
                c.id AS candidate_id,
                c.name AS candidate_name,
                c.email AS email,
                j.id AS job_id,
                j.job_title AS job_title,
                j.company_name AS company_name,
                COALESCE(MAX(sr.match_percentage), 0)
                    AS match_percentage,
                COALESCE(MAX(sr.score), 0)
                    AS score,
                COALESCE(
                    SUBSTRING_INDEX(
                        GROUP_CONCAT(
                            sr.recommendation
                            ORDER BY sr.id DESC
                        ),
                        ',', 1
                    ),
                    'Not Screened'
                ) AS recommendation,
                COALESCE(
                    SUBSTRING_INDEX(
                        GROUP_CONCAT(
                            a.status
                            ORDER BY a.applied_at DESC, a.id DESC
                        ),
                        ',', 1
                    ),
                    'Pending'
                ) AS status
            FROM applications a
            JOIN candidate c ON a.candidate_id = c.id
            JOIN jobs j ON a.job_id = j.id
            LEFT JOIN resumes r ON r.id = (
                SELECT MAX(r2.id)
                FROM resumes r2
                WHERE r2.candidate_id = c.id
            )
            LEFT JOIN screening_results sr
                ON sr.resume_id = r.id AND sr.job_id = j.id
            GROUP BY
                c.id, c.name, c.email,
                j.id, j.job_title, j.company_name
            ORDER BY j.id, match_percentage DESC
        """)

        rankings = cursor.fetchall()

        return render_template(
            "candidate_ranking.html",
            rankings=rankings
        )

    except Exception as e:
        print("Candidate Ranking Error:", e)
        return "Error loading Candidate Ranking. Check VS Code terminal."

    finally:
        cursor.close()
        db.close()


# ---------------- SKILL GAP ANALYSIS ----------------

@app.route("/skill-gap-analysis")
def skill_gap_analysis():

    if session.get("role") != "candidate":
        return redirect(url_for("candidate_login"))

    candidate_id = session["user_id"]
    resume = get_latest_resume(candidate_id)

    if not resume or not resume.get("extracted_text"):
        flash("Please upload your resume before Skill Gap Analysis.")
        return redirect(url_for("upload_resume"))

    resume_text = resume["extracted_text"]

    db = get_db_connection()
    cursor = db.cursor(dictionary=True)

    try:
        cursor.execute("SELECT * FROM jobs ORDER BY id DESC")
        jobs = cursor.fetchall()

    finally:
        cursor.close()
        db.close()

    results = []

    for job in jobs:
        required_skills = get_recognized_skills(
            job.get("required_skills", "")
        )

        matched_skills = []
        missing_skills = []

        for skill in required_skills:
            if skill_matches_resume(skill, resume_text):
                matched_skills.append(skill)
            else:
                missing_skills.append(skill)

        total_skills = len(required_skills)
        matched_count = len(matched_skills)
        missing_count = len(missing_skills)

        percentage = (
            round((matched_count / total_skills) * 100, 2)
            if total_skills > 0 else 0
        )

        recommendations = []

        for skill in missing_skills:
            recommendations.append({
                "skill": skill,
                "suggestion": get_learning_recommendation(skill)
            })

        results.append({
            "job_title": job.get("job_title"),
            "company_name": job.get("company_name"),
            "total_skills": total_skills,
            "matched_count": matched_count,
            "missing_count": missing_count,
            "percentage": percentage,
            "matched_skills": matched_skills,
            "missing_skills": missing_skills,
            "recommendations": recommendations
        })

    return render_template(
        "skill_gap_analysis.html",
        results=results
    )


# ---------------- DOWNLOAD RESUME ----------------

@app.route("/download-resume/<int:resume_id>")
def download_resume(resume_id):

    if session.get("role") != "hr":
        return redirect(url_for("hr_login"))

    db = get_db_connection()
    cursor = db.cursor(dictionary=True)

    try:
        cursor.execute("""
            SELECT *
            FROM resumes
            WHERE id = %s
        """, (resume_id,))

        resume = cursor.fetchone()

    finally:
        cursor.close()
        db.close()

    if not resume:
        flash("Resume not found.")
        return redirect(url_for("view_candidates"))

    filepath = os.path.abspath(resume["file_path"])
    upload_folder = os.path.abspath(UPLOAD_FOLDER)

    if not filepath.startswith(upload_folder + os.sep):
        flash("Invalid resume path.")
        return redirect(url_for("view_candidates"))

    if not os.path.exists(filepath):
        flash("Resume file does not exist.")
        return redirect(url_for("view_candidates"))

    return send_file(
        filepath,
        as_attachment=True,
        download_name=resume["file_name"]
    )


# ---------------- LOGOUT ----------------

@app.route("/logout")
def logout():

    session.clear()
    return redirect(url_for("home"))


# ---------------- RUN APPLICATION ----------------

if __name__ == "__main__":
    app.run(debug=True)

