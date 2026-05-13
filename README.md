# 🎯 ResumeIQ – ATS Score Analyzer & Resume Optimizer

A smart web application that analyzes how well your resume matches a job description using the same TF-IDF + cosine similarity techniques used by real ATS (Applicant Tracking Systems).

## ✨ Features

- 📄 **Upload PDF or paste resume text**
- 📋 **Paste any job description**
- 🎯 **ATS Match Score** — TF-IDF cosine similarity score
- ✅ **Matching Keywords** — skills and keywords your resume already has
- ❌ **Missing Keywords** — important keywords you should add
- 💡 **Improvement Suggestions** — actionable tips to improve your resume
- 📊 **Radar Chart** — visual breakdown across 5 dimensions
- 📈 **Keyword Frequency Chart** — top keywords in the job description

## 🛠️ Tech Stack

| Tool | Purpose |
|---|---|
| Python | Core language |
| Streamlit | Web dashboard UI |
| Scikit-Learn | TF-IDF vectorization & cosine similarity |
| PyPDF2 | PDF text extraction |
| Matplotlib | Charts and visualizations |
| NumPy | Radar chart calculations |

## 🚀 How to Run

```bash
# 1. Clone the repo
git clone https://github.com/YOUR_USERNAME/resume-ats-scorer.git
cd resume-ats-scorer

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the app
streamlit run app.py
```

The app opens at `http://localhost:8501`

## 📖 How It Works

1. Your resume and the job description are both converted into **TF-IDF vectors** — numerical representations of text weighted by term importance
2. **Cosine similarity** measures the angle between the two vectors — a higher score means better alignment
3. **Keyword extraction** identifies tech skills and important terms present in the JD but missing from your resume
4. **Suggestions** are generated based on score range, missing keywords, resume length, and best practices

## 🌐 Deploy to Streamlit Cloud (Free)

1. Push code to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect your GitHub repo
4. Set main file as `app.py`
5. Deploy — you get a free public URL!

## 👤 Built By

**Manoj Kumar Madiga** — Python Developer | Software Engineer  
[LinkedIn](https://www.linkedin.com/in/madigamanojkumar/) | [GitHub](https://github.com/nani-manoj28)

---

*Built with Python · Streamlit · Scikit-Learn · Matplotlib*
