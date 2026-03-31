"""
Dataset preparation script.
Builds general_questions.csv and resume_questions.csv from Kaggle sources.
"""
import json
import pandas as pd

# ── 1. general_questions.csv ────────────────────────────────────────────────
# Source A: Software Questions.csv (Kaggle) – 200 rows, already has Difficulty
sq = pd.read_csv("dataset/Software Questions.csv", encoding="latin-1")
# Keep only CS-relevant categories (drop e.g. "General Program" duplicates)
SKIP_CATS = {"General Program"}  # duplicate / noise
sq = sq[~sq["Category"].isin(SKIP_CATS)].copy()
sq["Domain"] = "Computer Science"
sq["Topic"] = sq["Category"]
sq_general = sq[["Domain", "Topic", "Question", "Difficulty"]].copy()
sq_general.columns = ["Domain", "Topic", "Question", "Difficulty"]

# Source B: Mock interview questions JSON – CS-only subset (1283 rows)
with open("dataset/Mock_interview_questions.json") as f:
    mq_raw = json.load(f)

cs_qs = [q for q in mq_raw["questions"] if q["field"] == "Computer Science"]

# Map tier → Difficulty
TIER_MAP = {"beginner": "Easy", "intermediate": "Medium", "advanced": "Hard"}

mq_rows = []
for q in cs_qs:
    mq_rows.append({
        "Domain": "Computer Science",
        "Topic": q["subfield"],
        "Question": q["question"].strip(),
        "Difficulty": TIER_MAP.get(q.get("tier", "intermediate"), "Medium"),
    })
mq_general = pd.DataFrame(mq_rows)

# Combine, deduplicate, shuffle
general_df = pd.concat([sq_general, mq_general], ignore_index=True)
general_df = general_df.drop_duplicates(subset="Question")
general_df = general_df.sample(frac=1, random_state=42).reset_index(drop=True)
general_df.to_csv("dataset/general_questions.csv", index=False)
print(f"general_questions.csv -> {len(general_df)} rows")
print("Topics:", sorted(general_df["Topic"].unique()))


# ── 2. resume_questions.csv ─────────────────────────────────────────────────
# We build skill → deep_question pairs from Software Questions.csv
# Only keep technical categories that map naturally to resume skills.
SKILL_CATS = {
    "Languages and Frameworks",
    "Machine Learning",
    "Web Development",
    "Database and SQL",
    "DevOps",
    "Front-end",
    "Back-end",
    "Full-stack",
    "System Design",
    "Distributed Systems",
    "Security",
    "Data Engineering",
    "Artificial Intelligence",
    "Software Testing",
    "Networking",
    "Data Structures",
    "Algorithms",
}

skill_df = sq[sq["Category"].isin(SKILL_CATS)].copy()

# Map category → canonical skill label used for resume matching
CATEGORY_SKILL_MAP = {
    "Languages and Frameworks": "programming languages and frameworks",
    "Machine Learning": "machine learning",
    "Web Development": "web development",
    "Database and SQL": "SQL and databases",
    "DevOps": "DevOps and CI/CD",
    "Front-end": "frontend development",
    "Back-end": "backend development",
    "Full-stack": "full stack development",
    "System Design": "system design",
    "Distributed Systems": "distributed systems",
    "Security": "cybersecurity",
    "Data Engineering": "data engineering",
    "Artificial Intelligence": "artificial intelligence",
    "Software Testing": "software testing",
    "Networking": "computer networking",
    "Data Structures": "data structures",
    "Algorithms": "algorithms",
}

resume_rows = []
for _, row in skill_df.iterrows():
    skill = CATEGORY_SKILL_MAP.get(row["Category"], row["Category"])
    resume_rows.append({
        "Skill": skill,
        "Deep Question": row["Question"],
        "Difficulty": row["Difficulty"],
    })

# Also add existing manually curated pairs from the original CSV
orig = pd.read_csv("dataset/resume_questions.csv")
orig.columns = orig.columns.str.strip()
# Map old columns: "Resume Text/Skill" → Skill, "Generated Interview Question" → Deep Question
orig_rows = []
for _, row in orig.iterrows():
    orig_rows.append({
        "Skill": str(row["Skill"]).strip(),
        "Deep Question": str(row["Deep Question"]).strip(),
        "Difficulty": "Hard",  # these were deep/specific questions
    })
orig_df = pd.DataFrame(orig_rows)

resume_df = pd.concat([pd.DataFrame(resume_rows), orig_df], ignore_index=True)
resume_df = resume_df.drop_duplicates(subset="Deep Question")
resume_df = resume_df.sample(frac=1, random_state=42).reset_index(drop=True)
resume_df.to_csv("dataset/resume_questions.csv", index=False)
print(f"\nresume_questions.csv -> {len(resume_df)} rows")
print("Skills:", sorted(resume_df["Skill"].unique()))
