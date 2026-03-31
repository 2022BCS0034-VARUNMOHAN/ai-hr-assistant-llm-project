# 🤖 AI HR Interview Assistant

A machine learning-based system that generates **two-level Computer Science interview questions**:

- **Level 1:** General CS fundamentals (from curated dataset)
- **Level 2:** Resume-specific deep questions (generated using a trained Seq2Seq model)

---

## 🚀 Features

- 📄 Upload or paste a resume
- 🧠 Extract technical skills (keyword-based matching)
- 🎯 Generate personalized interview questions
- ⚙️ Fully offline system (no APIs required)
- 🔁 Dynamic question generation using temperature sampling

---

## 🏗️ System Architecture

The system follows a two-stage pipeline:

### 1. Dataset Layer

- `general_questions.csv` → general CS questions
- `resume_questions.csv` → skill → deep question pairs

---

### 2. Model Layer

- Seq2Seq LSTM with Bahdanau Attention
- Input: Skill (e.g., _machine learning_)
- Output: Deep interview question

---

### 3. Application Layer

- Resume parsing (PyMuPDF + EasyOCR fallback)
- Skill extraction (keyword-based matching)
- Streamlit UI for interaction

---

## 🧠 Model Details

| Component    | Details                    |
| ------------ | -------------------------- |
| Architecture | Encoder–Decoder (Seq2Seq)  |
| Encoder      | Bidirectional LSTM         |
| Attention    | Bahdanau Attention         |
| Decoder      | Unidirectional LSTM        |
| Training     | Skill → Question pairs     |
| Inference    | Temperature-based sampling |

---

## 📂 Project Structure

```
ai-hr-assistant/
│
├── app.py
├── train.py
├── model.py
├── utils.py
├── prepare_dataset.py
├── requirements.txt
│
├── dataset/
│   ├── general_questions.csv
│   ├── resume_questions.csv
│   └── Mock_interview_questions.json
│
└── saved_model/
    └── model.pth
```

---

## ⚙️ Setup Instructions

### 1. Clone repository

```bash
git clone <your-repo-url>
cd ai-hr-assistant
```

---

### 2. Create virtual environment

```bash
python -m venv venv
venv\Scripts\activate
```

---

### 3. Install dependencies

```bash
pip install torch==2.2.2 torchvision==0.17.2 torchaudio==2.2.2 --index-url https://download.pytorch.org/whl/cpu
pip install numpy<2 opencv-python-headless==4.8.1.78
pip install streamlit pandas pymupdf easyocr
```

---

### 4. Prepare dataset

```bash
python prepare_dataset.py
```

---

### 5. Train model

```bash
python train.py
```

---

### 6. Run application

```bash
python -m streamlit run app.py
```

---

## 🧪 How It Works

1. User uploads or pastes resume
2. Text is extracted (PDF / OCR fallback)
3. Skills are identified using keyword matching
4. System generates:
   - Level 1 → general CS questions
   - Level 2 → model-generated questions per skill

---

## ⚠️ Limitations

- Keyword-based skill extraction (not semantic)
- Limited dataset → may generate generic questions
- Model is Seq2Seq LSTM (not a large-scale LLM)
- OCR accuracy depends on input quality

---

## 🔮 Future Improvements

- Use embeddings / BERT for semantic skill extraction
- Replace LSTM with Transformer-based model
- Add evaluation metrics (BLEU, ROUGE)
- Expand dataset for better generalization

---

## 👨‍💻 Authors

- Varun Mohan
- Mukeshwar Bharanikumar
- Balagopal
- Sharath Chandran

---

## 📌 Note

This project demonstrates how machine learning can be used to create **adaptive and personalized interview systems** based on candidate profiles.
