import fitz  # PyMuPDF
from sumy.parsers.plaintext import PlaintextParser
from sumy.nlp.tokenizers import Tokenizer
from sumy.summarizers.text_rank import TextRankSummarizer
from sumy.summarizers.lex_rank import LexRankSummarizer
from rouge_score import rouge_scorer
from transformers import BartForConditionalGeneration, BartTokenizer


# ─── 1. Extraction du texte depuis un PDF ───────────────────────────────────
def extract_text_from_pdf(pdf_path):
    doc = fitz.open(pdf_path)
    text = ""
    for page in doc:
        text += page.get_text()
    return text.strip()


# ─── 2. Résumé Extractif (TextRank ou LexRank) ──────────────────────────────
def extractive_summary(text, method="textrank", num_sentences=5):
    parser = PlaintextParser.from_string(text, Tokenizer("english"))
    if method == "textrank":
        summarizer = TextRankSummarizer()
    else:
        summarizer = LexRankSummarizer()
    summary = summarizer(parser.document, num_sentences)
    return " ".join(str(sentence) for sentence in summary)


# ─── 3. Résumé Abstractif (BART) ────────────────────────────────────────────
def load_abstractive_model():
    model_name = "facebook/bart-large-cnn"
    tokenizer = BartTokenizer.from_pretrained(model_name)
    model = BartForConditionalGeneration.from_pretrained(model_name)
    return tokenizer, model


def abstractive_summary(text, model_tuple, max_chunk=900):
    tokenizer, model = model_tuple
    words = text.split()
    chunks = []
    for i in range(0, len(words), max_chunk):
        chunks.append(" ".join(words[i:i + max_chunk]))

    results = []
    for chunk in chunks[:3]:
        inputs = tokenizer(chunk, return_tensors="pt",
                          max_length=1024, truncation=True)
        summary_ids = model.generate(
            inputs["input_ids"],
            max_length=150,
            min_length=40,
            length_penalty=2.0,
            num_beams=4,
            early_stopping=True
        )
        result = tokenizer.decode(summary_ids[0], skip_special_tokens=True)
        results.append(result)

    return " ".join(results)


# ─── 4. Score ROUGE ──────────────────────────────────────────────────────────
def compute_rouge(reference, hypothesis):
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"],
                                      use_stemmer=True)
    scores = scorer.score(reference, hypothesis)
    return {
        "ROUGE-1": round(scores["rouge1"].fmeasure, 4),
        "ROUGE-2": round(scores["rouge2"].fmeasure, 4),
        "ROUGE-L": round(scores["rougeL"].fmeasure, 4),
    }