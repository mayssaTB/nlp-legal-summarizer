import fitz  # PyMuPDF
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import (classification_report, confusion_matrix,
                             accuracy_score, f1_score)

# ML non avancé
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB

# ML avancé
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

import nltk
from nltk.tokenize import sent_tokenize
from nltk.corpus import stopwords

nltk.download('stopwords', quiet=True)
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)

# ─── 1. EXTRACTION DU TEXTE ──────────────────────────────────────────────────
def extract_text(pdf_path):
    doc = fitz.open(pdf_path)
    text = ""
    for page in doc:
        text += page.get_text()
    return text

# ─── 2. NETTOYAGE DU TEXTE ───────────────────────────────────────────────────
def clean_text(text):
    # Supprimer les numéros de page et headers répétitifs
    text = re.sub(r'\n+', ' ', text)
    # Supprimer les caractères spéciaux sauf ponctuation utile
    text = re.sub(r'[^\w\s\.\,\;\:\!\?\-]', ' ', text)
    # Supprimer les espaces multiples
    text = re.sub(r'\s+', ' ', text)
    # Supprimer les nombres isolés (numéros de page, articles)
    text = re.sub(r'\b\d{1,3}\b', '', text)
    # Mettre en minuscules
    text = text.lower().strip()
    return text

def clean_sentence(sentence):
    # Supprimer stopwords anglais
    stop_words = set(stopwords.words('english'))
    words = sentence.lower().split()
    words = [w for w in words if w.isalpha() and w not in stop_words and len(w) > 2]
    return ' '.join(words)

# ─── 3. CRÉATION DU DATASET ──────────────────────────────────────────────────
def create_dataset(text, top_ratio=0.3):
    """
    Crée un dataset labelisé :
    - label 1 = phrase importante (top 30% les plus longues et riches)
    - label 0 = phrase non importante
    """
    sentences = sent_tokenize(text)
    sentences = [s.strip() for s in sentences if len(s.split()) > 8]

    # Score de chaque phrase = longueur * richesse lexicale
    scores = []
    for s in sentences:
        words = s.lower().split()
        unique_ratio = len(set(words)) / (len(words) + 1)
        score = len(words) * unique_ratio
        scores.append(score)

    # Top 30% = importantes (label 1)
    threshold = np.percentile(scores, (1 - top_ratio) * 100)
    labels = [1 if s >= threshold else 0 for s in scores]

    # Nettoyer les phrases pour ML
    cleaned = [clean_sentence(s) for s in sentences]

    df = pd.DataFrame({
        'original': sentences,
        'cleaned': cleaned,
        'score': scores,
        'label': labels
    })

    # Supprimer les phrases vides après nettoyage
    df = df[df['cleaned'].str.len() > 10].reset_index(drop=True)

    print(f"\n✅ Dataset créé : {len(df)} phrases")
    print(f"   Importantes (1) : {sum(df['label'])} phrases")
    print(f"   Non importantes (0) : {len(df) - sum(df['label'])} phrases")

    return df

# ─── 4. VECTORISATION TF-IDF ─────────────────────────────────────────────────
def vectorize(df):
    vectorizer = TfidfVectorizer(max_features=500, ngram_range=(1, 2))
    X = vectorizer.fit_transform(df['cleaned'])
    y = df['label'].values
    return X, y, vectorizer

# ─── 5. MATRICE DE CONFUSION ─────────────────────────────────────────────────
def plot_confusion_matrix(y_test, y_pred, model_name, ax):
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Not Important', 'Important'],
                yticklabels=['Not Important', 'Important'],
                ax=ax)
    ax.set_title(f'{model_name}', fontsize=13, fontweight='bold')
    ax.set_xlabel('Predicted', fontsize=10)
    ax.set_ylabel('Actual', fontsize=10)

# ─── 6. ENTRAINEMENT ET EVALUATION ──────────────────────────────────────────
def train_and_evaluate(X_train, X_test, y_train, y_test, model, model_name):
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average='weighted')

    print(f"\n{'='*50}")
    print(f"  {model_name}")
    print(f"{'='*50}")
    print(f"  Accuracy  : {acc:.4f} ({acc*100:.2f}%)")
    print(f"  F1-Score  : {f1:.4f}")
    print(f"\n{classification_report(y_test, y_pred, target_names=['Not Important', 'Important'])}")

    return y_pred, acc, f1

# ─── 7. MAIN ─────────────────────────────────────────────────────────────────
if __name__ == "__main__":

    PDF_PATH = "documents/CELEX_32016R0679_EN_TXT.pdf"

    print("=" * 60)
    print("  NLP + ML — Legal Document Classification")
    print("  ESPRIT 2024-2025")
    print("=" * 60)

    # Étape 1 : Extraction
    print("\n📄 Step 1 : Extracting text from PDF...")
    raw_text = extract_text(PDF_PATH)
    print(f"   Raw text length : {len(raw_text)} characters")

    # Étape 2 : Nettoyage
    print("\n🧹 Step 2 : Cleaning text...")
    cleaned_text = clean_text(raw_text)
    print(f"   Cleaned text length : {len(cleaned_text)} characters")
    print(f"   Preview : {cleaned_text[:200]}...")

    # Étape 3 : Dataset
    print("\n📊 Step 3 : Creating dataset...")
    df = create_dataset(raw_text)

    # Étape 4 : Vectorisation
    print("\n🔢 Step 4 : TF-IDF Vectorization...")
    X, y, vectorizer = vectorize(df)
    print(f"   Feature matrix shape : {X.shape}")

    # Étape 5 : Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"   Train size : {X_train.shape[0]} | Test size : {X_test.shape[0]}")

    # ─── ML NON AVANCÉ ───────────────────────────────────────────────────────
    print("\n" + "🔵 " * 20)
    print("  ML NON AVANCÉ")
    print("🔵 " * 20)

    models_basic = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Naive Bayes": MultinomialNB()
    }

    results = {}
    predictions = {}

    for name, model in models_basic.items():
        y_pred, acc, f1 = train_and_evaluate(
            X_train, X_test, y_train, y_test, model, name
        )
        results[name] = {'accuracy': acc, 'f1': f1}
        predictions[name] = y_pred

    # ─── ML AVANCÉ ───────────────────────────────────────────────────────────
    print("\n" + "🟢 " * 20)
    print("  ML AVANCÉ")
    print("🟢 " * 20)

    models_advanced = {
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "SVM": SVC(kernel='linear', random_state=42)
    }

    for name, model in models_advanced.items():
        y_pred, acc, f1 = train_and_evaluate(
            X_train, X_test, y_train, y_test, model, name
        )
        results[name] = {'accuracy': acc, 'f1': f1}
        predictions[name] = y_pred

    # ─── VISUALISATIONS ──────────────────────────────────────────────────────
    print("\n📈 Generating visualizations...")

    # Figure 1 : 4 matrices de confusion
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Confusion Matrices — Legal Sentence Classification',
                 fontsize=16, fontweight='bold', y=1.02)

    model_names = list(predictions.keys())
    axes_flat = axes.flatten()

    for i, name in enumerate(model_names):
        plot_confusion_matrix(y_test, predictions[name], name, axes_flat[i])

    plt.tight_layout()
    plt.savefig('confusion_matrices.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("   ✅ confusion_matrices.png saved")

    # Figure 2 : Comparaison Accuracy + F1
    fig2, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig2.suptitle('Model Comparison — Accuracy & F1-Score',
                  fontsize=15, fontweight='bold')

    names = list(results.keys())
    accuracies = [results[n]['accuracy'] for n in names]
    f1_scores = [results[n]['f1'] for n in names]
    colors = ['#2E75B6', '#2E75B6', '#00A896', '#00A896']

    bars1 = ax1.bar(names, accuracies, color=colors, edgecolor='white', linewidth=1.5)
    ax1.set_title('Accuracy Comparison', fontweight='bold')
    ax1.set_ylabel('Accuracy')
    ax1.set_ylim(0, 1.1)
    ax1.tick_params(axis='x', rotation=15)
    for bar, val in zip(bars1, accuracies):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                 f'{val:.3f}', ha='center', fontweight='bold')

    bars2 = ax2.bar(names, f1_scores, color=colors, edgecolor='white', linewidth=1.5)
    ax2.set_title('F1-Score Comparison', fontweight='bold')
    ax2.set_ylabel('F1-Score')
    ax2.set_ylim(0, 1.1)
    ax2.tick_params(axis='x', rotation=15)
    for bar, val in zip(bars2, f1_scores):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                 f'{val:.3f}', ha='center', fontweight='bold')

    # Légende
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='#2E75B6', label='Non-Advanced ML'),
        Patch(facecolor='#00A896', label='Advanced ML')
    ]
    ax1.legend(handles=legend_elements, loc='lower right')
    ax2.legend(handles=legend_elements, loc='lower right')

    plt.tight_layout()
    plt.savefig('model_comparison.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("   ✅ model_comparison.png saved")

    # ─── RÉSUMÉ FINAL ────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  FINAL RESULTS SUMMARY")
    print("=" * 60)
    print(f"{'Model':<25} {'Accuracy':>10} {'F1-Score':>10}")
    print("-" * 50)
    for name, scores in results.items():
        tag = "🔵" if name in models_basic else "🟢"
        print(f"{tag} {name:<23} {scores['accuracy']:>10.4f} {scores['f1']:>10.4f}")
    print("=" * 60)

    best = max(results, key=lambda x: results[x]['accuracy'])
    print(f"\n🏆 Best model : {best} ({results[best]['accuracy']*100:.2f}% accuracy)")