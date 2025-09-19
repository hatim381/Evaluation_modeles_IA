import pandas as pd
import random
import ast
import ollama
import time


def fuse_question_and_label(row):
    question_text = row["question"]
    
    # Combiner la bonne réponse et les réponses incorrectes
    answers = [row["correct_answer"]] + row["incorrect_answers"]
    
    # Mélanger les réponses
    random.shuffle(answers)
    
    # Créer les labels A, B, C...
    labels = [chr(65 + i) for i in range(len(answers))]
    
    # Labeliser les réponses
    labeled_answers = [f"-{label}: {ans}" for label, ans in zip(labels, answers)]
    
    # Fusion question + réponses
    full_text = f"{question_text}\n" + "\n".join(labeled_answers)
    
    # Trouver la position de la bonne réponse pour générer la colonne label
    correct_index = answers.index(row["correct_answer"])
    correct_label = labels[correct_index]
    
    return pd.Series([full_text, correct_label])

# Importer les données nettoyées
df = pd.read_csv("data/questions_clean.csv")

# 🔥 Corriger la colonne incorrect_answers
df["incorrect_answers"] = df["incorrect_answers"].apply(
    lambda x: ast.literal_eval(x) if isinstance(x, str) else x
)

# Appliquer la fonction pour créer deux nouvelles colonnes
df[["question_with_choices", "correct_answer_label"]] = df.apply(fuse_question_and_label, axis=1)

# Sauvegarder le résultat
df.to_csv("data/questions_with_choices.csv", index=False)

# Limiter aux 200 premières questions
df = df.head(200)

# Fonction pour interroger un modèle Ollama et mesurer le temps
def ask_model(question, model_name):
    start = time.perf_counter()
    try:
        response = ollama.chat(
            model=model_name,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "[ROLE] You are an assistant answering multiple-choice questions.\n"
                        "[RULES] CRITICAL: Respond ONLY with one of the letters A, B, C, or D.\n"
                        "NEVER include explanations, text, punctuation, or formatting.\n"
                        "NEVER output anything outside A, B, C, or D.\n"
                        "[FORMAT] A single letter: A, B, C, or D."
                    )
                },
                {"role": "user", "content": question}
            ]
        )
        answer = response["message"]["content"].strip()
    except Exception as e:
        answer = f"ERROR: {e}"
    end = time.perf_counter()
    elapsed = end - start
    return answer, elapsed

# Lancer les appels et stocker réponses + temps
df["answer_llama3.2"], df["time_llama3.2"] = zip(*df["question_with_choices"].apply(
    lambda q: ask_model(q, "llama3:latest")
))

df["answer_deepseek"], df["time_deepseek"] = zip(*df["question_with_choices"].apply(
    lambda q: ask_model(q, "deepseek-r1:1.5b")
))

df["answer_gemma"], df["time_gemma"] = zip(*df["question_with_choices"].apply(
    lambda q: ask_model(q, "gemma3:1b")
))

# Sauvegarder le résultat
df.to_csv("data/questions_with_model_answers.csv", index=False)

df = df.rename(columns={
    "answer_llama3.2": "llama3.2_answer",
    "time_llama3.2": "llama3.2_response_time",
    "answer_gemma": "gemma_answer",
    "time_gemma": "gemma_response_time"
})

# Comparer les réponses IA avec le label correct
df["llama3.2_correct"] = df["llama3.2_answer"] == df["correct_answer_label"]
df["gemma_correct"] = df["gemma_answer"] == df["correct_answer_label"]

df.to_csv("data/benchmark_results.csv", index=False)