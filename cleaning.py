import pandas as pd
import html
import ast
import logging

# =====================
# Configuration du logger
# =====================
logger = logging.getLogger()
logger.setLevel(logging.INFO)

# Format commun
formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s", datefmt="%Y-%m-%d %H:%M:%S")

# Handler console
console_handler = logging.StreamHandler()
console_handler.setFormatter(formatter)
logger.addHandler(console_handler)

# Handler fichier
file_handler = logging.FileHandler("logs/questions_cleaning.log", mode="w")
file_handler.setFormatter(formatter)
logger.addHandler(file_handler)

# =====================
# Chargement des données
# =====================
logger.info("📥 Chargement des données depuis 'data/questions_raw.csv'...")
df = pd.read_csv(r"./data/questions_raw.csv")
logger.info(f"✅ Données chargées : {len(df)} lignes, {len(df.columns)} colonnes.")

clean_df = df.copy()

# =====================
# Suppression des doublons
# =====================
before = len(clean_df)
clean_df = clean_df.drop_duplicates('question', keep='first')
after = len(clean_df)
logger.info(f"🧹 Suppression des doublons : {before - after} doublons retirés. Reste {after} questions.")

# =====================
# Transformation des listes encodées
# =====================
logger.info("🔄 Conversion des chaînes de listes en vraies listes Python...")
clean_df["incorrect_answers"] = clean_df["incorrect_answers"].apply(ast.literal_eval)
logger.info("✅ Conversion terminée.")

# =====================
# Nettoyage des réponses incorrectes
# =====================
logger.info("🧼 Nettoyage des réponses incorrectes (décodage HTML + suppression espaces)...")
clean_df["incorrect_answers"] = clean_df["incorrect_answers"].apply(
    lambda lst: [html.unescape(x).strip() for x in lst]
)
logger.info("✅ Réponses incorrectes nettoyées.")

# =====================
# Nettoyage des autres colonnes
# =====================
for col in ["category", "type", "difficulty", "question", "correct_answer"]:
    logger.info(f"🧼 Nettoyage de la colonne '{col}'...")
    clean_df[col] = clean_df[col].apply(lambda x: html.unescape(x).strip())
logger.info("✅ Toutes les colonnes texte nettoyées.")

# =====================
# Uniformisation des colonnes
# =====================
logger.info("📊 Uniformisation des colonnes 'difficulty' et 'type' en minuscules...")
clean_df["difficulty"] = clean_df["difficulty"].apply(lambda x: x.lower() if isinstance(x, str) else x)
clean_df["type"] = clean_df["type"].apply(lambda x: x.lower() if isinstance(x, str) else x)
logger.info("✅ Normalisation terminée.")

# =====================
# Sauvegarde
# =====================
logger.info("💾 Sauvegarde des données nettoyées dans 'data/questions_clean.csv'...")
clean_df.to_csv("data/questions_clean.csv", index=False)
logger.info(f"✅ Fichier 'questions_clean.csv' sauvegardé avec succès ({len(clean_df)} lignes).")
logger.info("📝 Tous les logs ont également été sauvegardés dans 'logs/questions_cleaning.log'.")
