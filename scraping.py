import time
import requests
import pandas as pd
import logging

# Configuration du logger
logger = logging.getLogger()
logger.setLevel(logging.INFO)

# Format commun
formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s", datefmt="%Y-%m-%d %H:%M:%S")

# Handler pour la console
console_handler = logging.StreamHandler()
console_handler.setFormatter(formatter)
logger.addHandler(console_handler)

# Handler pour un fichier .log
file_handler = logging.FileHandler("logs/questions_download.log", mode="w")
file_handler.setFormatter(formatter)
logger.addHandler(file_handler)

TARGET = 4738

# Calcul du nombre d'appels nécessaires
CALL_BY_50 = TARGET // 50
REMAINDER = TARGET % 50

# Génération du token
url = "https://opentdb.com/api_token.php?command=request"
response = requests.get(url).json()
token = response["token"] if response["response_code"] == 0 else None

questions = []

if token:
    total_downloaded = 0  # compteur

    # 94 appels de 50 questions = 4700
    for i in range(CALL_BY_50):
        url = f"https://opentdb.com/api.php?amount=50&token={token}"
        r = requests.get(url).json()
        batch = len(r["results"])
        questions.extend(r["results"])

        total_downloaded += batch
        remaining = TARGET - total_downloaded

        logger.info(f"[{i+1}/{CALL_BY_50}] {total_downloaded}/{TARGET} récupérées | {remaining} restantes")
        time.sleep(6)

    # Dernier appel pour arriver à 4738 (reste 38 questions avec amount=38))
    url = f"https://opentdb.com/api.php?amount={REMAINDER}&token={token}"
    r = requests.get(url).json()
    questions.extend(r["results"])
    total_downloaded += len(r["results"])

    logger.info(f"✅ Téléchargement terminé : {total_downloaded}/{TARGET} questions récupérées.")

    # Mettre en DataFrame
    df = pd.DataFrame(questions)
    logger.info("Aperçu des données téléchargées :")
    logger.info(f"\n{df.head()}")

    df.to_csv("data/questions_raw.csv", index=False)
    logger.info("✅ Fichier 'data/questions_raw.csv' sauvegardé avec succès.")
else:
    logger.error("❌ Impossible de générer le token")
