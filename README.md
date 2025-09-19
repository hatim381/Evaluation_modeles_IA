# Projet Python – Remise à niveau (M1 EFREI)
Réalisé par :
   - Bill Laurel PADONOU
   - Guy Carel ARAKAZA
   - Hatim Adnane

## 📌 Objectif du projet
Ce projet a pour but de manipuler des données de questions/réponses pour l’évaluation de modèles d’IA : llama3.2 et gemma3. Nous avons aussi tester le modele deepseek mais les résultats n'étaient satisfaisants.

Nous avons mis en place un pipeline complet allant de la récupération des données brutes jusqu’à l’analyse des performances.

---

## 📂 Organisation du dépôt

```
.
├── app.py                        # Application Streamlit pour visualiser les résultats
├── benchmark_analysis.ipynb      # Notebook d'analyse des résultats
├── cleaning.py                   # Script de nettoyage des données
├── scraping.py                   # Script de scraping/téléchargement des questions brutes
├── test_ai.py                    # Script de test des modèles IA sur les questions
├── data/                         # Dossier contenant les données CSV
│   ├── questions_raw.csv         # Données brutes (avant nettoyage)
│   ├── questions_clean.csv       # Données nettoyées
│   ├── questions_with_choices.csv# Questions avec choix de réponses
│   ├── questions_with_model_answers.csv # Ajout des réponses données par les modèles
│   └── benchmark_results.csv     # Résultats des benchmarks
├── logs/                         # Dossier de logs
│   ├── questions_cleaning.log    # Journal du nettoyage
│   └── questions_download.log    # Journal du scraping
└── enonce.md                     # Sujet du projet
```

---

## ⚙️ Étapes du projet

1. **Scraping des données**  
   - Le script `scraping.py` récupère les questions brutes.  
   - Résultat : `data/questions_raw.csv` + log dans `logs/questions_download.log`.

2. **Nettoyage des données**  
   - Le script `cleaning.py` nettoie et met en forme les données.  
   - Résultat : `data/questions_clean.csv` + log dans `logs/questions_cleaning.log`.

3. **Préparation des questions pour l’IA**  
   - Génération de `data/questions_with_choices.csv` (questions avec choix multiples).  
   - Génération de `data/questions_with_model_answers.csv` (réponses proposées par les modèles).

4. **Benchmark des modèles**  
   - Le script `test_ai.py` compare les performances des modèles IA.  
   - Résultat : `data/benchmark_results.csv`.

5. **Analyse des résultats**  
   - Le notebook `benchmark_analysis.ipynb` permet d’explorer les performances et les statistiques.  
   - L’application `app.py` (Streamlit) permet une **visualisation interactive**.

---

## ▶️ Comment exécuter le projet

1. **Installer les dépendances :**
   ```bash
   pip install -r requirements.txt
   ```

2. **Étapes à lancer :**
   ```bash
   python scraping.py       # Récupération des données
   python cleaning.py       # Nettoyage des données
   python test_ai.py        # Lancement du benchmark
   streamlit run app.py     # Lancement de l'application interactive
   ```

---

## 📝 Notes importantes
- Tous les chemins vers `data/` et `logs/` sont relatifs au dossier racine du projet.    
- Les fichiers CSV produits sont réutilisés dans les étapes suivantes (pipeline).  
