# Plateforme RAG pour l'interrogation d'une collection documentaire (BBC News)
 
Projet 7 – Master 2 – LLM, NLP, RAG et recherche sémantique.
 
Assistant documentaire capable de **rechercher des informations dans 2 225 articles de la BBC** et de **produire des réponses en français accompagnées de références** (Article ID et Chunk ID) aux documents sources.
 
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/TON_UTILISATEUR/rag-documentaire-bbc/blob/main/Projet_RAG_Documentaire.ipynb)
 
## Architecture
 
```
Articles BBC ──► Nettoyage ──► Chunking (150 mots, chevauchement 30)
                                   │
                                   ▼
                    Embeddings (MiniLM multilingue, 384 dim.)
                                   │
                                   ▼
                         Index vectoriel FAISS
                                   │
Question ──► embedding ──► recherche top-k ──► prompt (contexte + consigne)
                                                      │
                                                      ▼
                                   LLM ──► réponse + citations des sources
```
 
| Étape | Choix technique |
|---|---|
| Corpus | BBC News Classification (Kaggle), 2 225 articles, 5 catégories |
| Segmentation | 150 mots, chevauchement de 30 mots → 5 519 chunks |
| Embeddings | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`, vecteurs normalisés |
| Index | FAISS `IndexFlatIP` (recherche exacte, similarité cosinus) |
| Génération | Gemini (pipeline d'origine) ; Groq `gpt-oss-20b` pour l'évaluation et la démo |
| Juge d'évaluation | Groq `gpt-oss-120b` |
| Interface | Gradio (4 onglets : assistant, recherche, jeu de test, résultats) |
 
## Contenu du dépôt
 
| Fichier / dossier | Description |
|---|---|
| `Projet_RAG_Documentaire.ipynb` | Notebook complet : ingestion, chunking, embeddings, FAISS, RAG, évaluation |
| `index/` | Index vectoriel (`faiss_index.bin`), embeddings (`embeddings.npy`) et chunks (`chunks.csv`) |
| `evaluation/test_questions.csv` | Jeu de 30 questions de test (25 du corpus, 5 hors corpus) |
| `evaluation/rapport_evaluation.md` | Rapport d'évaluation |
| `evaluation/eval_*.csv`, `*.png` | Résultats détaillés et graphiques |
 
## Résultats de l'évaluation
 
Jeu de test : 25 questions générées à partir de chunks tirés au hasard (5 par catégorie) et 5 questions hors corpus.
 
**Recherche (retrieval)**
 
| k | Hit@k article | Hit@k chunk exact |
|---|---|---|
| 1 | 56 % | 44 % |
| 3 | 72 % | 56 % |
| 5 | 76 % | 60 % |
| 10 | 88 % | 72 % |
 
MRR (article) : 0,659. Catégorie du premier résultat correcte : 92 %.
 
**Génération (fidélité et traçabilité)**
 
- 19 réponses données sur 25 questions du corpus ; les 6 refus ont lieu lorsque le chunk source est absent des passages récupérés.
- Toutes les réponses données citent leurs sources avec des identifiants valides (0 citation inventée).
- Fidélité moyenne : 4,9 / 5 ; pertinence moyenne : 5,0 / 5 (juge LLM).
- Refus correct sur 100 % des questions hors corpus.
 
Limites principales : questions générées automatiquement (certaines trop vagues), échantillon de 30 questions, juge LLM de la même famille que le générateur. Détails dans `evaluation/rapport_evaluation.md`.
 
## Reproduire le projet
 
1. Ouvrir le notebook dans Google Colab (badge ci-dessus).
2. Ajouter les secrets Colab (icône de clé) : `KAGGLE_API_TOKEN`, `GEMINI_API_KEY`, `GROQ_API_KEY`, avec l'accès au notebook activé.
3. Exécuter les cellules dans l'ordre. Le dataset BBC News n'est **pas** inclus dans ce dépôt : il est téléchargé depuis Kaggle par le notebook.
4. Pour réutiliser l'index sans recalculer les embeddings : charger `index/faiss_index.bin`, `index/embeddings.npy` et `index/chunks.csv`.
 
## Pistes d'amélioration
 
- Reranking des résultats avec un cross-encoder.
- Recherche hybride (BM25 + vecteurs) pour les noms propres.
- Seuil de similarité pour refuser de répondre avant d'appeler le LLM.
- Modèle d'embedding plus performant en multilingue (BGE-M3, multilingual-e5).
- Comparaison de plusieurs tailles de chunk et annotation humaine pour valider le juge.
 
## Auteur
 
Prénom Nom – Master 2 – Établissement – Année universitaire 2026-2027
 
