# 📮 Assistant Intelligent de Support Client — La Poste Tunisienne & D17 (DigiPostBank)

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Hugging Face Spaces](https://img.shields.io/badge/🤗%20Hugging%20Face-Demo%20Live-FFD21E.svg)](https://huggingface.co/spaces/Ismail-zeine/poste-tunisienne-d17-support)
[![Mistral-7B](https://img.shields.io/badge/Colab%20LLM-Mistral--7B--Instruct--v0.2-red.svg)](https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.2)
[![Groq](https://img.shields.io/badge/Cloud%20LLM-Groq%20API-orange.svg)](https://console.groq.com/)
[![Gradio](https://img.shields.io/badge/UI-Gradio-blue.svg)](https://gradio.app/)
[![License](https://img.shields.io/badge/License-MIT-purple.svg)](LICENSE)

> **Projet TAL / NLP — Master Professionnel en Data Science & Smart Data (DSSD — Option Web Intelligence)**  
> **Institution :** Université de Tunis El Manar — Faculté des Sciences de Tunis  
> **Réalisé par :** Ismail Zeine, Med Moukhtar, Elhoucceine Mouhamed  
> **Enseignant responsable :** Dr. Riadh BOUSLIMI  
> **Thème :** Projet 3 — Chatbot de support client bilingue (Français / Arabe) avec RAG hybride, re-ranking multilingue, mémoire conversationnelle, gestion de l'incertitude et escalade humaine.

---

## 🌐 Liens du Projet

| Ressource | Lien d'accès |
| :--- | :--- |
| **💻 Dépôt GitHub (Code Source)** | [github.com/Ismail-zeine/RAG_Poste_Tunisienne_D17](https://github.com/Ismail-zeine/RAG_Poste_Tunisienne_D17) |
| **📓 Notebook Principal (GitHub)** | [RAG_Poste_Tunisienne_D17.ipynb](https://github.com/Ismail-zeine/RAG_Poste_Tunisienne_D17/blob/main/RAG_Poste_Tunisienne_D17.ipynb) |
| **🤗 Application Web en Ligne (Hugging Face Space)** | [huggingface.co/spaces/Ismail-zeine/poste-tunisienne-d17-support](https://huggingface.co/spaces/Ismail-zeine/poste-tunisienne-d17-support) |
| **🚀 Interface Directe (Plein Écran)** | [ismail-zeine-poste-tunisienne-d17-support.hf.space](https://ismail-zeine-poste-tunisienne-d17-support.hf.space/) |
| **📄 Rapport Technique Complet** | [RAPPORT_PROJET_NLP.md](./RAPPORT_PROJET_NLP.md) / `Rapport_Projet_NLP_La_Poste_D17_FINAL.docx` |

---

## 📌 1. Présentation du Projet

Cet assistant conversationnel intelligent simule le service client officiel bilingue (**Français / Arabe**) de **La Poste Tunisienne** et de son application financière mobile **D17 (DigiPostBank)**.

Contrairement à un LLM générique sujet aux hallucinations sur la tarification ou aux mélanges de langues, le système implémente une architecture **RAG Avancée (Retrieval-Augmented Generation)** en 14 étapes :

1. **Recherche Hybride Multilingue :** combinaison de la recherche vectorielle dense (`BAAI/bge-m3` sur index `FAISS` / NumPy) et de la recherche lexicale exacte (`BM25Okapi`) pour capturer à la fois les synonymes et les termes critiques (`1828`, `STEG`, `SONEDE`, `e-Dinar`, `PIN`).
2. **Routage Linguistique Strict :** détection automatique de la langue par RegEx Unicode arabe (`[\u0600-\u06FF]`) et filtrage des documents (`_FR.md` vs `_AR.md`) afin d'éviter toute contamination cross-lingue.
3. **Re-ranking Cross-Encoder & Score de Confiance :** réévaluation des 15 candidats vers un Top-3 via `cross-encoder/ms-marco-MiniLM-L-6-v2` avec calibration sigmoïde $\sigma(z) \in [0, 1]$.
4. **Mémoire Conversationnelle Multi-Tours :** conservation des derniers échanges nettoyés du balisage HTML et expansion contextuelle des requêtes courtes ou de suivi (*« Et pour 100 DT ? »*, *« Comment l'activer ? »*).
5. **Escalade Humaine Bilingue Automatique :** si la confiance est inférieure au seuil de `40 %` ou si un mot-clé sensible est détecté (perte/vol de carte e-Dinar, blocage, virement erroné), affichage automatique d'un avertissement et des coordonnées officielles dans la langue de l'usager (`1828` touche 2, Tchat D17, `reclamation.monetique@poste.tn`, > 1050 bureaux de poste).
6. **Interface Gradio Bilingue (RTL / LTR) & Streaming :** charte graphique officielle de La Poste Tunisienne (`#081D5C` / `#FDC613`), logo officiel en avatar, streaming mot par mot et isolation bidirectionnelle (`dir="rtl"`, `unicode-bidi: isolate`) pour un affichage arabe fluide.
7. **Audit Trail & Journalisation :** sauvegarde automatique de chaque interaction (question, réponse, confiance, sources, latence, escalade) dans `poste_support_logs.jsonl` et `poste_support_logs.json`.

---

## 🏗️ 2. Architecture Logicielle du Système

```text
                       [ Question Utilisateur (FR / AR) ]
                                       │
                                       ▼
          [ 1. Détection de Langue & Mémoire Multi-Tours ]
            ├── Détection Arabe [\u0600-\u06FF] vs Français
            └── Expansion contextuelle si question de suivi
                                       │
                                       ▼
          [ 2. Recherche Hybride (Top-15) + Routage Langue ]
            ├── Dense : FAISS / Cosinus (BAAI/bge-m3, 1024 dim)
            ├── Lexical : BM25Okapi (mots-clés & acronymes)
            └── Filtrage strict (_FR.md ou _AR.md)
                                       │
                                       ▼
          [ 3. Re-ranking Cross-Encoder & Score de Confiance ]
            ├── Cross-Encoder : ms-marco-MiniLM-L-6-v2 ──► Top-3
            └── Score normalisé : σ(z) = 1 / (1 + e^-z)
                                       │
                    ┌──────────────────┴──────────────────┐
                    ▼                                     ▼
        [ Confiance < 40% ou Urgent ]         [ Confiance ≥ 40% & Standard ]
        • Alerte incertitude                  • Réponse directe sourcée
        • Escalade auto (1828 / Tchat)        • Amorce syntaxique FR / AR
                    └──────────────────┬──────────────────┘
                                       ▼
          [ 4. Génération LLM Contrainte & Streaming ]
            ├── Environnement Colab : Mistral-7B-Instruct-v0.2 (4-bit NF4)
            └── Environnement Cloud HF Spaces : API Groq (Llama-3.x)
                                       │
                                       ▼
          [ 5. Interface Web Gradio (RTL/LTR) + Logs JSON ]
            └── Export continu vers poste_support_logs.json
```

---

## 📁 3. Structure du Dépôt GitHub

```text
Projet_NLP/
├── RAG_Poste_Tunisienne_D17.ipynb      # Notebook principal Colab (14 étapes, 29 cellules)
├── RAPPORT_PROJET_NLP.md               # Rapport technique Markdown détaillé
├── Rapport_Projet_NLP_La_Poste_D17.docx# Version Word du rapport final (avec figures)
├── README.md                           # Documentation complète du dépôt (ce fichier)
├── requirements.txt                    # Dépendances Python pour exécution Colab / locale
├── data_rag_poste_tunisienne.zip       # Archive prête à importer dans Google Drive
├── logo_poste_avatar.png               # Logo officiel optimisé pour l'avatar du chatbot
├── logo_poste_officiel.png             # Logo haute définition de La Poste Tunisienne
├── resultats_globaux_support_poste.png # Tableau de bord des métriques d'évaluation
├── retrieval_multilingue_performance.png # Graphique de comparaison du routage FR/AR
├── hf_space_poste_tunisienne/          # Application déployée sur Hugging Face Spaces
│   ├── app.py                          # Serveur Gradio + RAG Hybride + API Groq + Mémoire
│   ├── requirements.txt                # Dépendances légères sans conflit pour HF Spaces
│   ├── README.md                       # Métadonnées YAML du Space Hugging Face
│   ├── logo_poste_avatar.png           # Avatar embarqué
│   └── data/                           # Copie des 32 documents officiels (.md)
└── donnees_poste_tunisienne/
    ├── tarifsD17.pdf                   # Grille tarifaire officielle D17 (source PDF)
    └── data_rag_poste/                 # Corpus bilingue structuré (32 fichiers .md)
        ├── 001_presentation_generale_poste_tunisienne_{FR,AR}.md
        ├── 002_services_financiers_ccp_epargne_{FR,AR}.md
        ├── ... (16 thématiques en paires parallèles FR / AR)
        └── 016_services_personnes_besoins_specifiques_{FR,AR}.md
```

---

## ⚙️ 4. Prérequis

* **Langage :** Python `3.10` ou supérieur.
* **Pour le Notebook Google Colab (LLM local) :**
  * Un compte Google avec **Google Drive** et **Google Colab** (GPU **NVIDIA T4** recommandé, ≥ 12 Go VRAM pour exécuter Mistral-7B en quantification 4-bit NF4).
* **Pour le déploiement Hugging Face Spaces / Exécution Cloud rapide (API Groq) :**
  * Une clé API gratuite **Groq Cloud** (`GROQ_API_KEY`) obtenue sur [console.groq.com](https://console.groq.com).
  * Un environnement Python standard (CPU `2 vCPU / 16 Go RAM` suffisant).

---

## 🚀 5. Étapes d'Installation

### Option A — Exécution sur Google Colab (Recommandé pour reproduire l'évaluation complète)

1. Téléchargez le fichier `data_rag_poste_tunisienne.zip` ou copiez le dossier `donnees_poste_tunisienne` à la racine de votre **Google Drive** (`/content/drive/MyDrive/donnees_poste_tunisienne`).
2. Ouvrez [Google Colab](https://colab.research.google.com/) et importez le notebook [`RAG_Poste_Tunisienne_D17.ipynb`](./RAG_Poste_Tunisienne_D17.ipynb).
3. Activez l'accélération matérielle : **`Exécution` > `Modifier le type d'exécution` > `GPU T4`**.
4. La **Cellule 1** du notebook installe automatiquement toutes les bibliothèques nécessaires (`transformers`, `bitsandbytes`, `sentence-transformers`, `faiss-cpu`, `rank_bm25`, `langchain`, `evaluate`, `gradio`, etc.).

### Option B — Installation Locale (Application Gradio + API Groq)

1. **Cloner le dépôt GitHub :**
   ```bash
   git clone https://github.com/Ismail-zeine/RAG_Poste_Tunisienne_D17.git
   cd RAG_Poste_Tunisienne_D17
   ```

2. **Créer et activer un environnement virtuel :**
   ```bash
   python -m venv venv
   # Sous Windows (PowerShell) :
   .\venv\Scripts\Activate.ps1
   # Sous Linux / macOS :
   source venv/bin/activate
   ```

3. **Installer les dépendances :**
   * Pour exécuter l'application web légère avec Groq (`hf_space_poste_tunisienne`) :
     ```bash
     pip install gradio groq sentence-transformers rank-bm25 torch numpy
     ```
   * Ou pour installer l'ensemble complet des outils du notebook (évaluation BERTScore / ROUGE / Mistral 4-bit) :
     ```bash
     pip install -r requirements.txt
     ```

4. **Configurer la clé API Groq :**
   ```bash
   # Sous Windows (PowerShell) :
   $env:GROQ_API_KEY="votre_cle_groq_ici"
   # Sous Linux / macOS :
   export GROQ_API_KEY="votre_cle_groq_ici"
   ```

---

## ▶️ 6. Procédure d'Exécution et Démonstration

### 1. Tester directement en ligne (Aucune installation requise)
Accédez au Space public déployé sur Hugging Face :  
👉 **[https://huggingface.co/spaces/Ismail-zeine/poste-tunisienne-d17-support](https://huggingface.co/spaces/Ismail-zeine/poste-tunisienne-d17-support)**

### 2. Lancer l'interface Web en local (Mode Groq Ultra-Rapide)
```bash
python hf_space_poste_tunisienne/app.py
```
Ouvrez ensuite dans votre navigateur l'URL locale affichée dans le terminal (par défaut `http://127.0.0.1:7860`).

### 3. Reproduire le pipeline complet, les graphiques et l'évaluation sur Notebook
```bash
jupyter notebook RAG_Poste_Tunisienne_D17.ipynb
```
Exécutez les cellules séquentiellement de l'**Étape 1** à l'**Étape 14** :
* **Étapes 1 à 5 :** Installation, configuration et chargement de Mistral-7B (4-bit NF4) et BGE-M3.
* **Étapes 6 à 9 :** Chargement des 32 documents `.md`, indexation hybride (FAISS + BM25), re-ranking et pipeline RAG avec mémoire.
* **Étape 10 :** Script de démonstration unitaire sur 3 scénarios (FR standard, AR tarification, urgence financière 500 DT).
* **Étapes 11 à 13 :** Évaluation quantitative complète sur 20 requêtes annotées (FR/AR) avec export des graphiques et métriques.
* **Étape 14 :** Lancement de l'interface Gradio publique (`share=True`) reliée au journal `poste_support_logs.json` sur Google Drive.

---

## 📊 7. Résultats Expérimentaux Obtenus

L'évaluation systématique sur le banc d'essai bilingue de **20 questions** (10 en français, 10 en arabe) donne les résultats suivants :

| Indicateur Clé | Description | Score Obtenu |
| :--- | :--- | :---: |
| **Hit@3** | Taux de succès de recherche dans le Top-3 | **80.0 %** (90 % FR / 70 % AR) |
| **Precision@3** | Précision moyenne sur les 3 passages retenus | **0.47** |
| **Recall@3** | Rappel moyen sur les documents attendus | **0.70** (80 % FR / 60 % AR) |
| **BERTScore F1** | Fidélité sémantique par rapport au ground-truth | **0.73** |
| **ROUGE-L** | Chevauchement lexical des réponses générées | **0.24** |
| **Temps de réponse moyen** | Latence Colab GPU T4 / Cloud Groq API | **33.07 s** (Colab) / **< 1.5 s** (Groq) |
| **Score de confiance moyen** | Probabilité calibrée Cross-Encoder (Sigmoïde) | **99.3 %** |
| **Taux de réponses incertaines** | Questions sous le seuil critique (`< 40 %`) | **0.0 %** |
| **Taux d'escalade humaine** | Incidents critiques orientés vers le **1828** | **10.0 %** |

---

## 💬 8. Exemples de Scénarios de Démonstration

### Scénario 1 — Question standard en français
* **Client :** *« Comment s'inscrire à l'application mobile D17 de La Poste Tunisienne ? »*
* **Comportement :** Confiance **99.6 %** (`005_procedure_inscription_activation_d17_FR.md`). Réponse structurée étape par étape en français sans fuite vers l'anglais.

### Scénario 2 — Question tarifaire en arabe (RTL)
* **Client :** *« كم يبلغ معلوم تحويل الأموال بين حسابين e-Dinar عبر D17 ؟ »*
* **Comportement :** Confiance **100.0 %** (`007_grille_tarifaire_complete_d17_AR.md`). Réponse alignée à droite (`dir="rtl"`), précisant la gratuité en dessous de `40 DT` et le tarif de `1 %` à partir de `40 DT`.

### Scénario 3 — Mémoire conversationnelle multi-tours
* **Tour 1 :** *« Combien coûte la carte e-Dinar Smart ? »* → Réponse sur le coût et les frais annuels (~10 DT/an vs Wallet gratuit).
* **Tour 2 :** *« Et comment puis-je l'activer ? »* → Grâce à l'expansion contextuelle et à l'injection d'historique, l'assistant identifie qu'il s'agit de la **carte e-Dinar Smart** et détaille la procédure d'activation.

### Scénario 4 — Urgence financière (Escalade automatique)
* **Client :** *« Au secours, j'ai envoyé 500 DT au mauvais numéro par erreur sur D17 »* ou *« J'ai perdu ma carte e-Dinar »*
* **Comportement :** Déclenchement immédiat de la carte d'escalade dans la langue de l'utilisateur :
  * 📞 Centre d'appel national : **1828** (touche 2 pour D17 et la monétique)
  * 💬 Messagerie Tchat intégrée dans l'application D17
  * 📧 Email Réclamations Monétique : `reclamation.monetique@poste.tn`
  * 🏢 Plus de **1050 bureaux de poste** répartis dans toute la Tunisie.

---

## 👥 9. Auteurs & Encadrement

* **Réalisé par :** Ismail Zeine, Med Moukhtar, Elhoucceine Mouhamed — Master DSSD, Option Web Intelligence (WI)
* **Encadrant pédagogique :** Dr. Riadh BOUSLIMI
* **Établissement :** Université de Tunis El Manar — Faculté des Sciences de Tunis
