[![MLOps CI/CD](https://github.com/yasssmine2003/CardioAgent-Ops/actions/workflows/mlops-ci-cd.yml/badge.svg)](https://github.com/yasssmine2003/CardioAgent-Ops/actions/workflows/mlops-ci-cd.yml)
[![CI Services 2 and 4](https://github.com/yasssmine2003/CardioAgent-Ops/actions/workflows/rag-engine-ci.yml/badge.svg)](https://github.com/yasssmine2003/CardioAgent-Ops/actions/workflows/rag-engine-ci.yml)

# CardioAgent-Ops

**Plateforme multi-agents d'aide à l'interprétation des sons cardiaques (PCG).**
Un enregistrement `.wav` est analysé par un modèle audio, mis en contexte avec les recommandations
de l'ESC (European Society of Cardiology) grâce à un RAG, puis expliqué par un LLM, avec des
garde-fous à l'entrée et à la sortie. Toute la plateforme tourne en **6 services Docker**

---

## Sommaire
1. [Architecture](#architecture)
2. [Les 6 services](#les-6-services)
3. [Lancer la plateforme](#lancer-la-plateforme)
4. [Utilisation](#utilisation)
5. [Résultats principaux](#résultats-principaux)
6. [Suivi des expériences (MLflow)](#suivi-des-expériences-mlflow)
7. [Tests et CI/CD](#tests-et-cicd)
8. [Structure du dépôt](#structure-du-dépôt)
9. [Limites et pistes](#limites-et-pistes)
10. [Répartition du travail](#répartition-du-travail)

---

## Architecture

```mermaid
flowchart LR
    U([Navigateur / client]) -->|.wav + question| GW["api-gateway<br/>Service 5 · :8000"]
    GW -->|flux SSE| AO["agent-orchestrator<br/>Service 4 · LangGraph"]
    AO -->|1 · audio_agent| AE["audio-engine<br/>Service 3 · CNN ONNX"]
    AO -->|2 · knowledge_rag_agent| VD[("vector-db<br/>Service 2 · Qdrant")]
    AO -->|3 · reasoning_llm_agent| LS["llm-server<br/>Service 1 · Ollama"]
    ING["rag-ingest<br/>(tâche unique)"] -->|PDF ESC → vecteurs| VD
    ML["mlflow-server<br/>Service 6 · :5000"] -.->|suivi des expériences| AE
    ML -.-> LS
```

**Chemin d'une analyse :**
1. La **gateway** vérifie le fichier et la question (filtre anti-injection), garde une copie du `.wav`,
   puis transmet au **Service 4**.
2. L'**agent audio** envoie le `.wav` au **Service 3** : verdict *normal / pathologique* + probabilité.
3. L'**agent RAG** cherche les 4 passages les plus proches dans les recommandations ESC (**Service 2**).
4. L'**agent LLM** (**Service 1**, notre modèle fine-tuné `cardio-llm`) interprète le résultat complet du
   Service 3 dans le format appris à l'entraînement (JSON validé par Pydantic, qui ne peut pas contredire le
   Service 3) ; les passages ESC retrouvés sont cités tels quels, avec leur référence.
5. La gateway renvoie un JSON validé par Pydantic (ou la progression en direct pour la page web).

## Les 6 services

| # | Service | Rôle | Technologies | Port (PC) |
|---|---|---|---|---|
| 1 | **llm-server** | Sert `cardio-llm` (Qwen2.5-7B fine-tuné QLoRA), utilisé par l'agent | Ollama, GGUF Q4_K_M | 11434 *(test)* |
| 2 | **vector-db** (+ `rag-ingest`) | Base vectorielle des recommandations ESC (7 PDF, 1 036 passages) | Qdrant, `BAAI/bge-small-en-v1.5` | 6333 *(test)* |
| 3 | **audio-engine** | Classification normal / pathologique d'un enregistrement | CNN 2D (ONNX), FastAPI | 8003 *(test)* |
| 4 | **agent-orchestrator** | 3 agents enchaînés, garde-fous anti-hallucination | LangGraph, FastAPI (SSE) | 8001 *(test)* |
| 5 | **api-gateway** | Point d'entrée unique, filtre des questions, page web | FastAPI, httpx, Pydantic | **8000** |
| 6 | **mlflow-server** | Suivi centralisé des expériences des Services 1 et 3 | MLflow 2.22 (SQLite) | **5000** |

Seuls les ports **8000** (plateforme) et **5000** (MLflow) sont destinés aux utilisateurs ;
les autres servent aux tests depuis le PC.

---

## Lancer la plateforme

### Prérequis
- **Docker Desktop** (Windows : WSL 2 avec **au moins 10 Go de RAM**, fichier `%UserProfile%\.wslconfig` :
  `[wsl2]` puis `memory=10GB`)
- **≈ 15 Go d'espace disque** (images + modèles)
- Le modèle fine-tuné **`qwen2.5-7b-cardio-Q4_K_M.gguf`** (4,68 Go, non versionné car trop lourd),
  à placer dans `llm_finetuning/ollama/`. Vérifier son empreinte :
  ```powershell
  Get-FileHash llm_finetuning\ollama\qwen2.5-7b-cardio-Q4_K_M.gguf -Algorithm SHA256
  # attendu : 50340991cd33a600afc30a32cacab9f9b3a541ad7f4dd07e6072a0865eddac22
  ```

### Démarrage
```powershell
git clone https://github.com/yasssmine2003/CardioAgent-Ops.git
cd CardioAgent-Ops

docker compose up -d --build                            # 1er lancement : 20 à 40 min (téléchargements)
docker compose ps                                       # tous « healthy », rag-ingest « Exited (0) »
```

| Service | Premier démarrage | Ensuite |
|---|---|---|
| llm-server | ≈ 10 min (création de `cardio-llm` à partir du GGUF) | quelques secondes |
| rag-ingest | ≈ 5 min (indexation des PDF), puis s'arrête : **normal** | ignoré si déjà indexé |
| agent-orchestrator | ≈ 1 min (chargement du modèle d'embedding) | ≈ 1 min |

### Les 2 modes de l'agent LLM
| Mode | Modèle | Ce que fait l'agent |
|---|---|---|
| **`cardio`** (par défaut) | `cardio-llm` (fine-tuné) | Interprète le résultat du Service 3 en JSON français (format d'entraînement), puis cite les 2 meilleurs passages ESC tels quels |
| `rag` | `qwen2.5:3b` | Rédige une réponse en anglais à partir des passages, contrôlée par le garde-fou de citations |

Le mode suit le modèle choisi. Pour le mode `rag` :
```powershell
docker exec llm-server ollama pull qwen2.5:3b
$env:LLM_MODEL="qwen2.5:3b"; docker compose up -d agent-orchestrator
```

### Arrêt
```powershell
docker compose down          # garde les volumes (modèles, index, runs MLflow)
docker compose down -v       # efface aussi les volumes
```

---

## Utilisation

### Page web — http://localhost:8000
Choisir un `.wav`, écrire une question (facultative), cliquer sur **Analyser** : la page affiche l'état
des services, la progression des 3 agents, le verdict, l'explication et ses sources.

### API
| Route | Rôle |
|---|---|
| `POST /analyze_pcg` | `.wav` (+ `question`) → un JSON complet validé par Pydantic |
| `POST /analyze_pcg/stream` | même analyse, progression des agents en direct (Server-Sent Events) |
| `GET /health` | santé de la gateway |
| `GET /health/platform` | état des 4 autres services (`UP` / `DEGRADED`) |
| `GET /docs` | documentation interactive (Swagger) |

```powershell
curl.exe -F "file=@exemple.wav" -F "question=Is my heart recording normal?" http://localhost:8000/analyze_pcg
```
Réponse (extrait) :
```json
{
  "analysis_id": "20261202-183004-ce457873",
  "prediction": "pathological",
  "probability": 0.93,
  "answer": "Résultat de l'analyse audio : pathologique (fiabilité élevée).\nProbabilité « pathologique » de 0,930, au-dessus du seuil (0,656) … Recommandations ESC en lien avec votre question :\n- [ehaf194.pdf p.19] « … »\n\nOutil d'aide au dépistage : il ne remplace pas un examen médical.",
  "sources": ["ehaf194.pdf p.19", "11176_ESC Heart Failure Patient Guidelines_v6 (1).pdf p.12"],
  "interpretation": {"resultat": "pathologique", "fiabilite": "élevée", "cas_limite": false,
                     "interpretation": "…", "recommandation": "…", "avertissement": "…", "source": "cardio-llm"},
  "stages": [{"agent": "audio_agent", "status": "done"}, "…"],
  "duration_s": 70.5
}
```

### Codes d'erreur
| Code | Cause |
|---|---|
| 415 | le fichier n'est pas un `.wav` |
| 400 / 413 | fichier vide / plus de 20 Mo |
| 422 | question trop longue ou **refusée par le filtre** (injection, demande de dose, propos injurieux, données personnelles, liens) |
| 503 / 504 | agent-orchestrator injoignable / trop lent |
| 502 | réponse du Service 4 non conforme au schéma |

### Garde-fous (3 barrières)
1. **Entrée (gateway)** — `api-gateway/question_guard.py` : règles FR/EN contre l'injection de prompt,
   les demandes de prescription, les propos dangereux (renvoi vers le SAMU, 190), les insultes et les données personnelles.
2. **Pertinence (RAG)** — une question hors sujet ne trouve aucun passage assez proche : le LLM n'est pas appelé.
3. **Sortie (agent LLM)** — mode `cardio` : schéma Pydantic strict (aucun champ inventé, valeurs fermées) et
   cohérence avec le verdict du Service 3 ; si le LLM échoue, l'interprétation est calculée par les mêmes règles
   que les données d'entraînement (source indiquée : « règles (repli) »). Mode `rag` : chaque citation doit
   exister parmi les passages retrouvés, chaque nombre doit apparaître dans le contexte.

---

## Résultats principaux

### Service 3 — audio-engine
Données : 3 784 enregistrements (PhysioNet 2016, PASCAL A et B), 22,7 % pathologiques ; découpage
train / val / test **groupé par patient** ; segments de 5 s à 2 000 Hz.

| Modèle | Entrée | AUC test (segments) | Recall à 80 % de spécificité |
|---|---|---|---|
| **CNN Custom (retenu)** | Mel-spectrogramme 32 × 157 | **0,962** | **97,5 %** |
| Transformer-CNN | Mel-spectrogramme | 0,952 | — |
| SVM (RBF) | 28 caractéristiques (MFCC + ZCR) | 0,949 | 97,0 % |
| ResNet18 (ImageNet) | Mel-spectrogramme | 0,904 | — |
| Decision Tree | 28 caractéristiques | 0,895 | ≈ 83 % |

**Modèle déployé** (ONNX, 0,095 Mo, 2 ms par segment sur CPU) — décision par enregistrement,
seuil **0,6557** choisi sur la validation : **Recall 91,9 %, spécificité 79,6 %, AUC 0,946** sur le test.

**Validation croisée** (5 modèles, k choisi par une étude k = 3, 5, 7, 10 enregistrée dans MLflow) :
CNN **0,961 ± 0,005** d'AUC, classement des 5 modèles identique au benchmark.
Sur-apprentissage contrôlé : écart d'AUC train − validation ≤ 0,03 pour les 5 modèles.

### Service 1 — llm-server (fine-tuning)
Qwen2.5-7B-Instruct, **QLoRA 4 bits** (Unsloth, TRL), 1 090 conversations (MedQuAD, MedMCQA,
400 exemples d'interprétation des résultats du Service 3), 28 min sur GPU T4.

| Indicateur (test) | Modèle de base | Fine-tuné |
|---|---|---|
| Réponse JSON complète et valide | 0 % | **100 %** |
| Cas limites correctement signalés | 0 % | 85 % |
| Fiabilité correctement estimée | 0 % | 70 % |
| QCM médicaux (MedMCQA) | 56 % | **72 %** |
| ROUGE-L (MedQuAD) | 0,17 | 0,23 |

Export **GGUF Q4_K_M** (4,68 Go) servi par Ollama sur CPU : schéma respecté à 100 %, ≈ 3 à 5 tokens/s.

### Service 2 — vector-db (RAG)
7 documents ESC et de cardiologie, 1 036 passages (150 mots, chevauchement 30), recherche cosinus top-4.
Sur 19 questions d'évaluation : **Hit@1 73,7 %, Hit@3 100 %, MRR 0,851** (`rag_engine/eval/report.md`).

### Plateforme complète
Analyse de bout en bout (audio + RAG + `cardio-llm` 7B sur CPU) : **≈ 70 s** ; une question refusée
par le filtre d'entrée est rejetée immédiatement, sans appeler les agents.

---

## Suivi des expériences (MLflow)

http://localhost:5000 — expériences `cardioagent-audio-engine`, `cardioagent-audio-engine-cycles`,
`cardioagent-llm` : paramètres, courbes d'apprentissage, matrices de confusion, benchmark, validation croisée.

Les entraînements ont eu lieu sur Colab (suivi MLflow sur Google Drive). Pour réunir les anciens runs
dans le serveur (une seule fois ; relancer n'ajoute que les nouveaux) :
```powershell
python mlflow_server\import_runs.py llm_finetuning\mlruns audio_engine\mlruns
```
Pour enregistrer directement de nouveaux runs dans le serveur : `$env:MLFLOW_TRACKING_URI="http://localhost:5000"`.

---

## Tests et CI/CD

Deux workflows GitHub Actions se lancent à chaque `push` :

| Workflow | Jobs | Seuil de couverture |
|---|---|---|
| **MLOps CI/CD** (`mlops-ci-cd.yml`) | Tests Service 3 · Tests Service 1 · Tests Service 5 · build + démarrage de l'image audio-engine (`/health`) · build de l'image api-gateway | 70 % · 65 % · 80 % |
| **CI Services 2 and 4** (`rag-engine-ci.yml`) | Tests Service 2 · image rag-engine (modèle d'embedding hors ligne) · Tests Service 4 | 70 % · 80 % |

Lancer les tests en local (depuis le dossier du service) :
```powershell
cd audio_engine;        python -m pytest -q    # Service 3
cd llm_finetuning;      python -m pytest -q    # Service 1 (tests d'intégration ignorés sans Ollama)
cd api-gateway;         python -m pytest -q    # Service 5 (faux Service 4, aucun service requis)
cd rag_engine;          python -m pytest -q    # Service 2
cd agent_orchestrator;  python -m pytest -q    # Service 4
```

---

## Structure du dépôt

```
CardioAgent-Ops/
├── audio_engine/          Service 3 : prétraitement, 5 modèles, benchmark, ONNX, API, validation croisée
│   ├── src/               code (config, features, modèles, entraînement, évaluation, API)
│   ├── scripts/           étapes en ligne de commande (prepare_data, train_*, benchmark, export_onnx…)
│   ├── notebooks/         notebooks Colab (entraînement GPU, validation croisée)
│   ├── models/            cardio_model.onnx + fiche du modèle (seuil, prétraitement, métriques)
│   └── tests/
├── llm_finetuning/        Service 1 : dataset, QLoRA, évaluation, export GGUF, Ollama
│   ├── scripts/  src/  notebooks/  tests/
│   └── ollama/Modelfile   modèle cardio-llm (le .gguf est à ajouter ici)
├── rag_engine/            Service 2 : extraction et découpage des PDF, indexation Qdrant, évaluation
├── agent_orchestrator/    Service 4 : graphe LangGraph, 3 agents, garde-fous, API SSE
├── api-gateway/           Service 5 : /analyze_pcg, filtre des questions, page web
├── mlflow_server/         Service 6 : import des runs dans le serveur MLflow
├── docker-compose.yml     la plateforme complète
└── .github/workflows/     CI/CD
```

---

## Limites et pistes

- **Contrat entre services.** Une première intégration demandait à `cardio-llm` une réponse RAG en anglais avec
  citations, format jamais vu à l'entraînement : le garde-fou a refusé ses réponses (il reliait parfois un son
  anormal à une maladie). L'agent l'interroge désormais dans son format d'entraînement. Piste : ré-entraîner
  `cardio-llm` avec des exemples au format RAG pour qu'il réponde aussi aux questions libres.
- **La question du patient** sert à choisir les passages ESC, mais n'est pas reformulée par le LLM en mode `cardio`
  (les passages sont cités tels quels, en anglais).
- **LLM 7B sur CPU** : ≈ 1 min par analyse. Piste : un GPU.
- **Décision par enregistrement** : la moyenne des segments dilue un souffle présent sur peu de segments
  (AUC 0,936 par enregistrement contre 0,961 par segment en validation croisée). Piste : maximum ou vote.
- **Identifiant patient** absent de PhysioNet 2016 : le regroupement anti-fuite se fait par enregistrement
  pour cette source.
- Données uniquement en anglais pour le RAG ; recommandations ESC non mises à jour automatiquement.

---
