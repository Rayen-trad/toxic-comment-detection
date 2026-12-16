# Exécution et déploiement

## Avec Docker

```bash
docker-compose up --build -d     # build et démarrage en arrière-plan
docker-compose logs -f fastapi   # logs de l'API
docker-compose down              # arrêt (les données MongoDB sont conservées)
docker-compose down -v           # arrêt et suppression des données
```

Compose démarre deux services :

| Service | Image | Rôle |
|---|---|---|
| `fastapi` | construite depuis le `Dockerfile` | API sur le port 8000 |
| `mongo` | `mongo:latest` | stockage des prédictions, volume `mongo-data` |

L'API attend que MongoDB réponde à son healthcheck avant de démarrer. Au démarrage, elle vérifie la connexion à MongoDB et s'arrête si la base est injoignable, puis charge le modèle.

Le modèle est téléchargé pendant le build et intégré à l'image. Le conteneur n'a pas besoin d'accès à Hugging Face pour démarrer. L'image utilise PyTorch CPU et pèse environ 2,6 Go. Une prédiction prend environ 200 ms sur CPU.

Pour vérifier que tout fonctionne :

```bash
curl http://localhost:8000/health
```

```json
{"status": "ok", "model": "unitary/toxic-bert", "device": "cpu"}
```

## Configuration

| Variable | Défaut | Rôle |
|---|---|---|
| `MONGO_URI` | `mongodb://localhost:27017` (`mongodb://mongo:27017` dans Compose) | connexion MongoDB |
| `MONGO_DB` | `toxicity` | nom de la base |
| `MODEL_NAME` | `unitary/toxic-bert` | modèle Hugging Face |

Pour changer de modèle, il faut reconstruire l'image avec l'argument de build :

```bash
docker-compose build --build-arg MODEL_NAME=autre/modele
```

Le modèle doit avoir les six labels de Jigsaw dans sa configuration (`id2label`).

## Sans Docker

Python 3.12 et un MongoDB local sont nécessaires.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows : .venv\Scripts\activate
pip install -r requirements-dev.txt
uvicorn app.main:app --port 8000
```

Avec une carte NVIDIA, installer d'abord la version CUDA de PyTorch (voir pytorch.org). Le modèle tourne alors en fp16 sur GPU.

Pour lancer MongoDB seul :

```bash
docker run -d --name mongo -p 27017:27017 mongo:latest
```

## Tests et notebooks

```bash
python -m tests.test_api
```

Le test démarre l'API avec le vrai modèle, envoie des commentaires toxiques, propres et invalides, puis vérifie les documents écrits dans MongoDB. Il utilise une base `toxicity_test` qu'il supprime à la fin.

Les notebooks attendent les fichiers Kaggle dans `data/` (`train.csv`, `test.csv`, `test_labels.csv`). Le notebook d'évaluation garde ses prédictions dans `reports/test_predictions.csv`. Il faut supprimer ce fichier pour relancer l'inférence (environ 4 minutes sur une RTX 2050).

## Déploiement sur un serveur

Sur une machine Linux avec Docker installé :

```bash
git clone <dépôt> && cd <dépôt>
docker-compose up --build -d
```

Le service redémarre automatiquement (`restart: unless-stopped`). L'API utilise environ 300 Mo de RAM et MongoDB environ 100 Mo ; 2 Go suffisent.

## Limites

Ce projet est une preuve de concept. Avant une mise en production, il faudrait :

- activer l'authentification MongoDB et protéger l'API (clé d'API ou reverse proxy avec HTTPS) ;
- fixer la version de MongoDB au lieu de `mongo:latest`, qui peut changer de version majeure ;
- ajuster le seuil par label : 0,5 donne 91 % de rappel mais seulement 55 % de précision sur `is_toxic` (voir `notebooks/03_evaluation.ipynb`) ;
- lancer plusieurs workers ou une image GPU si le trafic augmente.
