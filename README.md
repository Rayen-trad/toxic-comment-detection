# Détection de commentaires toxiques

PoC d'API qui classe un commentaire selon les six labels du [Jigsaw Toxic Comment Classification Challenge](https://www.kaggle.com/c/jigsaw-toxic-comment-classification-challenge) : `toxic`, `severe_toxic`, `obscene`, `threat`, `insult`, `identity_hate`.

Le modèle est [`unitary/toxic-bert`](https://huggingface.co/unitary/toxic-bert), chargé avec `transformers`. L'API est en FastAPI et chaque prédiction est enregistrée dans MongoDB.

## Lancer le projet

Il faut Docker et Docker Compose.

```bash
docker-compose up --build
```

Le premier build prend quelques minutes (PyTorch et le modèle sont téléchargés puis intégrés à l'image). L'API écoute ensuite sur http://localhost:8000 et sa documentation Swagger est sur http://localhost:8000/docs.

## Exemple de requête

curl :

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "I will find you and kill you"}'
```

Python :

```python
import requests

r = requests.post("http://localhost:8000/predict", json={"text": "I will find you and kill you"})
print(r.json())
```

Réponse :

```json
{
  "id": "6b2272a707f5fba2d3d81ded",
  "prediction": ["toxic", "threat"],
  "probabilities": {
    "toxic": 0.8963, "severe_toxic": 0.1427, "obscene": 0.0925,
    "threat": 0.8882, "insult": 0.1277, "identity_hate": 0.0612
  },
  "is_toxic": true,
  "timestamp": "2026-12-16T11:14:47Z"
}
```

L'exemple de l'énoncé (`gender`, `religion`, `is_cyberbullying`) correspond à un autre jeu de données, où chaque commentaire a une seule classe. Ici un commentaire peut avoir plusieurs labels à la fois. `prediction` est donc la liste des labels dont la probabilité dépasse 0,5, et `is_toxic` vaut `true` si cette liste n'est pas vide.

Le texte doit faire entre 1 et 10 000 caractères, sinon l'API renvoie une erreur 422.

## Stockage

Chaque appel à `/predict` ajoute un document dans la collection `predictions` de la base `toxicity` :

```json
{
  "_id": ObjectId("6b2272a707f5fba2d3d81ded"),
  "input_text": "I will find you and kill you",
  "prediction": ["toxic", "threat"],
  "probabilities": { "toxic": 0.8963, "...": "..." },
  "is_toxic": true,
  "timestamp": ISODate("2026-12-16T11:14:47.062Z")
}
```

Pour consulter les dernières prédictions :

```bash
docker-compose exec mongo mongosh toxicity --eval "db.predictions.find().sort({_id: -1}).limit(5)"
```

## Résultats

Sur les 63 978 commentaires annotés du jeu de test officiel :

| Label | ROC-AUC | PR-AUC | F1 (seuil 0,5) |
|---|---|---|---|
| toxic | 0,974 | 0,808 | 0,68 |
| severe_toxic | 0,991 | 0,400 | 0,45 |
| obscene | 0,982 | 0,803 | 0,68 |
| threat | 0,997 | 0,528 | 0,53 |
| insult | 0,980 | 0,775 | 0,69 |
| identity_hate | 0,993 | 0,709 | 0,63 |
| moyenne | 0,986 | 0,671 | 0,61 |

J'ai aussi fine-tuné `distilbert-base-uncased` sur `train.csv` (2 epochs, 37 minutes sur une RTX 2050) pour le comparer :

| | toxic-bert | DistilBERT fine-tuné |
|---|---|---|
| ROC-AUC moyenne | 0,986 | 0,985 |
| PR-AUC moyenne | 0,671 | 0,675 |
| F1 moyen | 0,611 | 0,613 |
| CPU, ms par commentaire | 95 | 43 |

Les deux modèles sont au même niveau et DistilBERT est deux fois plus rapide. L'API garde toxic-bert, parce que DistilBERT a besoin de seuils par label (entre 0,7 et 0,8) que l'API ne gère pas encore.

Le détail est dans les notebooks :

- `notebooks/01_eda.ipynb` : déséquilibre des classes, co-occurrence des labels, longueur des textes
- `notebooks/02_modele.ipynb` : prétraitement et inférence pas à pas
- `notebooks/03_evaluation.ipynb` : métriques, courbes ROC et précision-rappel, seuils, analyse d'erreurs
- `notebooks/04_finetuning.ipynb` : entraînement de DistilBERT et comparaison

## Structure

```
app/
  main.py           API FastAPI (/predict, /health)
  model.py          prétraitement et inférence
notebooks/          EDA, modèle, évaluation, fine-tuning
models/             DistilBERT fine-tuné (créé par le notebook 04)
reports/            figures et métriques
tests/test_api.py   test de l'API avec MongoDB
Dockerfile
docker-compose.yml
requirements.txt    dépendances de l'API
requirements-dev.txt  dépendances des notebooks et des tests
```

## Dépendances

`requirements.txt` (image Docker) :

```
torch==2.14.1
transformers==5.27.1
fastapi==0.168.1
uvicorn==0.58.0
pymongo==4.20.3
```

`requirements-dev.txt` ajoute pandas, matplotlib, scikit-learn, httpx et Jupyter.

L'installation sans Docker, la configuration et le déploiement sont décrits dans [DEPLOIEMENT.md](DEPLOIEMENT.md).
