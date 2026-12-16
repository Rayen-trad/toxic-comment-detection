# Needs a running MongoDB. From the project root: python -m tests.test_api
import os

os.environ.setdefault("MONGO_DB", "toxicity_test")

from fastapi.testclient import TestClient

from app.main import app


def main():
    with TestClient(app) as client:
        col = app.state.predictions
        col.delete_many({})

        assert client.get("/health").json()["status"] == "ok"

        r = client.post("/predict", json={"text": "You are a stupid idiot, shut up"})
        assert r.status_code == 200, r.text
        body = r.json()
        print(body)
        assert body["is_toxic"] and "insult" in body["prediction"]
        assert set(body["probabilities"]) == {"toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"}
        assert body["timestamp"].endswith("Z")

        r = client.post("/predict", json={"text": "Thanks for fixing the article!"})
        assert r.json()["is_toxic"] is False and r.json()["prediction"] == []

        assert client.post("/predict", json={"text": ""}).status_code == 422
        assert client.post("/predict", json={}).status_code == 422

        docs = list(col.find())
        assert len(docs) == 2
        assert {"_id", "input_text", "prediction", "probabilities", "timestamp"} <= set(docs[0])
        assert str(docs[0]["_id"]) == body["id"]

        col.database.client.drop_database(col.database.name)
    print("OK")


if __name__ == "__main__":
    main()
