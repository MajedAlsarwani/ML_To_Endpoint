from fastapi.testclient import TestClient

from main import app

client = TestClient(app)

LOW_INCOME = {
    "age": 39,
    "workclass": "State-gov",
    "fnlgt": 77516,
    "education": "Bachelors",
    "education-num": 13,
    "marital-status": "Never-married",
    "occupation": "Adm-clerical",
    "relationship": "Not-in-family",
    "race": "White",
    "sex": "Male",
    "capital-gain": 2174,
    "capital-loss": 0,
    "hours-per-week": 40,
    "native-country": "United-States",
}

HIGH_INCOME = {
    **LOW_INCOME,
    "age": 45,
    "workclass": "Private",
    "education": "Masters",
    "education-num": 14,
    "marital-status": "Married-civ-spouse",
    "occupation": "Exec-managerial",
    "relationship": "Husband",
    "capital-gain": 15024,
    "hours-per-week": 50,
}


def test_get_root():
    response = client.get("/")
    assert response.status_code == 200
    assert response.json() == {
        "message": "Welcome to the Census Income prediction API!"
    }


def test_post_predicts_low_income():
    response = client.post("/predict", json=LOW_INCOME)
    assert response.status_code == 200
    assert response.json() == {"prediction": "<=50K"}


def test_post_predicts_high_income():
    response = client.post("/predict", json=HIGH_INCOME)
    assert response.status_code == 200
    assert response.json() == {"prediction": ">50K"}


def test_post_rejects_incomplete_record():
    response = client.post("/predict", json={"age": 39})
    assert response.status_code == 422
