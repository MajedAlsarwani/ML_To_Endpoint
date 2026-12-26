"""POST one record to the deployed API and print the result.

Usage: python live_post.py https://<your-app>.onrender.com
"""
import sys

import requests

RECORD = {
    "age": 45,
    "workclass": "Private",
    "fnlgt": 77516,
    "education": "Masters",
    "education-num": 14,
    "marital-status": "Married-civ-spouse",
    "occupation": "Exec-managerial",
    "relationship": "Husband",
    "race": "White",
    "sex": "Male",
    "capital-gain": 15024,
    "capital-loss": 0,
    "hours-per-week": 50,
    "native-country": "United-States",
}


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    url = sys.argv[1].rstrip("/") + "/predict"
    # Free instances can take a while to wake up.
    response = requests.post(url, json=RECORD, timeout=120)
    print(f"Status code: {response.status_code}")
    print(f"Result: {response.text}")


if __name__ == "__main__":
    main()
