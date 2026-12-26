# Put the code for your API here.
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field

from starter.ml.data import process_data
from starter.ml.model import CAT_FEATURES, inference, load_artifacts

model, encoder, lb = load_artifacts()

app = FastAPI(title="Census Income API")


class CensusRecord(BaseModel):
    """ One census record. Aliases match the hyphenated CSV column names. """

    model_config = ConfigDict(
        populate_by_name=True,
        json_schema_extra={
            "examples": [{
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
            }]
        },
    )

    # Field order must match the training columns.
    age: int
    workclass: str
    fnlgt: int
    education: str
    education_num: int = Field(alias="education-num")
    marital_status: str = Field(alias="marital-status")
    occupation: str
    relationship: str
    race: str
    sex: str
    capital_gain: int = Field(alias="capital-gain")
    capital_loss: int = Field(alias="capital-loss")
    hours_per_week: int = Field(alias="hours-per-week")
    native_country: str = Field(alias="native-country")


class Prediction(BaseModel):
    prediction: str


@app.get("/")
def welcome() -> dict[str, str]:
    return {"message": "Welcome to the Census Income prediction API!"}


@app.post("/predict")
def predict(record: CensusRecord) -> Prediction:
    data = pd.DataFrame([record.model_dump(by_alias=True)])
    X, _, _, _ = process_data(
        data, categorical_features=CAT_FEATURES, training=False,
        encoder=encoder, lb=lb
    )
    label = lb.inverse_transform(inference(model, X))[0]
    return Prediction(prediction=label)
