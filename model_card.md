# Model Card

## Model Details
A `RandomForestClassifier` from scikit-learn 1.7.2 (100 trees,
`min_samples_leaf=5`, `random_state=42`, otherwise defaults). Categorical
features are one-hot encoded; numeric features are used as they are. Built for
the Udacity project on deploying an ML model with FastAPI.

## Intended Use
Predicts whether a person's annual income is above $50K from census attributes.
It is for coursework and for demonstrating an ML deployment pipeline. It is not
suitable for decisions about real people, such as hiring, lending or benefits.

## Training Data
The UCI Census Income (Adult) dataset, `data/census.csv`: 32,561 rows, derived
from 1994 US Census data. Spaces after the delimiters were removed. Missing
values, recorded as `?`, are kept as their own category, and duplicate rows are
not removed. 80% of the rows (26,048) are used for training, stratified on
`salary`.

## Evaluation Data
The remaining 20% (6,513 rows), preprocessed with the encoder and label
binarizer fitted on the training data.

## Metrics
Positive class: `>50K`.

| Precision | Recall | F1     |
|-----------|--------|--------|
| 0.7852    | 0.6154 | 0.6900 |

Performance for each value of each categorical feature is in
`slice_output.txt`. Some examples:

| Slice                   | Count | Precision | Recall | F1     |
|-------------------------|-------|-----------|--------|--------|
| sex=Female              | 2158  | 0.8693    | 0.5429 | 0.6683 |
| sex=Male                | 4355  | 0.7732    | 0.6289 | 0.6936 |
| race=White              | 5533  | 0.7880    | 0.6220 | 0.6952 |
| race=Black              | 662   | 0.8305    | 0.5269 | 0.6447 |
| race=Amer-Indian-Eskimo | 73    | 0.7500    | 0.3333 | 0.4615 |

Metrics for small slices are unreliable. A precision or recall of 1.0 can also
mean the slice had no predicted or actual positives.

## Ethical Considerations
The model uses sensitive attributes, including race, sex and native country.
The data reflects the income inequalities of its time, and the model can
reproduce them. Recall is lower for women than for men, and lower for Black
than for White people in the test set, so higher earners in those groups are
missed more often. No bias mitigation has been applied.

## Caveats and Recommendations
The data is from 1994, so incomes and occupations are out of date. The
hyperparameters were not tuned and there is no cross-validation. `fnlgt` is a
census sampling weight and is a candidate for removal. Unseen category values
are silently ignored by the encoder, so the API accepts misspelled values.
