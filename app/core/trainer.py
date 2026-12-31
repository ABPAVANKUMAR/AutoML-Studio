import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from sklearn.model_selection import (
    train_test_split,
    GridSearchCV,
    StratifiedKFold,
    KFold
)

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    r2_score,
    mean_absolute_error
)

from sklearn.linear_model import LogisticRegression, LinearRegression

from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
    RandomForestRegressor,
    GradientBoostingRegressor
)


def train_models(df, target):

    data = df.dropna(subset=[target]).copy()

    X = data.drop(columns=[target])
    y = data[target]

    if X.empty:
        raise ValueError("No feature columns available.")

    classification = (
        not pd.api.types.is_numeric_dtype(y)
        or y.nunique() <= 20
    )

    task = "Classification" if classification else "Regression"

    if classification and y.nunique() < 2:
        raise ValueError("Classification requires at least two classes.")

    numeric_cols = X.select_dtypes(include="number").columns.tolist()
    categorical_cols = X.select_dtypes(exclude="number").columns.tolist()

    transformers = []

    if numeric_cols:
        transformers.append((
            "numeric",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler())
            ]),
            numeric_cols
        ))

    if categorical_cols:
        transformers.append((
            "categorical",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore"))
            ]),
            categorical_cols
        ))

    preprocessor = ColumnTransformer(transformers)

    if classification:

        models = {
            "Logistic Regression": (
                LogisticRegression(max_iter=2000),
                {
                    "model__C": [0.1, 1, 10]
                }
            ),

            "Random Forest": (
                RandomForestClassifier(random_state=42),
                {
                    "model__n_estimators": [100, 200],
                    "model__max_depth": [None, 10]
                }
            ),

            "Gradient Boosting": (
                GradientBoostingClassifier(random_state=42),
                {
                    "model__n_estimators": [100, 150],
                    "model__learning_rate": [0.05, 0.1]
                }
            )
        }

    else:

        models = {
            "Linear Regression": (
                LinearRegression(),
                {}
            ),

            "Random Forest": (
                RandomForestRegressor(random_state=42),
                {
                    "model__n_estimators": [100, 200],
                    "model__max_depth": [None, 10]
                }
            ),

            "Gradient Boosting": (
                GradientBoostingRegressor(random_state=42),
                {
                    "model__n_estimators": [100, 150],
                    "model__learning_rate": [0.05, 0.1]
                }
            )
        }

    stratify = None

    if classification:
        counts = y.value_counts()
        test_count = max(1, int(len(y) * 0.2))
        train_count = len(y) - test_count

        if (
            counts.min() >= 2
            and test_count >= y.nunique()
            and train_count >= y.nunique()
        ):
            stratify = y

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=stratify
    )

    if classification:
        min_class_count = y_train.value_counts().min()

        cv_splits = min(3, int(min_class_count))

        if cv_splits >= 2:
            cv = StratifiedKFold(
                n_splits=cv_splits,
                shuffle=True,
                random_state=42
            )
        else:
            cv = None

        scoring = "accuracy"

    else:
        cv_splits = min(3, len(y_train))

        cv = (
            KFold(
                n_splits=cv_splits,
                shuffle=True,
                random_state=42
            )
            if cv_splits >= 2 else None
        )

        scoring = "r2"

    results = []

    for name, (algorithm, parameters) in models.items():

        pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("model", algorithm)
        ])

        if cv is not None:

            search = GridSearchCV(
                estimator=pipeline,
                param_grid=parameters,
                cv=cv,
                scoring=scoring,
                n_jobs=-1,
                refit=True
            )

            search.fit(X_train, y_train)

            pipeline = search.best_estimator_
            cv_score = float(search.best_score_)
            best_params = search.best_params_

        else:

            pipeline.fit(X_train, y_train)

            cv_score = None
            best_params = {}

        predictions = pipeline.predict(X_test)

        if classification:

            results.append({
                "name": name,
                "accuracy": accuracy_score(y_test, predictions),
                "f1_score": f1_score(
                    y_test,
                    predictions,
                    average="weighted",
                    zero_division=0
                ),
                "cv_score": cv_score,
                "best_params": best_params,
                "pipeline": pipeline
            })

        else:

            results.append({
                "name": name,
                "r2_score": r2_score(y_test, predictions),
                "mae": mean_absolute_error(y_test, predictions),
                "cv_score": cv_score,
                "best_params": best_params,
                "pipeline": pipeline
            })

    metric = "accuracy" if classification else "r2_score"

    results.sort(
        key=lambda item: item[metric],
        reverse=True
    )

    return {
        "task": task,
        "results": results,
        "best_model": results[0],
        "metric": metric,
        "test_rows": len(y_test),
        "X_test": X_test,
        "y_test": y_test,
        "cv_folds": cv_splits if cv is not None else 0
    }
