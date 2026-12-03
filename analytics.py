import io
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import (
    RandomForestClassifier,
    RandomForestRegressor
)
from sklearn.metrics import (
    accuracy_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    classification_report
)


def load_dataset(uploaded_file):
    name = uploaded_file.name.lower()

    if name.endswith(".csv"):
        return pd.read_csv(uploaded_file)

    if name.endswith(".xlsx") or name.endswith(".xls"):
        return pd.read_excel(uploaded_file)

    raise ValueError("Please upload a CSV or Excel file.")


def get_data_profile(df):
    return {
        "rows": len(df),
        "columns": len(df.columns),
        "missing": int(df.isna().sum().sum()),
        "duplicates": int(df.duplicated().sum()),
        "memory_mb": round(
            df.memory_usage(deep=True).sum() / (1024 ** 2), 2
        )
    }


def generate_insights(df):
    insights = []

    if df.empty:
        return ["The uploaded dataset is empty."]

    profile = get_data_profile(df)

    insights.append(
        f"The dataset contains {profile['rows']:,} records "
        f"and {profile['columns']} columns."
    )

    if profile["missing"] > 0:
        insights.append(
            f"There are {profile['missing']:,} missing values. "
            "Consider imputing or reviewing these records."
        )
    else:
        insights.append("No missing values were detected.")

    if profile["duplicates"] > 0:
        insights.append(
            f"{profile['duplicates']:,} duplicate rows were found."
        )
    else:
        insights.append("No duplicate rows were detected.")

    numeric = df.select_dtypes(include=np.number)

    for col in numeric.columns[:5]:
        series = numeric[col].dropna()

        if len(series) < 2:
            continue

        mean_value = series.mean()
        median_value = series.median()

        if mean_value > median_value:
            insights.append(
                f"{col}: the mean is above the median, "
                "which may indicate a right-skewed distribution."
            )
        elif mean_value < median_value:
            insights.append(
                f"{col}: the mean is below the median, "
                "which may indicate a left-skewed distribution."
            )

    return insights


def train_ml_model(df, target_column, model_type="Auto"):
    if target_column not in df.columns:
        raise ValueError("Selected target column was not found.")

    data = df.dropna(subset=[target_column]).copy()

    if len(data) < 10:
        raise ValueError(
            "At least 10 rows with a target value are required."
        )

    X = data.drop(columns=[target_column])
    y = data[target_column]

    if X.shape[1] == 0:
        raise ValueError("Dataset needs at least one feature column.")

    # Remove columns with no useful variation.
    X = X.loc[:, X.nunique(dropna=False) > 1]

    if X.shape[1] == 0:
        raise ValueError("No useful feature columns are available.")

    # Avoid unsupported complex data types.
    for col in X.columns:
        if pd.api.types.is_datetime64_any_dtype(X[col]):
            X[col] = X[col].astype(str)

    numeric_cols = X.select_dtypes(include=np.number).columns.tolist()
    categorical_cols = [
        c for c in X.columns if c not in numeric_cols
    ]

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_cols),
        ("categorical", categorical_pipeline, categorical_cols)
    ])

    if model_type == "Auto":
        if (
            pd.api.types.is_numeric_dtype(y)
            and y.nunique() > 10
        ):
            model_type = "Regression"
        else:
            model_type = "Classification"

    if model_type == "Classification":
        if y.nunique() < 2:
            raise ValueError(
                "Classification requires at least two target classes."
            )

        if y.value_counts().min() < 2:
            raise ValueError(
                "Each target class needs at least two records "
                "for a stratified train/test split."
            )

        model = RandomForestClassifier(
            n_estimators=150,
            random_state=42,
            class_weight="balanced"
        )

        stratify = y

    else:
        if not pd.api.types.is_numeric_dtype(y):
            raise ValueError(
                "Regression requires a numeric target column."
            )

        model = RandomForestRegressor(
            n_estimators=150,
            random_state=42
        )

        stratify = None

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=stratify
    )

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)

    if model_type == "Classification":
        metrics = {
            "Model": "Random Forest Classifier",
            "Accuracy": round(
                accuracy_score(y_test, predictions), 4
            ),
            "Test records": len(y_test)
        }

        details = classification_report(
            y_test,
            predictions,
            output_dict=True,
            zero_division=0
        )

    else:
        mse = mean_squared_error(y_test, predictions)

        metrics = {
            "Model": "Random Forest Regressor",
            "MAE": round(mean_absolute_error(y_test, predictions), 4),
            "RMSE": round(float(np.sqrt(mse)), 4),
            "R2 Score": round(r2_score(y_test, predictions), 4),
            "Test records": len(y_test)
        }

        details = None

    return {
        "pipeline": pipeline,
        "model_type": model_type,
        "metrics": metrics,
        "details": details,
        "feature_columns": list(X.columns),
        "target_column": target_column
    }


def predict_new_data(model_result, new_df):
    features = model_result["feature_columns"]

    missing = [c for c in features if c not in new_df.columns]

    if missing:
        raise ValueError(
            "Prediction data is missing columns: "
            + ", ".join(missing)
        )

    return model_result["pipeline"].predict(new_df[features])


def create_pdf_report(title, insights, metrics, profile):
    from reportlab.lib.pagesizes import A4
    from reportlab.platypus import (
        SimpleDocTemplate,
        Paragraph,
        Spacer,
        Table,
        TableStyle
    )
    from reportlab.lib import colors
    from reportlab.lib.styles import getSampleStyleSheet

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4)
    styles = getSampleStyleSheet()

    elements = [
        Paragraph(title, styles["Title"]),
        Spacer(1, 16),
        Paragraph("Dataset Overview", styles["Heading2"])
    ]

    profile_data = [["Metric", "Value"]]
    profile_data.extend(
        [[str(k), str(v)] for k, v in profile.items()]
    )

    table = Table(profile_data, hAlign="LEFT")
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#202A44")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("PADDING", (0, 0), (-1, -1), 7)
    ]))

    elements.extend([table, Spacer(1, 16)])

    elements.append(
        Paragraph("Automated Analytics", styles["Heading2"])
    )

    for insight in insights:
        elements.append(Paragraph("• " + str(insight), styles["BodyText"]))
        elements.append(Spacer(1, 6))

    if metrics:
        elements.append(
            Paragraph("Machine Learning Results", styles["Heading2"])
        )

        metric_data = [["Metric", "Value"]]
        metric_data.extend(
            [[str(k), str(v)] for k, v in metrics.items()]
        )

        metric_table = Table(metric_data, hAlign="LEFT")
        metric_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#202A44")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
            ("PADDING", (0, 0), (-1, -1), 7)
        ]))

        elements.append(metric_table)

    doc.build(elements)
    buffer.seek(0)
    return buffer
