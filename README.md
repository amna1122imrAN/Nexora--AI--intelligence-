# ✦ Nexora AI Intelligence

An advanced Python-based analytics and machine learning platform
built with Streamlit.

## Features

- Secure user registration and login
- PBKDF2-HMAC-SHA256 password hashing with random salts
- Admin account bootstrap through secure configuration
- Dark and light themes
- CSV and Excel dataset uploads
- Dataset profiling and statistical summaries
- Missing-value and duplicate detection
- Automated statistical insights
- Interactive Plotly charts
- Correlation analysis
- Random Forest classification
- Random Forest regression
- Model evaluation metrics
- Predictions on new datasets
- CSV exports
- PDF analytics reports
- Admin user overview

## Technology Stack

- Python
- Streamlit
- Pandas
- NumPy
- Plotly
- Scikit-learn
- SQLite
- ReportLab

## Project Structure

```text
Nexora-AI-Intelligence/
│
├── app.py
├── auth.py
├── analytics.py
├── requirements.txt
├── README.md
├── .gitignore
│
└── .streamlit/
    └── secrets.toml.example
```

## Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/YOUR-USERNAME/Nexora-AI-Intelligence.git
cd Nexora-AI-Intelligence
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure the administrator

Create a file at:

```text
.streamlit/secrets.toml
```

Add:

```toml
[admin]
username = "nexora_admin"
email = "your-admin-email@example.com"
password = "YourStrongUniquePassword123"
```

Use your own strong password. Do not commit this file to GitHub.

### 5. Start the application

```bash
streamlit run app.py
```

The application will open in your browser.

## Deploy on Streamlit Community Cloud

1. Push this project to GitHub.
2. Open https://share.streamlit.io/
3. Sign in with GitHub.
4. Select **Create app**.
5. Choose your repository.
6. Select the `main` branch.
7. Set the main file path to `app.py`.
8. Open **Advanced settings**.
9. Add your secrets in the Secrets section.
10. Click **Deploy**.

Example Streamlit secrets:

```toml
[admin]
username = "nexora_admin"
email = "your-admin-email@example.com"
password = "YourStrongUniquePassword123"
```

## Important Security and Deployment Notes

- Never commit real passwords or secrets.
- The application hashes passwords before storing them.
- SQLite is used for the demonstration version.
- Streamlit Community Cloud local files are not guaranteed to persist
  across app restarts or redeployments.
- For a production deployment, replace SQLite with a managed
  PostgreSQL database and configure database credentials through
  Streamlit Secrets.
- Add login rate limiting, account recovery, audit logging and
  appropriate access controls before public production use.
- Uploaded files are processed by the application; do not upload
  confidential data unless your deployment and data-handling
  arrangements are approved.
- Automated analytics are statistical insights, not a connected
  generative AI service.

## Machine Learning

The platform supports:

- Random Forest Classification
- Random Forest Regression
- Automatic task selection
- Accuracy, MAE, RMSE and R² evaluation
- Predictions on new datasets

Model results depend on the quality, size and suitability of the
uploaded data. Evaluation scores are not guarantees of future
performance.

## Project

**Nexora AI Intelligence**

Advanced Analytics and Machine Learning Dashboard.
