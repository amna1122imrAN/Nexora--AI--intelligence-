import streamlit as st
import pandas as pd
import plotly.express as px
from datetime import datetime

from auth import (
    init_auth_db,
    register_user,
    login_user,
    create_admin_from_secrets,
    get_all_users
)

from analytics import (
    load_dataset,
    get_data_profile,
    generate_insights,
    train_ml_model,
    predict_new_data,
    create_pdf_report
)


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Nexora AI Intelligence",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded"
)


# --------------------------------------------------
# THEME
# --------------------------------------------------

if "theme" not in st.session_state:
    st.session_state.theme = "Dark"

theme = st.session_state.theme

if theme == "Dark":
    bg = "#0B1020"
    panel = "#151D30"
    text = "#F4F6FC"
    muted = "#A5AEC2"
    accent = "#8B7CFF"
    border = "#28334B"
else:
    bg = "#F3F6FC"
    panel = "#FFFFFF"
    text = "#182238"
    muted = "#63708A"
    accent = "#6655DD"
    border = "#DFE5F0"


st.markdown(f"""
<style>
    .stApp {{
        background: {bg};
        color: {text};
    }}

    [data-testid="stSidebar"] {{
        background: {panel};
        border-right: 1px solid {border};
    }}

    [data-testid="stHeader"] {{
        background: transparent;
    }}

    h1, h2, h3, h4, p, label {{
        color: {text};
    }}

    .hero {{
        padding: 30px;
        border-radius: 20px;
        background: linear-gradient(120deg, #25214F, #182B4C);
        border: 1px solid #484078;
        margin-bottom: 24px;
    }}

    .hero h1 {{
        color: white;
        font-size: 36px;
        margin-bottom: 8px;
    }}

    .hero p {{
        color: #CFD5EA;
        font-size: 15px;
    }}

    .metric-card {{
        background: {panel};
        border: 1px solid {border};
        border-radius: 16px;
        padding: 18px;
        min-height: 105px;
    }}

    .metric-label {{
        color: {muted};
        font-size: 13px;
    }}

    .metric-value {{
        color: {text};
        font-size: 27px;
        font-weight: 700;
        margin-top: 8px;
    }}

    .section-card {{
        background: {panel};
        border: 1px solid {border};
        border-radius: 16px;
        padding: 20px;
        margin-bottom: 16px;
    }}

    .small-muted {{
        color: {muted};
        font-size: 13px;
    }}

    div.stButton > button {{
        border-radius: 10px;
        border: 1px solid {accent};
    }}

    .block-container {{
        padding-top: 2rem;
        padding-bottom: 3rem;
    }}
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# DATABASE INITIALIZATION
# --------------------------------------------------

init_auth_db()

try:
    admin_config = st.secrets.get("admin", {})
    create_admin_from_secrets(
        admin_config.get("username", ""),
        admin_config.get("email", ""),
        admin_config.get("password", "")
    )
except Exception:
    pass


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

defaults = {
    "user": None,
    "data": None,
    "filename": None,
    "model_result": None,
    "insights": None,
    "theme": "Dark"
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------

def metric_card(label, value):
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">{label}</div>
        <div class="metric-value">{value}</div>
    </div>
    """, unsafe_allow_html=True)


def logout():
    for key in [
        "user", "data", "filename",
        "model_result", "insights"
    ]:
        st.session_state[key] = None


def show_auth_page():
    st.markdown("""
    <div class="hero">
        <h1>✦ NEXORA AI INTELLIGENCE</h1>
        <p>Transform raw data into meaningful business intelligence.</p>
    </div>
    """, unsafe_allow_html=True)

    left, center, right = st.columns([1, 1.4, 1])

    with center:
        tab_login, tab_register = st.tabs([
            "Sign In",
            "Create Account"
        ])

        with tab_login:
            st.subheader("Welcome Back")
            username = st.text_input(
                "Username or Email",
                key="login_username"
            )
            password = st.text_input(
                "Password",
                type="password",
                key="login_password"
            )

            if st.button("Sign In", use_container_width=True):
                user = login_user(username, password)

                if user:
                    st.session_state.user = user
                    st.rerun()
                else:
                    st.error("Invalid username/email or password.")

        with tab_register:
            st.subheader("Create Your Account")
            new_username = st.text_input(
                "Username",
                key="register_username"
            )
            new_email = st.text_input(
                "Email",
                key="register_email"
            )
            new_password = st.text_input(
                "Password",
                type="password",
                key="register_password"
            )
            confirm_password = st.text_input(
                "Confirm Password",
                type="password",
                key="confirm_password"
            )

            st.caption(
                "Use at least 10 characters, including uppercase, "
                "lowercase and a number."
            )

            if st.button(
                "Create Account",
                use_container_width=True
            ):
                if new_password != confirm_password:
                    st.error("Passwords do not match.")
                else:
                    success, message = register_user(
                        new_username,
                        new_email,
                        new_password
                    )

                    if success:
                        st.success(message)
                    else:
                        st.error(message)


# --------------------------------------------------
# MAIN DASHBOARD
# --------------------------------------------------

def show_dashboard():
    user = st.session_state.user

    st.markdown(f"""
    <div class="hero">
        <h1>✦ Nexora AI Intelligence</h1>
        <p>Welcome, {user['username']} — your intelligent analytics workspace.</p>
    </div>
    """, unsafe_allow_html=True)

    if st.session_state.data is None:
        st.info(
            "Upload a CSV or Excel dataset from the sidebar "
            "to begin your analytics journey."
        )

        col1, col2, col3 = st.columns(3)

        with col1:
            metric_card("Analytics Engine", "Ready")

        with col2:
            metric_card("ML Engine", "Ready")

        with col3:
            metric_card("Report Center", "Ready")

        st.markdown("### Platform capabilities")

        a, b, c = st.columns(3)

        with a:
            st.markdown("""
            <div class="section-card">
                <h3>📊 Data Intelligence</h3>
                <p>Explore your dataset, identify missing values,
                duplicates and statistical patterns.</p>
            </div>
            """, unsafe_allow_html=True)

        with b:
            st.markdown("""
            <div class="section-card">
                <h3>🧠 Machine Learning</h3>
                <p>Train Random Forest models for classification
                and regression tasks.</p>
            </div>
            """, unsafe_allow_html=True)

        with c:
            st.markdown("""
            <div class="section-card">
                <h3>📄 Smart Reports</h3>
                <p>Export analysis summaries and model
                evaluation results as PDF and CSV.</p>
            </div>
            """, unsafe_allow_html=True)

        return

    df = st.session_state.data
    profile = get_data_profile(df)

    st.subheader("Executive Overview")

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        metric_card("Total Records", f"{profile['rows']:,}")

    with c2:
        metric_card("Total Features", profile["columns"])

    with c3:
        metric_card("Missing Values", f"{profile['missing']:,}")

    with c4:
        metric_card("Duplicate Rows", f"{profile['duplicates']:,}")

    st.divider()

    tab_overview, tab_data, tab_insights, tab_ml, tab_reports = st.tabs([
        "Overview",
        "Data Explorer",
        "AI Analytics",
        "Machine Learning",
        "Reports"
    ])

    # --------------------------------------------------
    # OVERVIEW
    # --------------------------------------------------

    with tab_overview:
        st.subheader("Dataset Preview")
        st.dataframe(df.head(10), use_container_width=True)

        numeric = df.select_dtypes(include="number")

        if not numeric.empty:
            selected_col = st.selectbox(
                "Select a numeric feature",
                numeric.columns,
                key="overview_feature"
            )

            fig = px.histogram(
                df,
                x=selected_col,
                title=f"Distribution of {selected_col}",
                template="plotly_dark" if theme == "Dark" else "plotly_white"
            )

            st.plotly_chart(fig, use_container_width=True)

        if len(numeric.columns) >= 2:
            st.subheader("Correlation Analysis")

            corr = numeric.corr()

            fig = px.imshow(
                corr,
                text_auto=True,
                aspect="auto",
                title="Feature Correlation Matrix",
                color_continuous_scale="RdBu_r"
            )

            st.plotly_chart(fig, use_container_width=True)

    # --------------------------------------------------
    # DATA EXPLORER
    # --------------------------------------------------

    with tab_data:
        st.subheader("Explore Your Dataset")

        st.dataframe(df, use_container_width=True)

        st.markdown("#### Statistical Summary")

        if not df.select_dtypes(include="number").empty:
            st.dataframe(
                df.describe().T,
                use_container_width=True
            )
        else:
            st.info("No numeric columns are available for numeric summary.")

        st.markdown("#### Column Information")

        info = pd.DataFrame({
            "Column": df.columns,
            "Data Type": [str(x) for x in df.dtypes],
            "Missing Values": df.isna().sum().values,
            "Unique Values": df.nunique(dropna=True).values
        })

        st.dataframe(info, use_container_width=True)

        st.download_button(
            "Download Cleaned Dataset (CSV)",
            df.to_csv(index=False).encode("utf-8"),
            file_name="nexora_dataset.csv",
            mime="text/csv"
        )

    # --------------------------------------------------
    # AI ANALYTICS
    # --------------------------------------------------

    with tab_insights:
        st.subheader("Automated AI Analytics")

        st.caption(
            "These are automated statistical insights generated "
            "from your uploaded dataset, not an external LLM response."
        )

        if st.button("Generate Insights"):
            st.session_state.insights = generate_insights(df)

        if st.session_state.insights:
            for i, insight in enumerate(
                st.session_state.insights, 1
            ):
                st.markdown(
                    f'<div class="section-card">'
                    f'<b>Insight {i}</b><br>{insight}'
                    f'</div>',
                    unsafe_allow_html=True
                )

        st.markdown("#### Feature Relationships")

        numeric = df.select_dtypes(include="number")

        if len(numeric.columns) >= 2:
            x_axis = st.selectbox(
                "X-axis",
                numeric.columns,
                key="insight_x"
            )
            y_axis = st.selectbox(
                "Y-axis",
                [c for c in numeric.columns if c != x_axis],
                key="insight_y"
            )

            fig = px.scatter(
                df,
                x=x_axis,
                y=y_axis,
                trendline="ols",
                title=f"{x_axis} vs {y_axis}",
                template="plotly_dark" if theme == "Dark" else "plotly_white"
            )

            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("At least two numeric columns are required.")

    # --------------------------------------------------
    # MACHINE LEARNING
    # --------------------------------------------------

    with tab_ml:
        st.subheader("Machine Learning Studio")

        st.write(
            "Select a target column and train a model using "
            "your dataset."
        )

        target = st.selectbox(
            "Select target column",
            df.columns,
            key="ml_target"
        )

        model_type = st.selectbox(
            "Model type",
            ["Auto", "Classification", "Regression"],
            key="ml_type"
        )

        if st.button("Train Machine Learning Model"):
            try:
                with st.spinner("Training model..."):
                    result = train_ml_model(
                        df,
                        target,
                        model_type
                    )

                st.session_state.model_result = result
                st.success("Model training completed.")

            except Exception as error:
                st.error(str(error))

        result = st.session_state.model_result

        if result:
            st.markdown("### Model Evaluation")

            st.write(
                f"**Selected model:** {result['metrics']['Model']}"
            )

            metric_cols = st.columns(
                max(1, len(result["metrics"]) - 1)
            )

            display_metrics = {
                k: v for k, v in result["metrics"].items()
                if k != "Model"
            }

            for col, (label, value) in zip(
                metric_cols, display_metrics.items()
            ):
                with col:
                    metric_card(label, value)

            if result["details"] is not None:
                st.markdown("#### Classification Details")
                st.dataframe(
                    pd.DataFrame(result["details"]).T,
                    use_container_width=True
                )

            st.markdown("#### Predict on New Data")

            prediction_file = st.file_uploader(
                "Upload a new CSV or Excel file",
                type=["csv", "xlsx", "xls"],
                key="prediction_upload"
            )

            if prediction_file:
                try:
                    new_data = load_dataset(prediction_file)

                    predictions = predict_new_data(
                        result,
                        new_data
                    )

                    prediction_output = new_data.copy()
                    prediction_output["Predicted Result"] = predictions

                    st.dataframe(
                        prediction_output,
                        use_container_width=True
                    )

                    st.download_button(
                        "Download Predictions",
                        prediction_output.to_csv(
                            index=False
                        ).encode("utf-8"),
                        file_name="nexora_predictions.csv",
                        mime="text/csv"
                    )

                except Exception as error:
                    st.error(str(error))

    # --------------------------------------------------
    # REPORT CENTER
    # --------------------------------------------------

    with tab_reports:
        st.subheader("Report Center")

        current_insights = (
            st.session_state.insights
            or generate_insights(df)
        )

        current_metrics = {}

        if st.session_state.model_result:
            current_metrics = (
                st.session_state.model_result["metrics"]
            )

        st.write("Your dataset report is ready to generate.")

        report_name = st.text_input(
            "Report title",
            value="Nexora AI Intelligence Report"
        )

        st.download_button(
            "Download Dataset Report (CSV)",
            df.to_csv(index=False).encode("utf-8"),
            file_name="nexora_analysis_data.csv",
            mime="text/csv"
        )

        try:
            pdf = create_pdf_report(
                report_name,
                current_insights,
                current_metrics,
                profile
            )

            st.download_button(
                "Download Professional PDF Report",
                data=pdf,
                file_name="nexora_ai_report.pdf",
                mime="application/pdf"
            )

        except Exception as error:
            st.error(f"PDF generation error: {error}")


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:
    st.markdown("## ✦ NEXORA")
    st.caption("AI INTELLIGENCE PLATFORM")

    selected_theme = st.selectbox(
        "Appearance",
        ["Dark", "Light"],
        index=0 if st.session_state.theme == "Dark" else 1
    )

    if selected_theme != st.session_state.theme:
        st.session_state.theme = selected_theme
        st.rerun()

    st.divider()

    if st.session_state.user:
        user = st.session_state.user

        st.write(f"**{user['username']}**")
        st.caption(user["role"].upper())

        st.divider()

        uploaded_file = st.file_uploader(
            "Upload Dataset",
            type=["csv", "xlsx", "xls"]
        )

        if uploaded_file is not None:
            if (
                st.session_state.filename != uploaded_file.name
            ):
                try:
                    loaded_df = load_dataset(uploaded_file)

                    if loaded_df.empty:
                        st.error("The uploaded dataset is empty.")
                    else:
                        st.session_state.data = loaded_df
                        st.session_state.filename = uploaded_file.name
                        st.session_state.model_result = None
                        st.session_state.insights = None
                        st.success("Dataset loaded successfully.")
                        st.rerun()

                except Exception as error:
                    st.error(f"Upload failed: {error}")

        if st.session_state.data is not None:
            if st.button("Remove Current Dataset"):
                st.session_state.data = None
                st.session_state.filename = None
                st.session_state.model_result = None
                st.session_state.insights = None
                st.rerun()

        st.divider()

        if user["role"] == "admin":
            if st.button("Admin: User Accounts"):
                st.session_state.show_admin = True

        if st.button("Logout"):
            logout()
            st.rerun()

    else:
        st.info("Sign in to access the platform.")


# --------------------------------------------------
# APPLICATION ROUTING
# --------------------------------------------------

if st.session_state.user:
    if (
        st.session_state.get("show_admin", False)
        and st.session_state.user[
