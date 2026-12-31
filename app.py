import matplotlib.pyplot as plt
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

from app.core.model_registry import (
    initialize_registry,
    get_registry_models,
    update_model_status,
    load_registered_model,
    get_registered_model_bytes
)


from app.core.experiment_tracker import (
    initialize_database,
    log_experiment,
    get_experiment_history
)

from app.core.trainer import train_models
from app.core.evaluator import (
    evaluate_classification,
    plot_confusion_matrix,
    plot_feature_importance,
    plot_roc_analysis,
    plot_precision_recall_analysis
)

initialize_database()
initialize_registry()

st.set_page_config(
    page_title="AutoML Studio",
    page_icon="🧠",
    layout="wide"
)


from pathlib import Path as _Path
_css = _Path(__file__).with_name("premium_theme.css").read_text(encoding="utf-8")

st.markdown(_css, unsafe_allow_html=True)

import streamlit.components.v1 as components

st.markdown("""
<div class="app-brand-row">
  <div class="brand-mark">A</div>
  <div>
    <div class="brand-name">AutoML <span>Studio</span></div>
    <div class="brand-kicker">INTELLIGENT MACHINE LEARNING WORKSPACE</div>
  </div>
  <div class="brand-status"><span></span> WORKSPACE READY</div>
</div>
""", unsafe_allow_html=True)

hero_left, hero_right = st.columns([1.12, 0.88], gap="large")

with hero_left:
    st.markdown("""
    <div class="hero-copy">
      <div class="hero-eyebrow">AUTOMATED MACHINE LEARNING</div>
      <h1>Turn your data into<br><span>intelligent decisions.</span></h1>
      <p>Explore datasets, train and compare models, and uncover meaningful
      patterns through one streamlined machine-learning workspace.</p>
      <div class="hero-pills">
        <span>Dataset intelligence</span><span>Model discovery</span><span>Insights</span>
      </div>
    </div>
    """, unsafe_allow_html=True)
    st.markdown('<div class="upload-heading">START WITH YOUR DATASET</div>', unsafe_allow_html=True)
    uploaded_file = st.file_uploader(
        "Drop a CSV dataset here or browse files",
        type=["csv"],
        help="Upload a CSV file with at least two columns."
    )
    if uploaded_file is None:
        st.caption("CSV files supported · Your existing analysis runs locally in this app.")

with hero_right:
    components.html("""
    <!DOCTYPE html>
    <html><head><style>
      *{box-sizing:border-box}
      html,body{margin:0;width:100%;height:100%;overflow:hidden;background:transparent}
      .scene{height:286px;width:100%;position:relative;border:1px solid rgba(113,137,220,.20);
        border-radius:24px;background:radial-gradient(circle at 50% 48%,rgba(82,111,231,.16),transparent 56%),
        linear-gradient(145deg,#f8fbff,#edf3ff 55%,#f7f4ff);overflow:hidden}
      .scene:before{content:"";position:absolute;inset:0;background-image:linear-gradient(rgba(83,111,194,.07) 1px,transparent 1px),
        linear-gradient(90deg,rgba(83,111,194,.07) 1px,transparent 1px);background-size:28px 28px;
        mask-image:radial-gradient(ellipse at center,#000 25%,transparent 82%)}
      .orbit{position:absolute;width:210px;height:210px;border:1px solid rgba(88,112,210,.20);border-radius:50%;
        left:50%;top:48%;transform:translate(-50%,-50%);animation:spin 24s linear infinite}
      .orbit.two{width:270px;height:120px;transform:translate(-50%,-50%) rotate(-28deg);animation:spin 18s linear infinite reverse}
      .core{position:absolute;left:50%;top:48%;width:74px;height:74px;transform:translate(-50%,-50%);
        border-radius:23px;background:linear-gradient(145deg,#5368e8,#24b8d2);box-shadow:0 12px 34px rgba(73,99,218,.30);
        display:grid;place-items:center;color:white;font:700 25px Inter,Arial;animation:breathe 3s ease-in-out infinite}
      .core:after{content:"";position:absolute;inset:-9px;border:1px solid rgba(76,110,224,.30);border-radius:29px;animation:ring 3s ease-out infinite}
      .node{position:absolute;width:13px;height:13px;border-radius:50%;background:#fff;border:3px solid #6578e9;
        box-shadow:0 0 0 5px rgba(101,120,233,.10),0 0 18px rgba(64,137,220,.35);animation:bob 4s ease-in-out infinite}
      .n1{left:20%;top:26%}.n2{right:18%;top:24%;animation-delay:-1s}.n3{left:16%;bottom:22%;animation-delay:-2s}
      .n4{right:20%;bottom:20%;animation-delay:-.5s}.n5{left:48%;top:9%;animation-delay:-1.7s}
      .wire{position:absolute;height:1px;transform-origin:left center;background:linear-gradient(90deg,rgba(89,112,224,.08),rgba(48,176,207,.75),rgba(89,112,224,.08))}
      .w1{width:145px;left:23%;top:31%;transform:rotate(18deg)}.w2{width:145px;left:53%;top:30%;transform:rotate(145deg)}
      .w3{width:150px;left:22%;top:73%;transform:rotate(-22deg)}.w4{width:145px;left:53%;top:65%;transform:rotate(-145deg)}
      .label{position:absolute;font:600 10px Inter,Arial;letter-spacing:1.5px;color:#7181ad}
      .l1{left:20px;top:18px}.l2{right:20px;bottom:18px}
      .spark{position:absolute;width:4px;height:4px;border-radius:50%;background:#21b9d1;box-shadow:0 0 10px #21b9d1;animation:travel 4s linear infinite}
      .s1{left:23%;top:31%}.s2{right:22%;top:29%;animation-delay:-1.3s}.s3{left:23%;bottom:27%;animation-delay:-2.4s}
      @keyframes spin{to{rotate:360deg}}@keyframes breathe{50%{transform:translate(-50%,-50%) scale(1.07)}}
      @keyframes ring{0%{transform:scale(.8);opacity:.8}100%{transform:scale(1.5);opacity:0}}
      @keyframes bob{50%{translate:0 -8px}}@keyframes travel{0%{opacity:0;translate:0 0}20%{opacity:1}100%{opacity:0;translate:65px 24px}}
      @media(prefers-reduced-motion:reduce){*{animation:none!important}}
    </style></head><body>
      <div class="scene"><div class="label l1">NEURAL SYSTEM / 01</div><div class="label l2">LEARN · ANALYZE · PREDICT</div>
      <div class="orbit"></div><div class="orbit two"></div>
      <div class="wire w1"></div><div class="wire w2"></div><div class="wire w3"></div><div class="wire w4"></div>
      <div class="node n1"></div><div class="node n2"></div><div class="node n3"></div><div class="node n4"></div><div class="node n5"></div>
      <div class="spark s1"></div><div class="spark s2"></div><div class="spark s3"></div>
      <div class="core">AI</div></div>
    </body></html>
    """, height=300, scrolling=False)

if uploaded_file is None:
    st.info("Upload a CSV file to begin your analysis.")
    st.stop()

try:
    df = pd.read_csv(uploaded_file)

    if df.empty or len(df.columns) < 2:
        st.error("Please upload a non-empty dataset with at least two columns.")
        st.stop()

    st.success("Dataset uploaded successfully!")

    # Dataset overview
    missing_total = int(df.isna().sum().sum())
    duplicate_rows = int(df.duplicated().sum())
    quality_score = 100 * (1 - missing_total / df.size)

    st.header(" Dataset Overview")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Rows", len(df))
    c2.metric("Total Columns", len(df.columns))
    c3.metric("Missing Values", missing_total)
    c4.metric("Duplicate Rows", duplicate_rows)

    st.header(" Dataset Preview")
    st.dataframe(df.head(10), use_container_width=True)

    numeric_cols = df.select_dtypes(
        include="number"
    ).columns.tolist()

    categorical_cols = df.select_dtypes(
        exclude="number"
    ).columns.tolist()

    st.header("🧬 Feature Analysis")

    left, right = st.columns(2)

    with left:
        st.subheader("Numerical Columns")
        st.write(numeric_cols)

    with right:
        st.subheader("Categorical Columns")
        st.write(categorical_cols)

    st.header("⚠️ Data Quality")
    st.metric("Completeness Score", f"{quality_score:.1f}%")

    missing_table = pd.DataFrame({
        "Column": df.columns,
        "Missing Values": df.isna().sum().values
    })

    st.dataframe(missing_table, use_container_width=True)

    # ================= AUTO EDA STUDIO =================
    st.markdown("""
    <style>
    .eda-heading {
        font-size:27px;font-weight:750;color:#273b83;
        margin:25px 0 8px;
    }
    .eda-subtitle {color:#71809b;margin-bottom:20px}
    div[data-testid="stMetric"] {
        background:linear-gradient(135deg,#ffffff,#f1f5ff);
        border:1px solid #e2e9fa;border-radius:14px;
        padding:15px;transition:transform .25s,box-shadow .25s;
    }
    div[data-testid="stMetric"]:hover {
        transform:translateY(-4px);
        box-shadow:0 10px 25px rgba(65,91,170,.12);
    }
    .stButton button {transition:all .2s ease}
    .stButton button:hover {transform:translateY(-2px)}
    </style>
    """, unsafe_allow_html=True)

    st.markdown('<div class="eda-heading">Exploratory Data Analysis Studio</div>', unsafe_allow_html=True)
    st.markdown('<div class="eda-subtitle">Explore, clean, visualize and understand your dataset through 12 interactive experiments.</div>', unsafe_allow_html=True)

    if "eda_cleaned_df" not in st.session_state or st.session_state.get("eda_source_name") != uploaded_file.name:
        st.session_state["eda_cleaned_df"] = df.copy()
        st.session_state["eda_source_name"] = uploaded_file.name

    edf = st.session_state["eda_cleaned_df"]
    numeric = edf.select_dtypes(include="number").columns.tolist()
    categorical = edf.select_dtypes(exclude="number").columns.tolist()

    nav = st.radio(
        "WORKSPACE NAVIGATION",
        ["Overview", "Dataset Explorer", "Statistics", "Data Quality",
         "Cleaning", "Duplicates", "Filtering", "Grouping",
         "Outliers", "Bar & Pie", "Line & Scatter", "Correlation", "EDA Report"],
        horizontal=True,
        key="eda_navigation"
    )

    st.divider()

    # EXPERIMENT 1
    if nav == "Overview":
        st.subheader("Dataset Overview")
        a,b,c,d = st.columns(4)
        a.metric("Rows",len(edf))
        b.metric("Columns",len(edf.columns))
        c.metric("Missing values",int(edf.isna().sum().sum()))
        d.metric("Duplicate rows",int(edf.duplicated().sum()))
        st.progress(max(0,min(1,float(edf.notna().sum().sum()/max(1,edf.size)))))
        st.caption("Dataset completeness")
        st.dataframe(edf.head(10),use_container_width=True)
        st.write("Numerical features:",numeric)
        st.write("Categorical features:",categorical)

    elif nav == "Dataset Explorer":
        st.subheader("Experiment 1 — Dataset Exploration")
        view = st.selectbox("Choose dataset inspection",["First 5 rows","First 10 rows","Last 5 rows","All records","Column information","Data types","Dataset shape"])
        if view == "First 5 rows": st.dataframe(edf.head(),use_container_width=True)
        elif view == "First 10 rows": st.dataframe(edf.head(10),use_container_width=True)
        elif view == "Last 5 rows": st.dataframe(edf.tail(),use_container_width=True)
        elif view == "All records": st.dataframe(edf,use_container_width=True)
        elif view == "Column information":
            st.dataframe(pd.DataFrame({"Column":edf.columns,"Data Type":edf.dtypes.astype(str).values,"Non-null":edf.notna().sum().values,"Null":edf.isna().sum().values}),use_container_width=True)
        elif view == "Data types": st.write(edf.dtypes)
        else: st.write({"Rows":len(edf),"Columns":len(edf.columns),"Shape":edf.shape})
        st.subheader("Complete statistical description")
        st.dataframe(edf.describe(include="all").transpose(),use_container_width=True)

    # EXPERIMENT 2
    elif nav == "Statistics":
        st.subheader("Experiment 2 — Statistical Analysis")
        if numeric:
            selected = st.multiselect("Select numerical columns",numeric,default=numeric)
            if selected:
                stats = edf[selected].agg(["mean","median","std","min","max"]).T
                stats["mode"] = [edf[col].mode().iloc[0] if not edf[col].mode().empty else None for col in selected]
                st.dataframe(stats,use_container_width=True)
                col = st.selectbox("Visualize numerical distribution",selected)
                fig,ax = plt.subplots(figsize=(9,4))
                edf[col].dropna().hist(bins=25,ax=ax)
                ax.set_title(f"Distribution of {col}")
                st.pyplot(fig)
                plt.close(fig)
        else: st.info("No numerical columns detected.")

    # EXPERIMENT 3
    elif nav == "Data Quality":
        st.subheader("Experiment 3 — Data Quality Analysis")
        quality = pd.DataFrame({
            "Column":edf.columns,
            "Data Type":edf.dtypes.astype(str).values,
            "Missing":edf.isna().sum().values,
            "Missing %":(edf.isna().mean()*100).round(2).values,
            "Unique Values":edf.nunique().values
        })
        st.dataframe(quality,use_container_width=True)
        st.metric("Completeness",f"{100*edf.notna().sum().sum()/max(1,edf.size):.2f}%")
        st.bar_chart(quality.set_index("Column")["Missing"])

    # EXPERIMENT 4
    elif nav == "Cleaning":
        st.subheader("Experiment 4 — Data Cleaning")
        st.info("Cleaning operations update a separate working dataset. Your original upload remains unchanged.")
        method = st.selectbox("Cleaning method",["Fill with mean","Fill with median","Fill with mode","Drop incomplete rows"])
        columns = st.multiselect("Select columns",edf.columns.tolist(),default=edf.columns.tolist())
        if st.button("Apply Cleaning",type="primary"):
            cleaned = edf.copy()
            for col in columns:
                if method == "Fill with mean" and pd.api.types.is_numeric_dtype(cleaned[col]):
                    cleaned[col] = cleaned[col].fillna(cleaned[col].mean())
                elif method == "Fill with median" and pd.api.types.is_numeric_dtype(cleaned[col]):
                    cleaned[col] = cleaned[col].fillna(cleaned[col].median())
                elif method == "Fill with mode" and not cleaned[col].mode().empty:
                    cleaned[col] = cleaned[col].fillna(cleaned[col].mode().iloc[0])
                elif method == "Drop incomplete rows":
                    cleaned = cleaned.dropna(subset=columns)
            st.session_state["eda_cleaned_df"] = cleaned
            st.success("Cleaning operation completed.")
            st.rerun()
        st.write("Remaining missing values:",int(edf.isna().sum().sum()))
        st.download_button("Download cleaned CSV",edf.to_csv(index=False).encode("utf-8"),"cleaned_dataset.csv","text/csv")

    # EXPERIMENT 5
    elif nav == "Duplicates":
        st.subheader("Experiment 5 — Duplicate Detection")
        duplicates = edf[edf.duplicated(keep=False)]
        st.metric("Duplicate records",int(edf.duplicated().sum()))
        st.dataframe(duplicates,use_container_width=True)
        if st.button("Remove Duplicate Records",type="primary"):
            st.session_state["eda_cleaned_df"] = edf.drop_duplicates().reset_index(drop=True)
            st.success("Duplicates removed.")
            st.rerun()

    # EXPERIMENT 6
    elif nav == "Filtering":
        st.subheader("Experiment 6 — Filtering and Sorting")
        column = st.selectbox("Column",edf.columns.tolist())
        if pd.api.types.is_numeric_dtype(edf[column]):
            operation = st.selectbox("Condition",[">","<","=",">=","<="])
            value = st.number_input("Value",value=float(edf[column].median()) if edf[column].notna().any() else 0.0)
            conditions = {">":edf[column]>value,"<":edf[column]<value,"=":edf[column]==value,">=":edf[column]>=value,"<=":edf[column]<=value}
            filtered = edf[conditions[operation]]
        else:
            values = edf[column].dropna().unique().tolist()
            selected_value = st.selectbox("Select category",values)
            filtered = edf[edf[column] == selected_value]
        sort_col = st.selectbox("Sort results by",edf.columns.tolist(),key="eda_sort")
        ascending = st.checkbox("Ascending order",True)
        filtered = filtered.sort_values(sort_col,ascending=ascending)
        st.metric("Matching records",len(filtered))
        st.dataframe(filtered,use_container_width=True)
        st.download_button("Download filtered CSV",filtered.to_csv(index=False).encode(),"filtered_dataset.csv","text/csv")

    # EXPERIMENT 7
    elif nav == "Grouping":
        st.subheader("Experiment 7 — Grouping and Aggregation")
        if categorical and numeric:
            group_col = st.selectbox("Grouping column",categorical)
            value_col = st.selectbox("Numerical column",numeric)
            operations = st.multiselect("Aggregations",["mean","sum","min","max","count","median"],default=["mean","sum","count"])
            if operations:
                grouped = edf.groupby(group_col,dropna=False)[value_col].agg(operations)
                st.dataframe(grouped,use_container_width=True)
                st.bar_chart(grouped)
        else: st.info("Grouping requires categorical and numerical columns.")

    # EXPERIMENT 8
    elif nav == "Outliers":
        st.subheader("Experiment 8 — Outlier Detection")
        if numeric:
            col = st.selectbox("Numerical feature",numeric)
            series = edf[col].dropna()
            q1,q3 = series.quantile([.25,.75])
            iqr = q3-q1
            low,high = q1-1.5*iqr,q3+1.5*iqr
            outliers = edf[(edf[col]<low)|(edf[col]>high)]
            a,b,c = st.columns(3)
            a.metric("Lower threshold",round(float(low),3))
            b.metric("Upper threshold",round(float(high),3))
            c.metric("Outliers",len(outliers))
            st.dataframe(outliers,use_container_width=True)
            fig,ax = plt.subplots(figsize=(9,4))
            ax.boxplot(series)
            ax.set_title(f"Outlier analysis: {col}")
            st.pyplot(fig)
            plt.close(fig)
        else: st.info("No numerical columns available.")

    # EXPERIMENT 9
    elif nav == "Bar & Pie":
        st.subheader("Experiment 9 — Bar and Pie Charts")
        if categorical:
            col = st.selectbox("Categorical column",categorical)
            counts = edf[col].value_counts().head(20)
            chart = st.selectbox("Chart type",["Bar","Pie"])
            fig,ax = plt.subplots(figsize=(9,5))
            if chart == "Bar":
                counts.plot(kind="bar",ax=ax)
                ax.set_ylabel("Count")
            else:
                counts.plot(kind="pie",autopct="%1.1f%%",ax=ax)
                ax.set_ylabel("")
            ax.set_title(f"{chart} chart — {col}")
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
        else: st.info("No categorical columns found.")

    # EXPERIMENT 10
    elif nav == "Line & Scatter":
        st.subheader("Experiment 10 — Line and Scatter Plots")
        if len(numeric)>=2:
            x = st.selectbox("X axis",numeric)
            y = st.selectbox("Y axis",[c for c in numeric if c!=x])
            kind = st.selectbox("Visualization",["Scatter","Line"])
            fig,ax = plt.subplots(figsize=(10,5))
            if kind == "Scatter": ax.scatter(edf[x],edf[y],alpha=.65)
            else: ax.plot(edf[x],edf[y],alpha=.7)
            ax.set_xlabel(x)
            ax.set_ylabel(y)
            ax.set_title(f"{kind}: {x} vs {y}")
            ax.grid(alpha=.2)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
        else: st.info("At least two numerical columns are required.")

    # EXPERIMENT 11
    elif nav == "Correlation":
        st.subheader("Experiment 11 — Correlation Analysis")
        if len(numeric)>=2:
            selected = st.multiselect("Select features",numeric,default=numeric)
            if len(selected)>=2:
                corr = edf[selected].corr(method="pearson")
                fig,ax = plt.subplots(figsize=(9,7))
                im = ax.imshow(corr,cmap="coolwarm",vmin=-1,vmax=1)
                ax.set_xticks(range(len(selected)))
                ax.set_yticks(range(len(selected)))
                ax.set_xticklabels(selected,rotation=45,ha="right")
                ax.set_yticklabels(selected)
                for i in range(len(selected)):
                    for j in range(len(selected)):
                        ax.text(j,i,f"{corr.iloc[i,j]:.2f}",ha="center",va="center",fontsize=8)
                fig.colorbar(im,ax=ax)
                fig.tight_layout()
                st.pyplot(fig)
                plt.close(fig)
                st.dataframe(corr,use_container_width=True)
        else: st.info("At least two numerical columns are required.")

    # EXPERIMENT 12
    elif nav == "EDA Report":
        st.subheader("Experiment 12 — Complete EDA Report")
        st.write("Automated dataset analysis summary.")
        st.dataframe(edf.describe(include="all").transpose(),use_container_width=True)
        missing = pd.DataFrame({"Column":edf.columns,"Missing":edf.isna().sum().values})
        st.write("Missing value report")
        st.dataframe(missing,use_container_width=True)
        st.write("Duplicate records:",int(edf.duplicated().sum()))
        st.write("Numerical columns:",numeric)
        st.write("Categorical columns:",categorical)
        report = (
            "AUTOML STUDIO - EDA REPORT\n\n"
            + f"Rows: {len(edf)}\nColumns: {len(edf.columns)}\n"
            + f"Missing values: {int(edf.isna().sum().sum())}\n"
            + f"Duplicate rows: {int(edf.duplicated().sum())}\n\n"
            + edf.describe(include="all").transpose().to_string()
        )
        st.download_button("Download EDA Report",report.encode("utf-8"),"EDA_Report.txt","text/plain")
        st.download_button("Download Dataset CSV",edf.to_csv(index=False).encode("utf-8"),"eda_dataset.csv","text/csv")

    st.divider()
    st.caption("EDA Workspace | 12 interactive experiments | Powered by Pandas, NumPy and Matplotlib")
    # =============== END AUTO EDA STUDIO ===============

    # Model training
    st.header("🎯 Automated ML Training")

    target = st.selectbox(
        "Choose the column you want to predict",
        df.columns.tolist(),
        index=len(df.columns) - 1
    )

    if st.button(
        "🚀 Train and Compare ML Models",
        type="primary"
    ):
        try:
            with st.spinner("Training machine-learning models..."):
                result = train_models(df, target)

            st.session_state["training_result"] = result
            st.session_state["training_target"] = target

            st.session_state.pop("last_prediction", None)

            try:
                experiment_id = log_experiment(
                    result,
                    uploaded_file.name,
                    target,
                    len(df),
                    len(df.columns)
                )
                st.success(
                    f"Experiment saved successfully: {experiment_id}"
                )
            except Exception as tracking_error:
                st.warning(
                    f"Model trained, but experiment tracking failed: "
                    f"{tracking_error}"
                )


        except Exception as error:
            st.error(f"Training failed: {error}")

    result = st.session_state.get("training_result")

    if (
        result is not None
        and st.session_state.get("training_target") == target
    ):

        st.divider()
        st.header("🏆 Advanced Model Comparison")

        st.success(f"Detected ML task: {result['task']}")

        if result["task"] == "Classification":
            comparison = pd.DataFrame([
                {
                    "Model": item["name"],
                    "Accuracy": round(item["accuracy"], 4),
                    "Weighted F1": round(item["f1_score"], 4),
                    "CV Accuracy": (
                        round(item["cv_score"], 4)
                        if item.get("cv_score") is not None else None
                    )
                }
                for item in result["results"]
            ])
        else:
            comparison = pd.DataFrame([
                {
                    "Model": item["name"],
                    "R2 Score": round(item["r2_score"], 4),
                    "Mean Absolute Error": round(item["mae"], 4),
                    "CV R2": (
                        round(item["cv_score"], 4)
                        if item.get("cv_score") is not None else None
                    )
                }
                for item in result["results"]
            ])

        st.subheader(" Performance Comparison")
        st.dataframe(comparison, use_container_width=True)

        st.download_button(
            "⬇️ Download Model Comparison CSV",
            data=comparison.to_csv(index=False).encode("utf-8"),
            file_name="automl_model_comparison.csv",
            mime="text/csv"
        )


        # Phase 5 Step 4: Cross-validation visualization and insights
        st.divider()
        st.header("📈 Cross-Validation & Model Insights")

        is_classification = result["task"] == "Classification"
        test_key = "accuracy" if is_classification else "r2_score"
        test_label = "Test Accuracy" if is_classification else "Test R²"
        cv_label = "CV Accuracy" if is_classification else "CV R²"

        insight_rows = []

        for item in result["results"]:
            test_score = item.get(test_key)
            cv_score = item.get("cv_score")

            insight_rows.append({
                "Model": item["name"],
                "Test Score": test_score,
                "Cross-Validation Score": cv_score,
                "Performance Gap": (
                    test_score - cv_score
                    if test_score is not None and cv_score is not None
                    else None
                )
            })

        insights_df = pd.DataFrame(insight_rows)
        ranked_df = insights_df.sort_values(
            "Test Score",
            ascending=False,
            na_position="last"
        ).reset_index(drop=True)

        ranked_df.insert(
            0,
            "Rank",
            range(1, len(ranked_df) + 1)
        )

        st.subheader("🏅 Model Ranking")
        st.dataframe(
            ranked_df.round(4),
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "⬇️ Download Model Rankings CSV",
            data=ranked_df.to_csv(index=False).encode("utf-8"),
            file_name="automl_model_rankings.csv",
            mime="text/csv"
        )

        st.subheader(" Test vs Cross-Validation Performance")

        chart_df = insights_df.dropna(
            subset=["Test Score", "Cross-Validation Score"]
        )

        if not chart_df.empty:
            fig, ax = plt.subplots(figsize=(10, 5))

            positions = range(len(chart_df))
            width = 0.35

            ax.bar(
                [p - width / 2 for p in positions],
                chart_df["Test Score"],
                width,
                label=test_label
            )

            ax.bar(
                [p + width / 2 for p in positions],
                chart_df["Cross-Validation Score"],
                width,
                label=cv_label
            )

            ax.set_xticks(list(positions))
            ax.set_xticklabels(
                chart_df["Model"],
                rotation=15,
                ha="right"
            )
            ax.set_ylabel("Performance Score")
            ax.set_title("Model Generalization Comparison")
            ax.legend()
            ax.grid(axis="y", alpha=0.25)
            fig.tight_layout()

            st.pyplot(fig)
            plt.close(fig)
        else:
            st.info("Cross-validation comparison is unavailable.")

        st.subheader(" Automated Model Insights")

        top_row = ranked_df.iloc[0]
        st.success(
            f"Top-performing model: {top_row['Model']} "
            f"with {test_label.lower()} of {top_row['Test Score']:.4f}."
        )

        gap = top_row["Performance Gap"]

        if pd.notna(gap):
            st.write(
                f"**Generalization gap:** {gap:.4f} "
                f"(test score minus cross-validation score)."
            )

            if abs(gap) <= 0.05:
                st.info(
                    "The test and cross-validation scores are close, "
                    "suggesting consistent performance on this split."
                )
            elif gap > 0.05:
                st.warning(
                    "The test score is noticeably higher than the "
                    "cross-validation score. Validate on additional data."
                )
            else:
                st.warning(
                    "The test score is lower than the cross-validation "
                    "score. This may indicate split variation or "
                    "generalization difficulty."
                )

        if len(ranked_df) > 1:
            runner_up = ranked_df.iloc[1]
            difference = top_row["Test Score"] - runner_up["Test Score"]

            st.write(
                f"**Lead over second-ranked model:** "
                f"{difference:.4f} compared with {runner_up['Model']}."
            )

        st.caption(
            "Insights are based on the current held-out test set and "
            "cross-validation results. They are not a guarantee of "
            "performance on future data."
        )

        best = result["best_model"]

        st.subheader("🥇 Best Model")
        st.success(f"Recommended model: {best['name']}")

        if result["task"] == "Classification":
            a, b, c = st.columns(3)
            a.metric("Test Accuracy", f"{best['accuracy']:.2%}")
            b.metric("Weighted F1", f"{best['f1_score']:.4f}")
            c.metric(
                "Cross-validation Accuracy",
                f"{best['cv_score']:.2%}" if best.get("cv_score") is not None else "N/A"
            )
        else:
            a, b, c = st.columns(3)
            a.metric("Test R2", f"{best['r2_score']:.4f}")
            b.metric("Mean Absolute Error", f"{best['mae']:.4f}")
            c.metric(
                "Cross-validation R2",
                f"{best['cv_score']:.4f}" if best.get("cv_score") is not None else "N/A"
            )

        st.caption(
            f"Held-out test rows: {result['test_rows']} | "
            f"Cross-validation folds: {result.get('cv_folds', 0)}"
        )

        st.subheader("⚙️ Hyperparameter Optimization")

        for item in result["results"]:
            with st.expander(f"🔧 {item['name']} — Tuning Details"):
                st.write("Best hyperparameters:")
                st.json(item.get("best_params", {}))

                if item.get("cv_score") is not None:
                    st.write(f"Cross-validation score: {item['cv_score']:.4f}")
                else:
                    st.info("Cross-validation unavailable for this dataset.")

        # Professional model evaluation
        st.divider()
        st.header("?? Professional Model Evaluation")

        X_test = result["X_test"]
        y_test = result["y_test"]

        if result["task"] == "Classification":
            evaluation = evaluate_classification(
                best["pipeline"],
                X_test,
                y_test
            )

            st.subheader("?? Classification Report")

            report_df = pd.DataFrame(
                evaluation["report"]
            ).transpose()

            st.dataframe(
                report_df.round(4),
                use_container_width=True
            )

            st.download_button(
                "⬇️ Download Classification Report",
                data=report_df.to_csv().encode("utf-8"),
                file_name="automl_classification_report.csv",
                mime="text/csv"
            )


            st.subheader("?? Confusion Matrix")

            labels = best["pipeline"].named_steps["model"].classes_

            confusion_fig = plot_confusion_matrix(
                evaluation["confusion_matrix"],
                labels
            )

            st.pyplot(confusion_fig)
            plt.close(confusion_fig)

            st.subheader("📈 ROC Curve and AUC")

            try:
                roc_fig, auc_scores = plot_roc_analysis(
                    best["pipeline"],
                    X_test,
                    y_test
                )

                st.pyplot(roc_fig)
                plt.close(roc_fig)

                st.write("Area Under the Curve (AUC)")
                st.dataframe(
                    pd.DataFrame([
                        {"Class": name, "AUC Score": score}
                        for name, score in auc_scores.items()
                    ]),
                    use_container_width=True
                )

            except Exception as error:
                st.warning(f"ROC analysis unavailable: {error}")

            st.subheader("🎯 Precision–Recall Analysis")

            try:
                pr_fig, pr_scores = plot_precision_recall_analysis(
                    best["pipeline"],
                    X_test,
                    y_test
                )

                st.pyplot(pr_fig)
                plt.close(pr_fig)

                st.write("Average Precision Scores")
                st.dataframe(
                    pd.DataFrame([
                        {"Class": name, "Average Precision": score}
                        for name, score in pr_scores.items()
                    ]),
                    use_container_width=True
                )

            except Exception as error:
                st.warning(f"Precision–Recall analysis unavailable: {error}")


        st.subheader("?? Feature Importance")

        importance_fig, importance_df = plot_feature_importance(
            best["pipeline"],
            X_test,
            y_test,
            result["task"]
        )

        st.pyplot(importance_fig)
        plt.close(importance_fig)

        st.dataframe(
            importance_df.round(4),
            use_container_width=True
        )


        # Save trained model
        export_dir = Path("exports")
        export_dir.mkdir(exist_ok=True)

        model_path = export_dir / "best_model.joblib"
        joblib.dump(best["pipeline"], model_path)

        with open(model_path, "rb") as model_file:
            st.download_button(
                "📥 Download Best Trained Model",
                data=model_file,
                file_name="best_model.joblib",
                mime="application/octet-stream"
            )

        # Interactive prediction
        st.divider()
        st.header("🔮 Interactive Prediction Studio")

        st.write(
            "Enter new feature values to predict using your trained model."
        )

        feature_columns = [
            col for col in df.columns if col != target
        ]

        with st.form("prediction_form"):
            prediction_values = {}

            st.subheader("Input Features")

            for column in feature_columns:

                if pd.api.types.is_numeric_dtype(df[column]):
                    median = df[column].median()

                    default = (
                        float(median)
                        if pd.notna(median) else 0.0
                    )

                    prediction_values[column] = st.number_input(
                        column.replace("_", " ").title(),
                        value=default,
                        format="%.3f"
                    )

                else:
                    options = df[column].dropna().unique().tolist()

                    if options:
                        prediction_values[column] = st.selectbox(
                            column.replace("_", " ").title(),
                            options=options
                        )
                    else:
                        prediction_values[column] = st.text_input(
                            column.replace("_", " ").title()
                        )

            predict_clicked = st.form_submit_button(
                "✨ Predict Now",
                type="primary"
            )

        if predict_clicked:
            try:
                input_df = pd.DataFrame(
                    [prediction_values],
                    columns=feature_columns
                )

                prediction = best["pipeline"].predict(input_df)[0]

                st.session_state["last_prediction"] = str(prediction)

                st.success("Prediction completed successfully!")
                st.metric(
                    "Predicted Result",
                    str(prediction)
                )

                if result["task"] == "Classification":
                    if hasattr(best["pipeline"], "predict_proba"):
                        probabilities = best["pipeline"].predict_proba(
                            input_df
                        )[0]

                        classes = (
                            best["pipeline"]
                            .named_steps["model"]
                            .classes_
                        )

                        probability_df = pd.DataFrame({
                            "Species / Class": classes,
                            "Probability": probabilities
                        }).sort_values(
                            "Probability",
                            ascending=False
                        )

                        st.subheader(" Prediction Confidence")
                        st.dataframe(
                            probability_df,
                            use_container_width=True
                        )

                        st.caption(
                            "Probabilities are model estimates, not guarantees."
                        )

            except Exception as error:
                st.error(f"Prediction failed: {error}")

        # Phase 5 Step 5: Batch Prediction Intelligence
        st.divider()
        st.header("📦 Batch Prediction Studio")

        st.write(
            "Upload a CSV containing unseen records to generate "
            "predictions for multiple rows at once."
        )

        batch_file = st.file_uploader(
            "Upload prediction dataset (CSV)",
            type=["csv"],
            key="automl_batch_prediction_upload"
        )

        if batch_file is not None:
            try:
                batch_df = pd.read_csv(batch_file)

                if batch_df.empty:
                    st.error("The uploaded CSV contains no records.")

                else:
                    missing_columns = [
                        col for col in feature_columns
                        if col not in batch_df.columns
                    ]

                    if missing_columns:
                        st.error(
                            "Missing required feature columns: "
                            + ", ".join(missing_columns)
                        )

                    else:
                        extra_columns = [
                            col for col in batch_df.columns
                            if col not in feature_columns
                        ]

                        if extra_columns:
                            st.info(
                                "Additional columns will be ignored: "
                                + ", ".join(extra_columns)
                            )

                        batch_input = batch_df[feature_columns].copy()

                        st.subheader("Uploaded Dataset Preview")
                        st.dataframe(
                            batch_input.head(10),
                            use_container_width=True
                        )

                        st.caption(
                            f"Records: {len(batch_input)} | "
                            f"Features: {len(feature_columns)}"
                        )

                        if st.button(
                            "🚀 Generate Batch Predictions",
                            type="primary",
                            key="automl_generate_batch_predictions"
                        ):
                            batch_predictions = best["pipeline"].predict(
                                batch_input
                            )

                            batch_results = batch_input.copy()
                            batch_results["Prediction"] = batch_predictions

                            if (
                                result["task"] == "Classification"
                                and hasattr(best["pipeline"], "predict_proba")
                            ):
                                probabilities = (
                                    best["pipeline"].predict_proba(batch_input)
                                )

                                batch_results["Prediction Confidence"] = (
                                    probabilities.max(axis=1)
                                )

                            st.session_state[
                                "automl_batch_results"
                            ] = batch_results

                            st.success(
                                f"Successfully generated "
                                f"{len(batch_results)} predictions!"
                            )

                        batch_results = st.session_state.get(
                            "automl_batch_results"
                        )

                        if batch_results is not None:
                            st.subheader("📋 Batch Prediction Results")

                            st.dataframe(
                                batch_results,
                                use_container_width=True
                            )

                            st.download_button(
                                "⬇️ Download Batch Predictions CSV",
                                data=batch_results.to_csv(
                                    index=False
                                ).encode("utf-8"),
                                file_name="automl_batch_predictions.csv",
                                mime="text/csv",
                                key="automl_batch_predictions_download"
                            )

                            st.subheader(" Prediction Distribution")

                            fig, ax = plt.subplots(figsize=(9, 5))

                            if result["task"] == "Classification":
                                distribution = (
                                    batch_results["Prediction"]
                                    .value_counts()
                                )

                                distribution.plot(
                                    kind="bar",
                                    ax=ax
                                )

                                ax.set_xlabel("Predicted Class")
                                ax.set_ylabel("Number of Records")
                                ax.set_title(
                                    "Predicted Class Distribution"
                                )

                            else:
                                batch_results["Prediction"].plot(
                                    kind="hist",
                                    bins=15,
                                    ax=ax
                                )

                                ax.set_xlabel("Predicted Value")
                                ax.set_ylabel("Number of Records")
                                ax.set_title(
                                    "Predicted Value Distribution"
                                )

                            fig.tight_layout()
                            st.pyplot(fig)
                            plt.close(fig)

                            if "Prediction Confidence" in batch_results:
                                st.subheader(
                                    "🎯 Confidence Overview"
                                )

                                average_confidence = (
                                    batch_results[
                                        "Prediction Confidence"
                                    ].mean()
                                )

                                st.metric(
                                    "Average Prediction Confidence",
                                    f"{average_confidence:.2%}"
                                )

                                st.caption(
                                    "Confidence values are model probability "
                                    "estimates, not guarantees of correctness."
                                )

            except Exception as error:
                st.error(
                    f"Batch prediction failed: {error}"
                )

    st.header("🧪 Experiment Tracking & Model Registry")

    try:
        experiment_history = get_experiment_history()

        if experiment_history.empty:
            st.info("No experiments have been recorded yet. Train a model to create your first experiment.")
        else:
            st.metric("Total Experiments", len(experiment_history))

            st.subheader("Experiment History")
            st.dataframe(
                experiment_history,
                use_container_width=True,
                hide_index=True
            )

            st.download_button(
                "Download Experiment History (CSV)",
                data=experiment_history.to_csv(index=False).encode("utf-8"),
                file_name="automl_experiment_history.csv",
                mime="text/csv"
            )

            if "artifact_path" in experiment_history.columns:
                st.subheader("Registered Model Artifacts")
                st.caption(
                    "Each successful training run stores its best model "
                    "pipeline in the local model registry."
                )
                st.dataframe(
                    experiment_history[
                        ["experiment_id", "best_model", "artifact_path"]
                    ],
                    use_container_width=True,
                    hide_index=True
                )

    except Exception as history_error:
        st.warning(f"Could not load experiment history: {history_error}")

    st.header("🏛️ Advanced Model Registry")

    try:
        registry_df = get_registry_models()

        if registry_df.empty:
            st.info("No registered models available yet.")
        else:
            production_count = int(
                (registry_df["status"] == "Production").sum()
            )
            staging_count = int(
                (registry_df["status"] == "Staging").sum()
            )
            archived_count = int(
                (registry_df["status"] == "Archived").sum()
            )

            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Total Models", len(registry_df))
            col2.metric("Production", production_count)
            col3.metric("Staging", staging_count)
            col4.metric("Archived", archived_count)

            st.subheader("Registered Model Catalogue")

            display_columns = [
                "model_name", "task", "version", "status",
                "dataset_name", "accuracy", "r2_score", "cv_score"
            ]

            st.dataframe(
                registry_df[display_columns],
                use_container_width=True,
                hide_index=True
            )

            model_ids = registry_df["model_id"].tolist()

            selected_id = st.selectbox(
                "Select a registered model",
                options=model_ids,
                format_func=lambda mid: (
                    lambda r: (
                        f"{r['model_name']} | "
                        f"v{r['version']} | {r['status']}"
                    )
                )(registry_df.loc[
                    registry_df["model_id"] == mid
                ].iloc[0])
            )

            selected_model = registry_df[
                registry_df["model_id"] == selected_id
            ].iloc[0]

            st.write(
                f"**Selected:** {selected_model['model_name']} "
                f"(Version {selected_model['version']})"
            )

            st.write(f"**Current status:** {selected_model['status']}")

            action_col1, action_col2 = st.columns(2)

            with action_col1:
                new_status = st.selectbox(
                    "Change model status",
                    options=["Staging", "Production", "Archived"],
                    index=[
                        "Staging", "Production", "Archived"
                    ].index(selected_model["status"]),
                    key="registry_status_choice"
                )

                if st.button("Update Model Status"):
                    update_model_status(selected_id, new_status)
                    st.success(f"Model status updated to {new_status}.")
                    st.rerun()

            with action_col2:
                try:
                    artifact_bytes = get_registered_model_bytes(
                        selected_id
                    )

                    st.download_button(
                        "Download Registered Model",
                        data=artifact_bytes,
                        file_name=(
                            f"{selected_model['model_name']}_"
                            f"v{selected_model['version']}.joblib"
                        ),
                        mime="application/octet-stream"
                    )
                except Exception as artifact_error:
                    st.error(
                        f"Model download unavailable: {artifact_error}"
                    )

            if st.button("Load Selected Model for Prediction"):
                try:
                    loaded_model = load_registered_model(selected_id)
                    st.session_state["registered_model"] = loaded_model
                    st.session_state["registered_model_id"] = selected_id
                    st.success(
                        "Registered model loaded into session successfully."
                    )
                    st.info(
                        "The model is available in session state as "
                        "registered_model. Your existing prediction "
                        "workflow remains unchanged."
                    )
                except Exception as load_error:
                    st.error(f"Could not load model: {load_error}")

    except Exception as registry_error:
        st.error(f"Model registry error: {registry_error}")

    st.header("📈 Statistical Summary")

    st.dataframe(
        df.describe(include="all").transpose(),
        use_container_width=True
    )

except Exception as error:
    st.error(f"Could not process this dataset: {error}")

st.divider()
st.caption("AutoML Studio | Built with Python and Scikit-learn")



