from pathlib import Path
from main import run_file_cleaning_agent
import streamlit as st

st.set_page_config(
    page_title="LangGraph File Cleaning & Insight Agent", layout="wide"
)
st.title("LangGraph File Cleaning & Insight Agent")
st.write(
    "Upload a **CSV**, **Excel (`.xlsx` / `.xls`)**, or **PDF** file to clean"
    " the data, generate insight charts, and download the cleaned file."
)

UPLOAD_DIR = Path("./uploads")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

uploaded_file = st.file_uploader(
    "Choose a file", type=["csv", "xlsx", "xls", "pdf"]
)

if uploaded_file is not None:
  saved_path = UPLOAD_DIR / uploaded_file.name
  saved_path.write_bytes(uploaded_file.getbuffer())

  if st.button("Run Cleaning & Insight Agent", type="primary"):
    with st.spinner("Running LangGraph workflow..."):
      result = run_file_cleaning_agent(str(saved_path))

    if result.get("error"):
      st.error(result["error"])
    else:
      st.success("Cleaning and insight generation completed!")

      # Download cleaned file
      out_path = Path(result["output_file_path"])
      if out_path.exists():
        st.download_button(
            label=f"Download Cleaned File ({out_path.name})",
            data=out_path.read_bytes(),
            file_name=out_path.name,
        )

      # AI & Cleaning summary
      col1, col2 = st.columns(2)
      with col1:
        st.subheader("Cleaning Log")
        for step in result.get("cleaning_log", []):
          st.write(f"- {step}")
      with col2:
        st.subheader("Gemini Insight Summary")
        st.write(result.get("ai_summary", ""))

      # Cleaned preview
      cleaned_df = result.get("cleaned_df")
      if cleaned_df is not None:
        st.subheader("Cleaned Data Preview")
        st.dataframe(cleaned_df.head(50), use_container_width=True)

      # Insight graphs
      chart_paths = result.get("chart_paths", [])
      if chart_paths:
        st.subheader("Insight Graphs")
        cols = st.columns(min(len(chart_paths), 3))
        for idx, c_path in enumerate(chart_paths):
          with cols[idx % len(cols)]:
            st.image(c_path, use_container_width=True)