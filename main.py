from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Literal, TypedDict

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import END, START, StateGraph
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

load_dotenv()

OUTPUT_DIR = Path(os.getenv("OUTPUT_DIR", "./outputs"))
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# 1. Shared Graph State
class CleaningAgentState(TypedDict):
  file_path: str
  file_ext: str
  raw_df: pd.DataFrame | None
  cleaned_df: pd.DataFrame | None
  cleaning_log: list[str]
  insights_summary: dict[str, Any]
  ai_summary: str
  chart_paths: list[str]
  output_file_path: str
  error: str | None


def _get_llm() -> ChatGoogleGenerativeAI:
  return ChatGoogleGenerativeAI(
      model="gemini-2.5-flash",
      temperature=0.2,
  )


# 2. Graph Nodes
def detect_file_node(state: CleaningAgentState) -> dict[str, Any]:
  """Validate file existence and detect file extension."""
  path = Path(state["file_path"])
  if not path.exists() or not path.is_file():
    return {
        "file_ext": "",
        "error": f"File not found: {state['file_path']}",
        "cleaning_log": ["ERROR: File does not exist."],
    }

  ext = path.suffix.lower()
  if ext not in {".csv", ".xlsx", ".xls", ".pdf"}:
    return {
        "file_ext": ext,
        "error": f"Unsupported file format '{ext}'. Allowed: .csv, .xlsx, .xls, .pdf",
        "cleaning_log": [f"ERROR: Unsupported file format '{ext}'."],
    }

  return {
      "file_ext": ext,
      "error": None,
      "cleaning_log": [f"Detected valid file '{path.name}' ({ext})."],
  }


def load_csv_node(state: CleaningAgentState) -> dict[str, Any]:
  """Load CSV into a pandas DataFrame."""
  try:
    df = pd.read_csv(state["file_path"])
    return {
        "raw_df": df,
        "cleaning_log": [
            f"Loaded CSV with {len(df)} rows and {len(df.columns)} columns."
        ],
    }
  except UnicodeDecodeError:
    try:
      df = pd.read_csv(state["file_path"], encoding="latin1")
      return {
          "raw_df": df,
          "cleaning_log": [
              f"Loaded CSV (latin1 fallback) with {len(df)} rows and"
              f" {len(df.columns)} columns."
          ],
      }
    except Exception as exc:
      return {"error": f"Failed to read CSV: {exc}"}
  except Exception as exc:
    return {"error": f"Failed to read CSV: {exc}"}


def load_excel_node(state: CleaningAgentState) -> dict[str, Any]:
  """Load Excel (.xlsx / .xls) into a pandas DataFrame."""
  try:
    df = pd.read_excel(state["file_path"])
    return {
        "raw_df": df,
        "cleaning_log": [
            f"Loaded Excel with {len(df)} rows and {len(df.columns)} columns."
        ],
    }
  except Exception as exc:
    return {"error": f"Failed to read Excel file: {exc}"}


def load_pdf_node(state: CleaningAgentState) -> dict[str, Any]:
  """Extract PDF text with PyPDFLoader and structure into a DataFrame."""
  try:
    loader = PyPDFLoader(state["file_path"])
    docs = loader.load()
    rows = []
    for i, doc in enumerate(docs, start=1):
      cleaned_text = re.sub(r"\s+", " ", doc.page_content).strip()
      for line_idx, line in enumerate(doc.page_content.splitlines(), start=1):
        line_clean = line.strip()
        if line_clean:
          rows.append({
              "page": i,
              "line_no": line_idx,
              "content": line_clean,
              "char_count": len(line_clean),
          })
    if not rows and docs:
      rows = [
          {
              "page": 1,
              "line_no": 1,
              "content": re.sub(r"\s+", " ", docs[0].page_content).strip(),
              "char_count": len(docs[0].page_content),
          }
      ]
    df = pd.DataFrame(rows)
    if df.empty:
      return {"error": "No text could be extracted from the PDF."}
    return {
        "raw_df": df,
        "cleaning_log": [
            f"Extracted {len(docs)} PDF pages into {len(df)} structured text"
            " rows."
        ],
    }
  except Exception as exc:
    return {"error": f"Failed to parse PDF: {exc}"}


def clean_data_node(state: CleaningAgentState) -> dict[str, Any]:
  """Clean column names, strings, duplicates, missing values, and types."""
  df = state.get("raw_df")
  if df is None or df.empty:
    return {"error": "Dataset is empty; nothing to clean."}

  logs: list[str] = []
  work = df.copy()
  initial_rows = len(work)

  # 1. Normalize column names
  new_cols = []
  seen: dict[str, int] = {}
  for col in work.columns:
    c = re.sub(r"[^a-zA-Z0-9]+", "_", str(col).strip().lower()).strip("_")
    c = c or "column"
    if c in seen:
      seen[c] += 1
      c = f"{c}_{seen[c]}"
    else:
      seen[c] = 0
    new_cols.append(c)
  work.columns = new_cols
  logs.append("Standardized column names to snake_case.")

  # 2. Drop completely empty rows/columns
  work = work.dropna(how="all").dropna(axis=1, how="all")

  # 3. Clean string columns & normalize common null tokens
  null_tokens = {"", "na", "n/a", "null", "none", "nan", "-"}
  for col in work.select_dtypes(include=["object", "string"]).columns:
    work[col] = work[col].apply(
        lambda v: (
            np.nan
            if (pd.isna(v) or str(v).strip().lower() in null_tokens)
            else re.sub(r"\s+", " ", str(v).strip())
        )
    )
  logs.append("Trimmed whitespace and standardized null placeholders.")

  # 4. Attempt numeric & datetime conversion on object columns where appropriate
  for col in work.select_dtypes(include=["object", "string"]).columns:
    non_null = work[col].dropna()
    if non_null.empty:
      continue
    numeric_candidate = pd.to_numeric(
        non_null.astype(str).str.replace(r"[₹$€£,\s]", "", regex=True),
        errors="coerce",
    )
    if numeric_candidate.notna().mean() >= 0.8:
      work[col] = pd.to_numeric(
          work[col].astype(str).str.replace(r"[₹$€£,\s]", "", regex=True),
          errors="coerce",
      )
      logs.append(f"Converted '{col}' to numeric.")
      continue

    dt_candidate = pd.to_datetime(non_null, errors="coerce")
    if dt_candidate.notna().mean() >= 0.8:
      work[col] = pd.to_datetime(work[col], errors="coerce")
      logs.append(f"Converted '{col}' to datetime.")

  # 5. Remove duplicate rows
  before_dedup = len(work)
  work = work.drop_duplicates()
  removed_dups = before_dedup - len(work)
  if removed_dups > 0:
    logs.append(f"Removed {removed_dups} duplicate row(s).")

  # 6. Impute missing values
  for col in work.columns:
    null_count = int(work[col].isna().sum())
    if null_count == 0:
      continue
    if pd.api.types.is_numeric_dtype(work[col]):
      median_val = work[col].median()
      work[col] = work[col].fillna(median_val)
      logs.append(
          f"Filled {null_count} missing value(s) in '{col}' with median"
          f" ({median_val})."
      )
    elif pd.api.types.is_datetime64_any_dtype(work[col]):
      work[col] = work[col].ffill().bfill()
      logs.append(
          f"Forward/backward-filled {null_count} missing date(s) in '{col}'."
      )
    else:
      mode_vals = work[col].mode(dropna=True)
      fill_val = mode_vals.iloc[0] if not mode_vals.empty else "Unknown"
      work[col] = work[col].fillna(fill_val)
      logs.append(
          f"Filled {null_count} missing value(s) in '{col}' with '{fill_val}'."
      )

  logs.append(
      f"Cleaning complete: {initial_rows} -> {len(work)} rows across"
      f" {len(work.columns)} columns."
  )
  return {
      "cleaned_df": work,
      "cleaning_log": logs,
  }


def generate_insights_and_graphs_node(
    state: CleaningAgentState,
) -> dict[str, Any]:
  """Compute summary stats, generate insight charts, and ask Gemini for a summary."""
  raw_df = state.get("raw_df")
  cleaned_df = state.get("cleaned_df")
  if cleaned_df is None or cleaned_df.empty:
    return {"error": "No cleaned data available for insights."}

  stem = Path(state["file_path"]).stem
  chart_paths: list[str] = []

  raw_missing = (
      int(raw_df.isna().sum().sum()) if raw_df is not None else 0
  )  # type: ignore[union-attr]
  cleaned_missing = int(cleaned_df.isna().sum().sum())

  numeric_cols = cleaned_df.select_dtypes(include=[np.number]).columns.tolist()
  cat_cols = [
      c
      for c in cleaned_df.select_dtypes(
          include=["object", "string", "category"]
      ).columns
      if cleaned_df[c].nunique(dropna=True) <= 25
  ]

  stats_summary: dict[str, Any] = {
      "rows_before": len(raw_df) if raw_df is not None else len(cleaned_df),
      "rows_after": len(cleaned_df),
      "columns_after": len(cleaned_df.columns),
      "missing_before": raw_missing,
      "missing_after": cleaned_missing,
      "numeric_columns": numeric_cols,
      "categorical_columns": cat_cols,
      "numeric_describe": (
          cleaned_df[numeric_cols].describe().round(2).to_dict()
          if numeric_cols
          else {}
      ),
  }

  # Chart 1: Data Quality (Rows & Missing Values Before vs After)
  q_chart = OUTPUT_DIR / f"{stem}_data_quality.png"
  fig, ax = plt.subplots(figsize=(7, 4))
  metrics = ["Rows", "Missing Cells"]
  before_vals = [stats_summary["rows_before"], raw_missing]
  after_vals = [stats_summary["rows_after"], cleaned_missing]
  x = np.arange(len(metrics))
  width = 0.35
  ax.bar(x - width / 2, before_vals, width, label="Before Cleaning")
  ax.bar(x + width / 2, after_vals, width, label="After Cleaning")
  ax.set_title("Data Quality: Before vs. After Cleaning")
  ax.set_xticks(x)
  ax.set_xticklabels(metrics)
  ax.legend()
  plt.tight_layout()
  plt.savefig(q_chart, dpi=150)
  plt.close(fig)
  chart_paths.append(str(q_chart))

  # Chart 2: Top Categorical Breakdown (if available)
  if cat_cols:
    top_cat = cat_cols[0]
    counts = cleaned_df[top_cat].value_counts().head(8)
    c_chart = OUTPUT_DIR / f"{stem}_top_{top_cat}.png"
    fig, ax = plt.subplots(figsize=(8, 4.5))
    counts.sort_values().plot(kind="barh", ax=ax)
    ax.set_title(f"Top {top_cat.replace('_', ' ').title()} Counts")
    ax.set_xlabel("Count")
    plt.tight_layout()
    plt.savefig(c_chart, dpi=150)
    plt.close(fig)
    chart_paths.append(str(c_chart))

  # Chart 3: Numeric Distribution (if available)
  if numeric_cols:
    top_num = numeric_cols[0]
    n_chart = OUTPUT_DIR / f"{stem}_dist_{top_num}.png"
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.hist(cleaned_df[top_num].dropna(), bins=20, edgecolor="black")
    ax.set_title(f"Distribution of {top_num.replace('_', ' ').title()}")
    ax.set_xlabel(top_num)
    ax.set_ylabel("Frequency")
    plt.tight_layout()
    plt.savefig(n_chart, dpi=150)
    plt.close(fig)
    chart_paths.append(str(n_chart))

  # Generate concise narrative summary with Gemini
  ai_summary = ""
  if os.getenv("GOOGLE_API_KEY"):
    try:
      llm = _get_llm()
      prompt = ChatPromptTemplate.from_messages([
          (
              "system",
              "You are a concise data analyst. Summarize dataset cleaning"
              " results and key insights in 4-5 clear bullet points based only"
              " on the provided metrics.",
          ),
          (
              "human",
              "Columns: {columns}\nSummary Stats: {stats}\nCleaning Log: {logs}",
          ),
      ])
      chain = prompt | llm
      msg = chain.invoke({
          "columns": list(cleaned_df.columns),
          "stats": str(stats_summary),
          "logs": "\n".join(state.get("cleaning_log", [])),
      })
      ai_summary = (
          msg.content if isinstance(msg.content, str) else str(msg.content)
      )
    except Exception as exc:
      ai_summary = f"(Gemini summary skipped: {exc})"
  else:
    ai_summary = (
        "(Set GOOGLE_API_KEY in .env to enable Gemini AI insight summaries.)"
    )

  return {
      "insights_summary": stats_summary,
      "chart_paths": chart_paths,
      "ai_summary": ai_summary,
      "cleaning_log": [f"Generated {len(chart_paths)} insight chart(s)."],
  }


def export_cleaned_file_node(state: CleaningAgentState) -> dict[str, Any]:
  """Save the cleaned DataFrame to disk."""
  cleaned_df = state.get("cleaned_df")
  if cleaned_df is None or cleaned_df.empty:
    return {"error": "No cleaned DataFrame to export."}

  stem = Path(state["file_path"]).stem
  ext = state["file_ext"]
  if ext in {".xlsx", ".xls"}:
    out_path = OUTPUT_DIR / f"{stem}_cleaned.xlsx"
    cleaned_df.to_excel(out_path, index=False)
  else:
    out_path = OUTPUT_DIR / f"{stem}_cleaned.csv"
    cleaned_df.to_csv(out_path, index=False)

  return {
      "output_file_path": str(out_path),
      "cleaning_log": [f"Exported cleaned file to '{out_path}'."],
  }


def error_node(state: CleaningAgentState) -> dict[str, Any]:
  """Handle errors cleanly."""
  err = state.get("error") or "Unknown error during file cleaning."
  return {
      "error": err,
      "cleaning_log": [f"Workflow stopped: {err}"],
  }


# 3. Routing / Conditional Edges
def route_after_detect(
    state: CleaningAgentState,
) -> Literal["load_csv", "load_excel", "load_pdf", "error_handler"]:
  if state.get("error"):
    return "error_handler"
  ext = state["file_ext"]
  if ext == ".csv":
    return "load_csv"
  if ext in {".xlsx", ".xls"}:
    return "load_excel"
  if ext == ".pdf":
    return "load_pdf"
  return "error_handler"


def route_after_step(
    state: CleaningAgentState,
) -> Literal["continue", "error_handler"]:
  return "error_handler" if state.get("error") else "continue"


# 4. Build & Compile LangGraph
def build_cleaning_graph():
  builder = StateGraph(CleaningAgentState)

  builder.add_node("detect_file", detect_file_node)
  builder.add_node("load_csv", load_csv_node)
  builder.add_node("load_excel", load_excel_node)
  builder.add_node("load_pdf", load_pdf_node)
  builder.add_node("clean_data", clean_data_node)
  builder.add_node("generate_insights", generate_insights_and_graphs_node)
  builder.add_node("export_file", export_cleaned_file_node)
  builder.add_node("error_handler", error_node)

  builder.add_edge(START, "detect_file")
  builder.add_conditional_edges(
      "detect_file",
      route_after_detect,
      {
          "load_csv": "load_csv",
          "load_excel": "load_excel",
          "load_pdf": "load_pdf",
          "error_handler": "error_handler",
      },
  )

  for loader_name in ("load_csv", "load_excel", "load_pdf"):
    builder.add_conditional_edges(
        loader_name,
        route_after_step,
        {"continue": "clean_data", "error_handler": "error_handler"},
    )

  builder.add_conditional_edges(
      "clean_data",
      route_after_step,
      {"continue": "generate_insights", "error_handler": "error_handler"},
  )
  builder.add_conditional_edges(
      "generate_insights",
      route_after_step,
      {"continue": "export_file", "error_handler": "error_handler"},
  )
  builder.add_conditional_edges(
      "export_file",
      route_after_step,
      {"continue": END, "error_handler": "error_handler"},
  )
  builder.add_edge("error_handler", END)

  return builder.compile()


cleaning_agent = build_cleaning_graph()


def run_file_cleaning_agent(file_path: str) -> CleaningAgentState:
  initial_state: CleaningAgentState = {
      "file_path": file_path,
      "file_ext": "",
      "raw_df": None,
      "cleaned_df": None,
      "cleaning_log": [],
      "insights_summary": {},
      "ai_summary": "",
      "chart_paths": [],
      "output_file_path": "",
      "error": None,
  }
  return cleaning_agent.invoke(initial_state)


if __name__ == "__main__":
  sample = input("Enter path to CSV, Excel, or PDF file: ").strip().strip('"')
  result = run_file_cleaning_agent(sample)
  if result.get("error"):
    print("Error:", result["error"])
  else:
    print("\n--- Cleaning Log ---")
    for item in result["cleaning_log"]:
      print("•", item)
    print("\n--- AI Insights ---")
    print(result["ai_summary"])
    print("\nCleaned file:", result["output_file_path"])
    print("Charts:", result["chart_paths"])
         
