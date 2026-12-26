import io
import os
from contextlib import redirect_stdout

import pandas as pd
import requests


class ETLTools:
    def __init__(self):
        pass

    def extract_load(self, url: str, output_folder: str, format: str) -> str:
        """Extract JSON data from an API endpoint and save it as CSV, JSON, or Parquet."""
        project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        target_dir = os.path.join(project_root, output_folder)

        try:
            response = requests.get(url, timeout=30)
            response.raise_for_status()
            data = response.json()

            fmt = format.lower().strip()
            filename = os.path.join(target_dir, f"extracted_data.{fmt}")
            os.makedirs(target_dir, exist_ok=True)

            if isinstance(data, dict) and "results" in data:
                df = pd.json_normalize(data["results"])
            elif isinstance(data, list):
                df = pd.json_normalize(data)
            else:
                df = pd.json_normalize(data)

            if fmt == "csv":
                df.to_csv(filename, index=False)
            elif fmt == "json":
                df.to_json(filename, orient="records", lines=True)
            elif fmt == "parquet":
                df.to_parquet(filename, index=False)
            else:
                return f"Unsupported format: {format}"

            return f"Data successfully extracted ({len(df)} rows) and saved to {filename}"
        except requests.exceptions.RequestException as e:
            return f"Failed to extract data: {e}"

    def transform_load_context(self, file_path: str) -> str:
        """Read the top 3 rows of a CSV, JSON, or Parquet file for LLM context."""
        file_extension = os.path.splitext(file_path)[1].lower()
        if file_extension == ".csv":
            df = pd.read_csv(file_path)
        elif file_extension == ".json":
            df = pd.read_json(file_path, lines=True)
        elif file_extension == ".parquet":
            df = pd.read_parquet(file_path)
        else:
            return f"Unsupported file format: {file_extension}"

        return str(df.head(3))

    def execute_code(self, code: str) -> str:
        """Execute generated Pandas transformation code and capture stdout."""
        buf = io.StringIO()
        namespace = {"pd": pd, "os": os}
        try:
            with redirect_stdout(buf):
                exec(code, namespace)
            stdout_val = buf.getvalue().strip()
            return f"Code executed successfully. {stdout_val}".strip()
        except Exception as e:
            return f"Failed to execute code: {e}"
