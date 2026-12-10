#!/bin/bash
# change this to the directory containing your notebooks
directory="notebooks"

# Find all Python files in the specified directory and process them
find "$directory" -type f -name "*.py" | while read -r file; do
  # Get the relative path of the file with respect to the base directory
  relative_path="${file#$directory/}"

  # Construct the output path, preserving the directory structure
  output_file="public/${relative_path%.py}.html"

  # Create the directory for the output file if it doesn't exist
  mkdir -p "$(dirname "$output_file")"

  # Export the notebook to HTML
  echo "Exporting $file to $output_file"
  uv run marimo export html-wasm "$file" -o "$output_file" --mode run
done

# Generate the main index.html that links to all notebooks
python3 generate_index.py
