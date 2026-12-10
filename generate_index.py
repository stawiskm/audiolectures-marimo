import os
from collections import defaultdict

TEMPLATE_FILE = "index_template.html"
OUTPUT_FILE = "public/index.html"
ROOT_DIR = "notebooks"  # start from the current directory, please


def group_notebooks_by_folder(root_dir):
    folders = defaultdict(list)

    for dirpath, _, filenames in os.walk(root_dir):
        for filename in filenames:
            if filename.endswith(".py"):
                rel_dir = os.path.relpath(dirpath, root_dir).replace("\\", "/")
                filename_html = filename.replace(".py", ".html")

                if rel_dir == ".":
                    rel_dir = "Notebooks"

                folders[rel_dir].append((filename, filename_html))

    return dict(sorted(folders.items()))


def generate_index(template_path, output_path, grouped_files):
    if not os.path.exists(template_path):
        raise FileNotFoundError(f"Template file '{template_path}' not found.")

    with open(template_path, "r", encoding="utf-8") as f:
        template = f.read()

    html_parts = []
    for folder, files in grouped_files.items():
        html_parts.append(f"<h2>{folder}</h2>\n<ul>")
        for filename, link in sorted(files):
            html_parts.append(f'  <li><a href="{link}">{filename}</a></li>')
        html_parts.append("</ul>")

    content = template.replace("<!-- NOTEBOOK_LIST -->", "\n".join(html_parts))

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(content)

    print(
        f"✅ index.html generated with {sum(len(v) for v in grouped_files.values())} entries."
    )


if __name__ == "__main__":
    grouped = group_notebooks_by_folder(ROOT_DIR)
    if not grouped:
        print("⚠️ No .py files found.")
    generate_index(TEMPLATE_FILE, OUTPUT_FILE, grouped)
