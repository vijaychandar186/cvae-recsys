#!/usr/bin/env bash
# sync_notebook.sh — Re-encodes src/ modules as base64 into the notebook's
# bootstrap cell so the .ipynb stays standalone and in sync with src/.
#
# Usage:
#   ./sync_notebook.sh                          # defaults to notebooks/cvae_recsys.ipynb
#   ./sync_notebook.sh path/to/notebook.ipynb   # custom path

set -euo pipefail

NOTEBOOK="${1:-notebooks/cvae_recsys.ipynb}"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

if [ ! -f "$NOTEBOOK" ]; then
  echo "ERROR: Notebook not found: $NOTEBOOK" >&2
  exit 1
fi

SRC_FILES=(
  "src/__init__.py"
  "src/cvae.py"
  "src/data.py"
  "src/debiasing.py"
  "src/training.py"
  "src/evaluation.py"
)

echo "Encoding ${#SRC_FILES[@]} source files..."

# Build the Python dict literal for _MODULES
MODULES_DICT="_MODULES = {"
for f in "${SRC_FILES[@]}"; do
  if [ ! -f "$f" ]; then
    echo "  WARN: $f not found, using empty string" >&2
    B64=""
  else
    B64=$(base64 -w0 "$f")
  fi
  MODULES_DICT="$MODULES_DICT
    \"$f\": \"$B64\","
done
MODULES_DICT="$MODULES_DICT
}"

# Build the full bootstrap cell source
BOOTSTRAP=$(cat <<'PYEOF'
import base64, os, sys, textwrap

PYEOF
)

BOOTSTRAP="$BOOTSTRAP
$MODULES_DICT
"

BOOTSTRAP="$BOOTSTRAP
$(cat <<'PYEOF'
# Write modules to disk so imports work anywhere (Colab, local, etc.)
for path, b64 in _MODULES.items():
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    content = base64.b64decode(b64).decode() if b64 else ""
    with open(path, "w") as f:
        f.write(content)

if "." not in sys.path:
    sys.path.insert(0, ".")

os.makedirs("data", exist_ok=True)
print(f"Bootstrapped {len(_MODULES)} modules from embedded source")
del _MODULES
PYEOF
)"

# Inject into notebook using Python (handles JSON escaping correctly)
PYTHON=$(command -v python3 2>/dev/null || command -v python 2>/dev/null || echo "docker run --rm -i -v $SCRIPT_DIR:/work -w /work python:3.11-slim python3")
$PYTHON -c "
import json, sys

notebook_path = '$NOTEBOOK'
bootstrap_source = sys.stdin.read()

with open(notebook_path, 'r') as f:
    nb = json.load(f)

# Find existing bootstrap cell (has '_MODULES' in source) or insert at position 1
bootstrap_idx = None
for i, cell in enumerate(nb['cells']):
    src = ''.join(cell.get('source', []))
    if '_MODULES' in src and 'base64' in src:
        bootstrap_idx = i
        break

new_cell = {
    'cell_type': 'code',
    'execution_count': None,
    'id': 'bootstrap-src',
    'metadata': {},
    'outputs': [],
    'source': [bootstrap_source],
}

if bootstrap_idx is not None:
    nb['cells'][bootstrap_idx] = new_cell
    action = 'Replaced'
else:
    # Insert after the first markdown cell (title)
    insert_at = 1
    for i, cell in enumerate(nb['cells']):
        if cell.get('cell_type') == 'markdown':
            insert_at = i + 1
            break
    nb['cells'].insert(insert_at, new_cell)
    action = 'Inserted'

# Fix ../data/ -> data/ in all code cells (standalone paths)
fixed = 0
for cell in nb['cells']:
    if cell['cell_type'] != 'code':
        continue
    src = ''.join(cell.get('source', []))
    if '../data/' in src:
        cell['source'] = [src.replace('../data/', 'data/')]
        fixed += 1

with open(notebook_path, 'w') as f:
    json.dump(nb, f, indent=1)

print(f'{action} bootstrap cell in {notebook_path}')
if fixed:
    print(f'Fixed {fixed} cells: ../data/ -> data/')
" <<< "$BOOTSTRAP"

echo "Done. Notebook is now standalone."
