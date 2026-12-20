"""Make folders that the next steps of a replay write into but do not make themselves.

    python replay/make_folders.py data/edR [data/<other>...]

Each path must be relative and stay under the working folder. Existing folders are left as they are.

Step of the figure replay (figures/README.md).
Fig. 3: writes the data tables that the panel scripts draw.
Fig. 4: writes the data tables that the panel scripts draw.
Fig. 6: writes the data tables that the panel scripts draw.
Extended Data Fig. 6: writes the data tables that the panel scripts draw.
Extended Data Fig. 7: writes the data tables that the panel scripts draw.
"""
import os
import sys

if len(sys.argv) < 2:
    sys.exit(__doc__)
root = os.path.realpath(os.getcwd())
for rel in sys.argv[1:]:
    path = os.path.realpath(os.path.join(root, rel))
    if os.path.isabs(rel) or os.path.commonpath([root, path]) != root:
        sys.exit(f"{rel}: not a relative path under the working folder")
    if os.path.exists(path) and not os.path.isdir(path):
        sys.exit(f"{rel}: exists and is not a folder")
    os.makedirs(path, exist_ok=True)
    print(f"folder {rel}")
