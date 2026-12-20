"""The model's name on the page (Python side of common/display_name.R).

Scripts, data tables and values.json name the model by its identifier (NAME_ID): rows are matched with it, values are looked up
with it, random draws are seeded with tags that hold it, and gates compare it. What is printed on a page is the display name,
the environment variable CW_MODEL_NAME (default: NAME_PAPER, the name the paper prints; with the identifier as the display name
nothing here changes anything).

    disp(s)    a label as it is shown: the identifier in s replaced by the display name (for text a script writes on a
               page, and for a string it looks up among the words of a page)
    ident(s)   text read from a page with the display name set back to the identifier (to compare it with data)
Both take a string or a list or tuple of strings, and leave anything else as it is.

Step of the figure replay (figures/README.md).
"""
from __future__ import annotations

import os

NAME_ID = "Chreode"
NAME_PAPER = "scCouple"
NAME_SHOWN = os.environ.get("CW_MODEL_NAME") or NAME_PAPER


def _swap(s, old: str, new: str):
    if isinstance(s, str):
        return s.replace(old, new) if old != new else s
    if isinstance(s, (list, tuple)):
        return type(s)(_swap(x, old, new) for x in s)
    return s


def disp(s):
    return _swap(s, NAME_ID, NAME_SHOWN)


def ident(s):
    return _swap(s, NAME_SHOWN, NAME_ID)
