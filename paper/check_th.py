"""Check that a Thai section template keeps exactly the Jinja logic of its English source.

python paper/check_th.py results      (compares sections/results.html.j2 with sections_th/results.html.j2)
python paper/check_th.py              (all sections)

String literals inside Jinja blocks may be translated (keys are then checked by rendering), `human` may become `human_th` and the tables macro file may be
`tables_th.html.j2`; everything else inside {{ ... }} and {% ... %} must be identical and in the same order.
"""
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SECTIONS = ["abstract", "intro", "methods", "results", "discussion"]
BLOCK = re.compile(r"\{\{.*?\}\}|\{%-?.*?-?%\}", re.S)
STRING = re.compile(r'"(?:[^"\\]|\\.)*"|\'(?:[^\'\\]|\\.)*\'')


def normalise(block):
    b = block.replace("human_th", "human").replace("tables_th.html.j2", "tables.html.j2")
    b = STRING.sub("''", b)  # literals may be translated; wrong keys are caught when rendering (StrictUndefined)
    return re.sub(r"\s+", " ", b).strip()


def check(name):
    en = BLOCK.findall((HERE / "sections" / f"{name}.html.j2").read_text(encoding="utf-8"))
    th = BLOCK.findall((HERE / "sections_th" / f"{name}.html.j2").read_text(encoding="utf-8"))
    a, b = [normalise(x) for x in en], [normalise(x) for x in th]
    if a == b:
        print(f"{name}: OK ({len(a)} Jinja blocks)")
        return True
    print(f"{name}: MISMATCH ({len(a)} English vs {len(b)} Thai blocks)")
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            print(f"  first difference at block {i}:\n    EN: {x[:200]}\n    TH: {y[:200]}")
            break
    else:
        print("  one file has extra blocks at the end")
    return False


if __name__ == "__main__":
    names = sys.argv[1:] or SECTIONS
    ok = all([check(n) for n in names])
    sys.exit(0 if ok else 1)
