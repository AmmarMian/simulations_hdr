"""Collect the accuracies of ablation.sh into one table (data.dat).

Reads <dir>/**/<METHOD>_<CONDITION>/log.txt, where the last line of each log
holds "acc=... mIoU=...", and writes one row per condition with the SCM and
RMT values side by side (nan when a method was not run in that condition).
    python collect_ablation.py <dir> > data.dat
"""
import re
import sys
from pathlib import Path

rows = {}
for log in sorted(Path(sys.argv[1]).rglob("log.txt")):
    method, cond = log.parent.name.split("_", 1)
    m = re.findall(r"acc=([\d.]+)\s+mIoU=([\d.]+)", log.read_text())
    if m:
        rows.setdefault(cond, {})[method] = m[-1]
print("condition\tcentred\tscm_acc\tscm_miou\trmt_acc\trmt_miou")
for cond in sorted(rows):
    r = rows[cond]
    scm = r.get("SCM", ("nan", "nan"))
    rmt = r.get("RMT", ("nan", "nan"))
    centred = int("centred" in cond)
    print(f"{cond}\t{centred}\t{scm[0]}\t{scm[1]}\t{rmt[0]}\t{rmt[1]}")
