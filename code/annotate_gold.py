import csv, os, re, subprocess
from pathlib import Path

BASE = Path(r"C:\EXP004")
OUT_DIR = BASE / "output_merged_85"
PROJ_DIR = BASE / "projects_merged_85"
QUEUES = ["gold_review_queue_train.csv", "gold_review_queue_val.csv", "gold_review_queue_test.csv"]
SKIP_DIRS = {".git", ".git_hold_v3_3", "vendor", "node_modules", "storage", "cache", "tests", "test"}

def find_class_file(project: str, fqcn: str):
    root = PROJ_DIR / project
    if not root.exists():
        return None
    short = fqcn.split("\\")[-1].lstrip("\\")
    candidates = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d.lower() not in SKIP_DIRS]
        for fn in filenames:
            if fn.endswith(".php"):
                p = Path(dirpath) / fn
                if fn[:-4].lower() == short.lower():
                    candidates.insert(0, p)
                else:
                    candidates.append(p)
    pattern = re.compile(rf"\b(?:abstract\s+|final\s+|readonly\s+)*class\s+{re.escape(short)}\b")
    for p in candidates:
        try:
            txt = p.read_text(encoding="utf-8", errors="ignore")
            if pattern.search(txt):
                return p
        except OSError:
            continue
    return candidates[0] if candidates and candidates[0].stem.lower() == short.lower() else None

def export_combined():
    combined = []
    for qname in QUEUES:
        with open(OUT_DIR / qname, "r", encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                lbl = (row.get("ManualLabel") or "").strip()
                if lbl in {"0", "1"}:
                    combined.append({
                        "Project": row["Project"],
                        "Class": row["Class"],
                        "ManualLabel": lbl,
                        "Notes": (row.get("Notes") or "").strip()
                    })
    out_file = OUT_DIR / "manual_labels_combined.csv"
    with open(out_file, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["Project", "Class", "ManualLabel", "Notes"])
        w.writeheader()
        w.writerows(combined)
    return len(combined)

for qname in QUEUES:
    qpath = OUT_DIR / qname
    with open(qpath, "r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
        fieldnames = f.fieldnames

    for idx, row in enumerate(rows):
        if (row.get("ManualLabel") or "").strip() in {"0", "1"}:
            continue
        proj, cls = row["Project"], row["Class"]
        php_file = find_class_file(proj, cls)
        print("\n" + "=" * 72)
        print(f"[{qname} | {idx + 1}/{len(rows)}] Project: {proj} | Class: {cls}")
        if php_file and php_file.exists():
            lines = php_file.read_text(encoding="utf-8", errors="ignore").splitlines()
            methods = sum(1 for l in lines if re.search(r"\bfunction\s+\w+\s*\(", l))
            props = sum(1 for l in lines if re.search(r"^\s*(?:public|protected|private)\s+(?:static\s+|readonly\s+)?(?:\??[\w\\|]+\s+)?\$\w+", l))
            print(f"File: {php_file.relative_to(BASE)} | Lines: {len(lines)} | Methods: ~{methods} | Properties: ~{props}")
            print("-" * 72)
            for ln_no, ln in enumerate(lines[:35], 1):
                print(f"{ln_no:4d}: {ln}")
            if len(lines) > 35:
                print(f"... ({len(lines) - 35} more lines; press 'o' to open in editor or 'f' to print all)")
        else:
            print("File: [Not auto-located — inspect manually in projects_merged_85]")

        while True:
            cmd = input("Label [1=GodClass, 0=Normal, o=Open file, f=Full text, s=Skip, q=Quit]: ").strip().lower()
            if cmd in {"0", "1"}:
                note = input("Optional note (Enter to skip): ").strip()
                row["ManualLabel"] = cmd
                if note:
                    row["Notes"] = note
                with open(qpath, "w", encoding="utf-8", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=fieldnames)
                    w.writeheader()
                    w.writerows(rows)
                total_done = export_combined()
                print(f"Saved ManualLabel={cmd} (Total labeled across splits: {total_done}/540)")
                break
            elif cmd == "o" and php_file and php_file.exists():
                subprocess.Popen(["code", str(php_file)], shell=True)
            elif cmd == "f" and php_file and php_file.exists():
                for ln_no, ln in enumerate(php_file.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
                    print(f"{ln_no:4d}: {ln}")
            elif cmd == "s":
                break
            elif cmd == "q":
                total_done = export_combined()
                print(f"Progress saved ({total_done}/540 labeled).")
                raise SystemExit(0)
