"""
reaudit_and_recover.py - Recover Skipped PHP Files, Re-Audit Disagreements & Sync Excel
XDD Research - Stage 3/4 Ground-Truth Calibration (v3.4.1)
"""

import argparse
import gzip
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

if os.name == "nt":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = SCRIPT_DIR / "output_merged_85"
PROJECTS_ROOT = SCRIPT_DIR / "projects_merged_85"

FEATURES_PATH = DATA_DIR / "ck_features.csv"
LABELS_PATH = DATA_DIR / "ck_labels.csv"
AUDIT_PATH = DATA_DIR / "ck_audit_all.csv"
CACHE_PATH = DATA_DIR / "expert_rationales_v3_cache.jsonl"
REAUDIT_CACHE_PATH = DATA_DIR / "reaudit_v34_cache.jsonl"
XLSX_PATH = DATA_DIR / "gold_expert_audit_workbook.xlsx"
KEYS_FILE_PATH = SCRIPT_DIR / "gemini_keys.txt"

JOIN_KEYS = ["Project", "Class", "CommitSHA", "Split"]
PHPMD_RULE_COLS = [
    "CouplingBetweenObjects",
    "ExcessiveClassComplexity",
    "ExcessiveClassLength",
    "ExcessivePublicCount",
    "TooManyFields",
    "TooManyMethods",
]

# Ordered with verified working strong models first (9 keys x 20 RPD each = 360 calls)
STRONG_MODELS = [
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-2.5-flash",
    "gemma-3-27b-it",
    "gemini-2.5-pro",
]

CALIBRATED_EXPERT_PROMPT = """You are a senior PHP software architect performing calibrated God Class ground-truth auditing following Riel (1996) and Fowler (1999).

STRICT ANTI-CIRCULARITY RULE:
Judge ONLY from the PHP source code's architectural responsibilities, state cohesion, and coupling behavior. Never estimate line counts or static metric thresholds.

BALANCED CLASSIFICATION CRITERIA (Avoid both false positives AND false negatives):
Assign Label = 1 (God Class) when a class violates the Single Responsibility Principle across distinct functional or architectural concerns, including:
- Multi-Concern Controllers/Handlers: A controller or handler that goes beyond thin HTTP request/response routing by embedding complex SQL/query construction, multi-entity business workflows, file/media processing, email/notification dispatch, or HTML/report generation.
- Bloated Models/Entities (ActiveRecord God Models): A model that mixes persistence/relations with heavy domain workflows, billing/tax calculations, external API calls, permission engines, or UI formatting.
- Kitchen-Sink Services/Managers/Helpers: A class coordinating 3 or more distinct, loosely related domain tasks or operating on disjoint groups of instance properties ("property islands").
- Legacy Procedural-in-OOP Wrappers: Classes acting as central command hubs with deep conditional branching and heavy Feature Envy into external subsystems.

Assign Label = 0 (Non-God Class) ONLY when the class has a single, cohesive architectural focus:
- Thin CRUD/Resource Controllers that validate input and delegate business/persistence logic to services/models.
- Cohesive Repositories/Query Builders dedicated strictly to querying one aggregate/entity.
- Single-Protocol Drivers/Adapters (e.g., PostgreSQL driver, Redis cache adapter, Stripe gateway) implementing one cohesive interface.
- Cohesive Parsers, Compilers, Schema definitions, or Test Suites focused on one unified task.

Return ONLY valid JSON:
{
  "class_type": "Controller" | "Service" | "Repository" | "Model" | "Driver" | "Command" | "Helper" | "Entity" | "Other",
  "identified_responsibilities": ["concern 1", "concern 2"],
  "property_cohesion_analysis": "1 sentence on whether properties form one cohesive state or disjoint islands",
  "delegation_assessment": "1 sentence on delegation vs behavioral centralization",
  "label": 1 or 0,
  "confidence": "High" | "Medium" | "Low",
  "reviewer_notes": "Concise 8-15 word architectural justification"
}"""


def http_json_request(url: str, payload: dict | None, headers: dict, method: str = "POST", timeout: int = 90) -> str:
    data_bytes = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data_bytes, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw_bytes = resp.read()
        if resp.headers.get("Content-Encoding", "").lower() == "gzip":
            raw_bytes = gzip.decompress(raw_bytes)
        return raw_bytes.decode("utf-8", errors="replace").strip()


def extract_json_object(raw_text: str) -> dict:
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_text.strip())
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end > start:
            return json.loads(cleaned[start : end + 1])
        raise


def load_gemini_keys() -> list[str]:
    raw_chunks = [
        os.environ.get("GEMINI_API_KEY", "").strip(),
        os.environ.get("GEMINI_API_KEYS", "").strip(),
    ]
    if KEYS_FILE_PATH.exists():
        for line in KEYS_FILE_PATH.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.split("#", 1)[0].strip()
            if line:
                raw_chunks.append(line)

    keys: list[str] = []
    for chunk in raw_chunks:
        for token in re.split(r"[,;\s]+", chunk):
            k = token.strip().strip('"').strip("'")
            if k and k not in keys and not k.startswith(("github_pat_", "ghp_")):
                keys.append(k)
    return keys


class StrongModelAuditor:
    def __init__(self):
        self.api_keys = load_gemini_keys()
        if not self.api_keys:
            raise RuntimeError(
                "No GEMINI_API_KEY found. Set $env:GEMINI_API_KEY='AIzaKey1,AIzaKey2,...' or create gemini_keys.txt first."
            )
        self.models = list(STRONG_MODELS)
        self.exhausted: set[tuple[int, str]] = set()
        self.key_idx = 0
        self.model_idx = 0
        self.request_delay = max(1.0, 4.2 / len(self.api_keys))
        print(f"Loaded {len(self.api_keys)} Gemini API key(s) | Primary model: {self.model}\n")

    @property
    def model(self) -> str:
        return self.models[self.model_idx]

    @property
    def active_key(self) -> str:
        return self.api_keys[self.key_idx]

    def _advance(self) -> tuple[bool, bool]:
        n = len(self.api_keys)
        cur_m = self.models[self.model_idx]
        for off in range(1, n + 1):
            nk = (self.key_idx + off) % n
            if (nk, cur_m) not in self.exhausted:
                wrapped = (nk <= self.key_idx) or (n == 1)
                self.key_idx = nk
                return True, wrapped

        for mi in range(self.model_idx + 1, len(self.models)):
            nm = self.models[mi]
            for ki in range(n):
                if (ki, nm) not in self.exhausted:
                    self.model_idx = mi
                    self.key_idx = ki
                    print(f"  [Model Switch] -> {nm} (Key #{ki + 1})")
                    return True, False
        return False, False

    def audit_class(self, fqcn: str, code: str, max_attempts: int = 30) -> dict | None:
        lines = code.splitlines()
        if len(lines) > 950:
            code = "\n".join(
                lines[:475] + ["\n// ... [MIDDLE OMITTED] ...\n"] + lines[-475:]
            )
        user_prompt = f"Target Class FQCN: {fqcn}\n\n```php\n{code}\n```"
        net_failures = 0

        for _ in range(max_attempts):
            pair = (self.key_idx, self.model)
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent?key={self.active_key}"
            if self.model.startswith("gemma"):
                payload = {
                    "contents": [{"parts": [{"text": f"{CALIBRATED_EXPERT_PROMPT}\n\n{user_prompt}"}]}],
                    "generationConfig": {"temperature": 0.1},
                }
            else:
                payload = {
                    "systemInstruction": {"parts": [{"text": CALIBRATED_EXPERT_PROMPT}]},
                    "contents": [{"parts": [{"text": user_prompt}]}],
                    "generationConfig": {
                        "temperature": 0.1,
                        "responseMimeType": "application/json",
                    },
                }

            try:
                body = http_json_request(url, payload, {"Content-Type": "application/json"})
                data = json.loads(body)
                raw_text = data["candidates"][0]["content"]["parts"][0]["text"]
                parsed = extract_json_object(raw_text)
                lbl = parse_binary_label(parsed.get("label"))
                parsed["label"] = lbl if lbl is not None else -1
                return parsed

            except urllib.error.HTTPError as e:
                err_low = e.read().decode("utf-8", errors="replace").lower()
                if e.code in (400, 404):
                    self.exhausted.add(pair)
                    ok, _ = self._advance()
                    if not ok:
                        return None
                    continue
                if e.code == 429:
                    if any(t in err_low for t in ("perday", "per_day", "daily", "requestsperday")):
                        self.exhausted.add(pair)
                        print(f"  [Daily Quota] Key #{self.key_idx + 1} reached daily cap on {self.model}; rotating...")
                    ok, wrapped = self._advance()
                    if not ok:
                        return None
                    if wrapped:
                        print(f"  [Cooldown] Sleeping 18s on {self.model}...")
                        time.sleep(18)
                    else:
                        print(f"  [Key Rotate] -> Key #{self.key_idx + 1} ({self.model})")
                    continue
                if e.code in (500, 502, 503, 504):
                    print(f"  [HTTP {e.code}] Transient server error; sleeping 5s...")
                    time.sleep(5)
                    continue
                raise

            except (urllib.error.URLError, TimeoutError, OSError) as net_err:
                net_failures += 1
                wait_sec = min(30, 5 * net_failures)
                print(f"  [Network/DNS Drop] {net_err}; retrying in {wait_sec}s ({net_failures}/8)...")
                if net_failures >= 8:
                    return None
                time.sleep(wait_sec)
                continue

            except (json.JSONDecodeError, KeyError, IndexError):
                time.sleep(1.5)
                continue

        return None


def parse_binary_label(val) -> int | None:
    if val is None:
        return None
    try:
        if pd.isna(val):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(val, bool):
        return 1 if val else 0
    s = str(val).strip().lower()
    if s in ("0", "0.0", "false"):
        return 0
    if s in ("1", "1.0", "true"):
        return 1
    return None


def sanitize_excel_val(val):
    if isinstance(val, str):
        return re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", val)
    return val


def normalize_keys(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for k in JOIN_KEYS:
        if k in df.columns:
            df[k] = df[k].astype(str).str.strip()
    if "Split" in df.columns:
        df["Split"] = df["Split"].str.lower()
    return df


def verify_php_class(content: str, fqcn: str) -> bool:
    parts = fqcn.strip("\\").split("\\")
    short_name = parts[-1]
    expected_ns = "\\".join(parts[:-1])
    if not re.search(rf"\b(?:abstract\s+|final\s+|readonly\s+)*class\s+{re.escape(short_name)}\b", content):
        return False
    if expected_ns:
        return bool(re.search(rf"\bnamespace\s+{re.escape(expected_ns)}\s*[;{{]", content))
    return True


def _search_tree_for_class(base_dir: Path, fqcn: str, short_cls: str, skip_vendor: bool) -> Path | None:
    target_file = f"{short_cls}.php"
    php_candidates: list[Path] = []
    excluded = {"node_modules", ".git"}
    if skip_vendor:
        excluded.update({"vendor", "dependencies"})

    for root, dirs, files in os.walk(base_dir):
        dirs[:] = [d for d in dirs if d.lower() not in excluded]
        if target_file in files:
            cand = Path(root) / target_file
            if verify_php_class(cand.read_text(encoding="utf-8", errors="ignore"), fqcn):
                return cand
        for fn in files:
            if fn.endswith(".php"):
                php_candidates.append(Path(root) / fn)

    cls_token = f"class {short_cls}".encode("utf-8")
    for cand in php_candidates:
        try:
            raw_bytes = cand.read_bytes()
            if cls_token in raw_bytes:
                text = raw_bytes.decode("utf-8", errors="ignore")
                if verify_php_class(text, fqcn):
                    return cand
        except OSError:
            continue
    return None


def resolve_php_file_deep(project: str, fqcn: str, hint_path: str = "") -> Path | None:
    """Multi-pass resolver: hint path -> app source tree -> vendor/dependencies fallback."""
    if hint_path and hint_path.lower() not in {"nan", "none", "<na>", ""}:
        for base in [SCRIPT_DIR, DATA_DIR, PROJECTS_ROOT / project]:
            cand = Path(hint_path) if Path(hint_path).is_absolute() else (base / hint_path)
            if cand.is_file() and verify_php_class(cand.read_text(encoding="utf-8", errors="ignore"), fqcn):
                return cand

    proj_dir = PROJECTS_ROOT / project
    if not proj_dir.is_dir():
        return None

    short_cls = fqcn.strip("\\").split("\\")[-1]
    hit = _search_tree_for_class(proj_dir, fqcn, short_cls, skip_vendor=True)
    if hit is not None:
        return hit
    return _search_tree_for_class(proj_dir, fqcn, short_cls, skip_vendor=False)


def write_workbook(wb_df: pd.DataFrame):
    wb = Workbook()
    ws = wb.active
    ws.title = "Blind_Expert_Audit"
    headers = list(wb_df.columns)
    ws.append(headers)

    hdr_fill = PatternFill("solid", fgColor="1F4E78")
    hdr_font = Font(color="FFFFFF", bold=True)
    for cell in ws[1]:
        cell.fill = hdr_fill
        cell.font = hdr_font
        cell.alignment = Alignment(horizontal="center", wrap_text=True)

    warn_fill = PatternFill("solid", fgColor="FFF2CC")
    gc_fill = PatternFill("solid", fgColor="F8CBAD")
    lbl_col = headers.index("Label") + 1
    rev_col = headers.index("Needs_Human_Review") + 1

    for r_idx, row in wb_df.iterrows():
        ws.append([sanitize_excel_val(v) for v in row.tolist()])
        if parse_binary_label(row["Label"]) == 1:
            ws.cell(row=r_idx + 2, column=lbl_col).fill = gc_fill
        if bool(row["Needs_Human_Review"]):
            ws.cell(row=r_idx + 2, column=rev_col).fill = warn_fill

    dv = DataValidation(type="list", formula1='"0,1,-1"', allow_blank=False)
    ws.add_data_validation(dv)
    col_letter = ws.cell(row=1, column=lbl_col).column_letter
    dv.add(f"{col_letter}2:{col_letter}{len(wb_df)+1}")
    ws.freeze_panes = "D2"
    wb.save(XLSX_PATH)


def sync_excel_to_csv():
    if not XLSX_PATH.exists():
        raise FileNotFoundError(f"Workbook not found: {XLSX_PATH}")
    wb_df = normalize_keys(pd.read_excel(XLSX_PATH, sheet_name="Blind_Expert_Audit"))
    feat_df = normalize_keys(pd.read_csv(FEATURES_PATH, encoding="utf-8-sig"))

    valid_rows = []
    for _, r in wb_df.iterrows():
        lbl = parse_binary_label(r.get("Label"))
        if lbl in (0, 1):
            valid_rows.append({
                "Project": r["Project"],
                "Class": r["Class"],
                "CommitSHA": r["CommitSHA"],
                "Split": r["Split"],
                "Label": lbl,
                "LabelSource": str(r.get("LabelSource", "Human-Verified")).strip() or "Human-Verified",
                "Reviewer_Notes": str(r.get("Reviewer_Notes", "")).strip(),
            })

    labels_out = pd.DataFrame(valid_rows).drop_duplicates(subset=JOIN_KEYS)
    labels_out.to_csv(LABELS_PATH, index=False, encoding="utf-8-sig")

    joined = feat_df.merge(labels_out[JOIN_KEYS + ["Label"]], on=JOIN_KEYS, how="inner")
    print(f"Synced {len(labels_out)} labels from Excel -> {LABELS_PATH}")
    print(f"Join verification: {len(joined)}/{len(labels_out)} matched ck_features.csv")
    for sp in ["train", "val", "test"]:
        sub = joined[joined["Split"] == sp]
        print(
            f"  {sp:<5} : {len(sub):>4} classes | "
            f"God Class (1) = {int((sub['Label'] == 1).sum()):>3} | "
            f"Non-God (0) = {int((sub['Label'] == 0).sum()):>3}"
        )


def apply_audit_to_row(wb_df: pd.DataFrame, idx: int, audit: dict):
    phpmd = pd.to_numeric(wb_df.at[idx, "PHPMD_Flag"], errors="coerce")
    new_lbl = parse_binary_label(audit.get("label"))
    conf = audit.get("confidence", "Medium")
    lbl_source = "LLM-Expert-HighConf" if conf == "High" else "LLM-Expert-ReviewNeeded"
    needs_rev = (new_lbl is None) or (conf != "High") or (phpmd in (0, 1) and new_lbl != int(phpmd))

    wb_df.at[idx, "Class_Type"] = audit.get("class_type", "Other")
    wb_df.at[idx, "Label"] = new_lbl if new_lbl in (0, 1) else -1
    wb_df.at[idx, "LabelSource"] = lbl_source
    wb_df.at[idx, "Confidence"] = conf
    wb_df.at[idx, "Needs_Human_Review"] = needs_rev
    wb_df.at[idx, "Responsibilities"] = " | ".join(str(x) for x in audit.get("identified_responsibilities", []))
    wb_df.at[idx, "Cohesion_Analysis"] = audit.get("property_cohesion_analysis", "")
    wb_df.at[idx, "Delegation_Analysis"] = audit.get("delegation_assessment", "")
    wb_df.at[idx, "Reviewer_Notes"] = audit.get("reviewer_notes", "")


def run_reaudit():
    if not XLSX_PATH.exists():
        raise FileNotFoundError(f"Missing workbook: {XLSX_PATH}")

    wb_df = normalize_keys(pd.read_excel(XLSX_PATH, sheet_name="Blind_Expert_Audit"))
    auditor = StrongModelAuditor()

    # Load main cache + incremental v3.4 reaudit cache
    cache: dict[str, dict] = {}
    for cpath in (CACHE_PATH, REAUDIT_CACHE_PATH):
        if cpath.exists():
            for line in cpath.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    try:
                        rec = json.loads(line)
                        cache[rec["key"]] = rec["audit"]
                    except json.JSONDecodeError:
                        pass

    reaudit_done: dict[str, dict] = {}
    if REAUDIT_CACHE_PATH.exists():
        for line in REAUDIT_CACHE_PATH.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    rec = json.loads(line)
                    reaudit_done[rec["key"]] = rec["audit"]
                except json.JSONDecodeError:
                    pass

    # Apply any previously checkpointed v3.4 audits immediately
    for idx, r in wb_df.iterrows():
        ck = f"{r['Project']}::{r['CommitSHA']}::{r['Class']}"
        if ck in reaudit_done and str(r.get("LabelSource", "")).strip() != "Human-Verified":
            apply_audit_to_row(wb_df, idx, reaudit_done[ck])

    targets = []
    for idx, r in wb_df.iterrows():
        src = str(r.get("LabelSource", "")).strip()
        if src == "Human-Verified":
            continue
        ck = f"{r['Project']}::{r['CommitSHA']}::{r['Class']}"
        if ck in reaudit_done:
            continue
        lbl = parse_binary_label(r.get("Label"))
        phpmd = pd.to_numeric(r.get("PHPMD_Flag"), errors="coerce")
        resp_count = len([x for x in str(r.get("Responsibilities", "")).split("|") if x.strip()])
        if lbl is None or (lbl == 0 and (phpmd == 1 or resp_count >= 3)):
            targets.append(idx)

    print(
        f"Already checkpointed: {len(reaudit_done)} | "
        f"Remaining high-yield targets: {len(targets)}\n"
    )

    recovered_files = 0
    flipped_to_god = 0

    try:
        with open(REAUDIT_CACHE_PATH, "a", encoding="utf-8") as rcf:
            for step, idx in enumerate(targets, start=1):
                r = wb_df.loc[idx]
                repo = r["Project"]
                fqcn = r["Class"]
                sha = r["CommitSHA"]
                split = r["Split"]
                cache_key = f"{repo}::{sha}::{fqcn}"

                resolved = resolve_php_file_deep(repo, fqcn)
                if resolved is None:
                    print(f"[{step}/{len(targets)}] Still unresolvable in repo: {repo} -> {fqcn}")
                    continue

                if parse_binary_label(r.get("Label")) is None:
                    recovered_files += 1

                code = resolved.read_text(encoding="utf-8", errors="ignore")
                print(
                    f"[{step}/{len(targets)}] (Key #{auditor.key_idx+1} | {auditor.model}) "
                    f"{split.upper()} | {repo} -> {fqcn}"
                )
                audit = auditor.audit_class(fqcn, code)
                if audit is None:
                    print("\n[Paused] Quota or network limit reached. Saving all checkpointed progress...")
                    break

                time.sleep(auditor.request_delay)
                cache[cache_key] = audit
                reaudit_done[cache_key] = audit
                rcf.write(json.dumps({"key": cache_key, "audit": audit}, ensure_ascii=False) + "\n")
                rcf.flush()

                apply_audit_to_row(wb_df, idx, audit)
                if parse_binary_label(audit.get("label")) == 1:
                    flipped_to_god += 1
                    print(f"   -> IDENTIFIED GOD CLASS (1): {audit.get('reviewer_notes', '')}")

                if step % 25 == 0:
                    write_workbook(wb_df)
                    print(f"  [Checkpoint] Auto-saved {XLSX_PATH.name} at step {step}/{len(targets)}")

    finally:
        with open(CACHE_PATH, "w", encoding="utf-8") as cf:
            for k, aud in cache.items():
                cf.write(json.dumps({"key": k, "audit": aud}, ensure_ascii=False) + "\n")
        write_workbook(wb_df)
        print(
            f"\nRecovered {recovered_files} skipped files | "
            f"Identified {flipped_to_god} God Classes in this session."
        )
        sync_excel_to_csv()


def main():
    parser = argparse.ArgumentParser(description="Recover skipped files, re-audit disagreements, or sync Excel edits")
    parser.add_argument("--sync-excel", action="store_true", help="Sync manual edits from gold_expert_audit_workbook.xlsx to ck_labels.csv")
    args = parser.parse_args()

    if args.sync_excel:
        sync_excel_to_csv()
    else:
        run_reaudit()


if __name__ == "__main__":
    main()