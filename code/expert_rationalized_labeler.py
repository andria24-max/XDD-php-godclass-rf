"""
expert_rationalized_labeler.py - Blinded Expert-Rationalized Ground-Truth Labeler
Supports multi-key rotation across multiple Google AI Studio API keys:
  - Comma-separated keys in $env:GEMINI_API_KEY="AIza1,AIza2,AIza3,AIza4,AIza5"
  - Or one key per line in C:\EXP004\gemini_keys.txt
XDD Research - Stage 3/4: Anti-Circularity & Anti-Leakage Dataset Annotation (v3.3.4)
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
XLSX_PATH = DATA_DIR / "gold_expert_audit_workbook.xlsx"
KEYS_FILE_PATH = SCRIPT_DIR / "gemini_keys.txt"
BATCH_EXPORT_DIR = DATA_DIR / "prompt_batches"

JOIN_KEYS = ["Project", "Class", "CommitSHA", "Split"]
PHPMD_RULE_COLS = [
    "CouplingBetweenObjects",
    "ExcessiveClassComplexity",
    "ExcessiveClassLength",
    "ExcessivePublicCount",
    "TooManyFields",
    "TooManyMethods",
]

GEMINI_CANDIDATE_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-2.5-flash-lite",
    "gemini-2.5-flash",
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-2.0-flash",
    "gemma-3-27b-it",
]

EXPERT_SYSTEM_PROMPT = """You are a senior PHP software architect performing independent God Class ground-truth validation following Riel (1996) and Fowler (1999) design principles.

STRICT ANTI-CIRCULARITY RULE:
Judge ONLY from the PHP class structure, responsibilities, state cohesion, and collaboration patterns. Do NOT estimate static metric thresholds or rely on raw line/method counts alone.

Perform this 4-step architectural rationalization before assigning a label:
1. Responsibility & Layer Separation (SRP): Identify distinct responsibilities. Does the class fuse unrelated concerns across architectural layers (e.g., HTML/UI rendering + DB/option persistence + file/image manipulation + mail/event dispatch)?
2. State & Property Cohesion: Do methods partition into disjoint subsets operating on separate groups of instance properties ("property islands"), or does state serve a single cohesive abstraction?
3. Delegation vs. Behavioral Centralization (Feature Envy): Does the class hoard workflow control and reach into external collaborators' internals, or does it cleanly delegate to services/models/views?
4. PHP Framework Idiom Awareness (Assign 0 when cohesive, even if 300-700 LOC):
   - MVC Controllers scoped to a single domain resource that delegate persistence -> 0
   - Doctrine/Eloquent Repositories or Query Builders -> 0
   - Database/Cache/Queue Drivers implementing a single protocol -> 0
   - DI Service Providers, CLI Command routers, or Form/Settings schemas -> 0

Calibrated Reference Judgments from this Corpus:
- WeDevs\\ERP\\Email -> Label 1 (God Class): Fuses WordPress Admin Settings HTML UI, wp_options persistence, 20-rule regex HTML-to-plaintext conversion, DOM CSS inlining, and mail dispatch across 19 disjoint properties.
- Omeka\\File\\TempFile -> Label 1 (God Class): Fuses temp file lifecycle, HTTP/local ingest, MIME/extension sniffing, ImageMagick derivative generation, and DB metadata persistence.
- RZ\\Roadiz\\Core\\Repositories\\PrefixAwareRepository -> Label 0 (Non-God Class): Single $prefixes property; cohesive Doctrine ORM join-alias resolution and query methods.
- App\\Services\\Database\\Postgresql -> Label 0 (Non-God Class): Cohesive Strategy/Template-Method driver for PostgreSQL provisioning and privilege reconciliation; delegates shell scripts to Blade views.
- GalleryBackendController -> Label 0 (Non-God Class): Standard Yii 1.x CRUD controller for Gallery and attached Images; stateless and delegates persistence to ActiveRecord models.

Return ONLY valid JSON:
{
  "class_type": "Controller" | "Service" | "Repository" | "Model" | "Driver" | "Command" | "Helper" | "Entity" | "Other",
  "identified_responsibilities": ["concern 1", "concern 2"],
  "property_cohesion_analysis": "1 sentence on whether instance properties form one cohesive state or disjoint islands",
  "delegation_assessment": "1 sentence on delegation vs behavioral centralization",
  "label": 1 or 0,
  "confidence": "High" | "Medium" | "Low",
  "reviewer_notes": "Concise 8-15 word architectural justification"
}"""


class QuotaExhaustedError(RuntimeError):
    """Raised when all (API key, model) slots have exhausted their free-tier quotas."""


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
    raw_chunks: list[str] = []
    env_val = os.environ.get("GEMINI_API_KEY", "").strip()
    if env_val:
        raw_chunks.append(env_val)

    env_multi = os.environ.get("GEMINI_API_KEYS", "").strip()
    if env_multi:
        raw_chunks.append(env_multi)

    if KEYS_FILE_PATH.exists():
        for line in KEYS_FILE_PATH.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.split("#", 1)[0].strip()
            if line:
                raw_chunks.append(line)

    keys: list[str] = []
    for chunk in raw_chunks:
        for token in re.split(r"[,;\s]+", chunk):
            k = token.strip().strip('"').strip("'")
            if k and k not in keys:
                keys.append(k)
    return keys


class MultiKeyGeminiAuditor:
    def __init__(self):
        raw_keys = load_gemini_keys()
        if not raw_keys:
            raise RuntimeError(
                "No GEMINI_API_KEY found.\n"
                "Pass one or multiple keys separated by commas:\n"
                "  $env:GEMINI_API_KEY='AIzaKey1,AIzaKey2,AIzaKey3,AIzaKey4,AIzaKey5'\n"
                "  py expert_rationalized_labeler.py"
            )

        self.api_keys: list[str] = []
        discovered_models: list[str] = []
        blocked_tokens = ("tts", "image", "audio", "robotics", "computer-use", "embedding", "aqa", "veo", "imagen", "lyria")

        print(f"Validating {len(raw_keys)} Gemini API key(s)...")
        for idx, key in enumerate(raw_keys, start=1):
            if key.startswith("github_pat_") or key.startswith("ghp_"):
                print(f"  [Skip Key #{idx}] Looks like a GitHub token, not an AIza... Gemini key.")
                continue
            try:
                list_url = f"https://generativelanguage.googleapis.com/v1beta/models?key={key}"
                body = http_json_request(list_url, None, {}, method="GET", timeout=25)
                data = json.loads(body)
                if "models" in data:
                    self.api_keys.append(key)
                    print(f"  [OK] Key #{len(self.api_keys)} verified ({key[:10]}...{key[-4:]})")
                    for m in data["models"]:
                        methods = m.get("supportedGenerationMethods", [])
                        name = m.get("name", "").replace("models/", "")
                        low = name.lower()
                        if "generateContent" in methods and not any(tok in low for tok in blocked_tokens):
                            if ("flash" in low or "gemma-3-27b" in low) and name not in discovered_models:
                                discovered_models.append(name)
            except urllib.error.HTTPError as e:
                err_b = e.read().decode("utf-8", errors="replace").strip()
                print(f"  [Invalid Key #{idx}] HTTP {e.code}: {err_b[:160]}")
            except Exception as e:
                print(f"  [Invalid Key #{idx}] {e}")

        if not self.api_keys:
            raise RuntimeError("None of the provided GEMINI_API_KEY values passed validation.")

        self.gemini_models: list[str] = []
        for m in GEMINI_CANDIDATE_MODELS + discovered_models:
            if m and m not in self.gemini_models:
                self.gemini_models.append(m)

        self.exhausted_pairs: set[tuple[int, str]] = set()
        self.rpm_strikes: dict[tuple[int, str], int] = {}
        self.current_key_idx = 0
        self.current_model_idx = 0
        # Scale pacing safely across available keys (e.g., 5 keys -> ~0.9s delay)
        self.request_delay = max(0.85, 4.3 / len(self.api_keys))

        print(
            f"\nReady with {len(self.api_keys)} active key(s) | "
            f"Primary model: {self.model} | Pacing: {self.request_delay:.2f}s/req\n"
        )

    @property
    def model(self) -> str:
        return self.gemini_models[self.current_model_idx]

    @property
    def active_key(self) -> str:
        return self.api_keys[self.current_key_idx]

    def _advance_slot(self) -> tuple[bool, bool]:
        """
        Rotate to the next available (key_idx, model) slot.
        Prioritizes rotating across all keys on the current model before dropping to fallback models.
        Returns (found_slot, wrapped_all_keys_on_same_model).
        """
        num_keys = len(self.api_keys)
        cur_model = self.gemini_models[self.current_model_idx]

        # 1. Try remaining keys on the current model first
        for offset in range(1, num_keys + 1):
            cand_k = (self.current_key_idx + offset) % num_keys
            if (cand_k, cur_model) not in self.exhausted_pairs:
                wrapped = (cand_k <= self.current_key_idx) or (num_keys == 1)
                self.current_key_idx = cand_k
                return True, wrapped

        # 2. All keys exhausted on cur_model -> move to next model in pool
        for m_idx in range(self.current_model_idx + 1, len(self.gemini_models)):
            next_model = self.gemini_models[m_idx]
            for k_idx in range(num_keys):
                if (k_idx, next_model) not in self.exhausted_pairs:
                    self.current_model_idx = m_idx
                    self.current_key_idx = k_idx
                    print(f"  [Model Fallback] All keys exhausted on {cur_model}; switching to {next_model} (Key #{k_idx + 1})")
                    return True, False

        return False, False

    def rationalize(self, fqcn: str, code: str, max_attempts: int = 25) -> dict:
        lines = code.splitlines()
        if len(lines) > 950:
            code = "\n".join(
                lines[:475]
                + ["\n// ... [MIDDLE SECTION OMITTED FOR CONTEXT LIMIT] ...\n"]
                + lines[-475:]
            )

        user_prompt = f"Target Class FQCN: {fqcn}\n\n```php\n{code}\n```"

        for _ in range(max_attempts):
            cur_k = self.current_key_idx
            cur_m = self.model
            pair = (cur_k, cur_m)

            try:
                url = f"https://generativelanguage.googleapis.com/v1beta/models/{cur_m}:generateContent?key={self.active_key}"
                if cur_m.lower().startswith("gemma"):
                    payload = {
                        "contents": [{"parts": [{"text": f"{EXPERT_SYSTEM_PROMPT}\n\n{user_prompt}"}]}],
                        "generationConfig": {"temperature": 0.1},
                    }
                else:
                    payload = {
                        "systemInstruction": {"parts": [{"text": EXPERT_SYSTEM_PROMPT}]},
                        "contents": [{"parts": [{"text": user_prompt}]}],
                        "generationConfig": {
                            "temperature": 0.1,
                            "responseMimeType": "application/json",
                        },
                    }

                body = http_json_request(url, payload, {"Content-Type": "application/json"})
                data = json.loads(body)
                raw_text = data["candidates"][0]["content"]["parts"][0]["text"]
                parsed = extract_json_object(raw_text)
                lbl = parse_binary_label(parsed.get("label"))
                parsed["label"] = lbl if lbl is not None else -1
                # Reset transient RPM strikes on success
                self.rpm_strikes[pair] = 0
                return parsed

            except urllib.error.HTTPError as http_err:
                err_body = http_err.read().decode("utf-8", errors="replace").strip()
                err_low = err_body.lower()

                if http_err.code in (400, 404):
                    # Model not enabled on this key/tier -> mark (key, model) unavailable
                    self.exhausted_pairs.add(pair)
                    found, _ = self._advance_slot()
                    if not found:
                        raise QuotaExhaustedError(f"No remaining (key, model) slots available at {fqcn}.") from http_err
                    continue

                if http_err.code == 429:
                    is_daily = any(
                        tok in err_low for tok in ("perday", "per_day", "daily", "requestsperday")
                    )
                    if is_daily:
                        self.exhausted_pairs.add(pair)
                        print(f"  [Daily Quota] Key #{cur_k + 1} reached daily cap on {cur_m}; rotating...")
                        found, _ = self._advance_slot()
                        if not found:
                            raise QuotaExhaustedError(
                                f"All {len(self.api_keys)} keys exhausted daily quotas across all models at {fqcn}."
                            ) from http_err
                        continue

                    # Per-minute RPM limit -> rotate immediately to next key!
                    self.rpm_strikes[pair] = self.rpm_strikes.get(pair, 0) + 1
                    if self.rpm_strikes[pair] >= 4:
                        self.exhausted_pairs.add(pair)

                    found, wrapped = self._advance_slot()
                    if not found:
                        raise QuotaExhaustedError(f"All keys/models rate-limited at {fqcn}.") from http_err

                    if wrapped:
                        print(f"  [RPM Cooldown] All keys briefly throttled on {self.model}; sleeping 18s...")
                        time.sleep(18)
                    else:
                        print(f"  [Key Rotate] Key #{cur_k + 1} throttled -> switching to Key #{self.current_key_idx + 1} ({self.model})")
                    continue

                if http_err.code in (500, 502, 503, 504):
                    print(f"  [HTTP {http_err.code}] Transient server error; sleeping 5s...")
                    time.sleep(5)
                    continue

                raise RuntimeError(f"HTTP {http_err.code} on {fqcn} (Key #{cur_k + 1}): {err_body[:400]}") from http_err

            except (json.JSONDecodeError, KeyError, IndexError):
                time.sleep(1.5)
                continue

        raise QuotaExhaustedError(f"Exceeded max rotation attempts on {fqcn}. Re-run to resume from cache.")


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


def extract_row_manual_label(row: pd.Series) -> int | None:
    allowed = {"label", "manual_label", "manuallabel", "gold_label", "goldlabel", "expert_label", "expertlabel", "verdict"}
    for col in row.index:
        if col.strip().lower() in allowed:
            parsed = parse_binary_label(row[col])
            if parsed is not None:
                return parsed
    return None


def sanitize_excel_val(val):
    if isinstance(val, str):
        return re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", val)
    return val


def normalize_keys(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    rename_map = {}
    for col in df.columns:
        low = col.strip().lower()
        if low == "project" and col != "Project":
            rename_map[col] = "Project"
        elif low == "class" and col != "Class":
            rename_map[col] = "Class"
        elif low == "commitsha" and col != "CommitSHA":
            rename_map[col] = "CommitSHA"
        elif low == "split" and col != "Split":
            rename_map[col] = "Split"
        elif low == "owner" and col != "Owner":
            rename_map[col] = "Owner"
    if rename_map:
        df = df.rename(columns=rename_map)
    for k in JOIN_KEYS:
        if k in df.columns:
            df[k] = df[k].astype(str).str.strip()
    if "Split" in df.columns:
        df["Split"] = df["Split"].str.lower()
    return df


def build_phpmd_flag(audit_df: pd.DataFrame) -> pd.Series:
    god_col = pd.to_numeric(audit_df.get("PHPMD_GodClass", 0), errors="coerce").fillna(0)
    avail_rules = [c for c in PHPMD_RULE_COLS if c in audit_df.columns]
    if avail_rules:
        smell_sum = audit_df[avail_rules].apply(pd.to_numeric, errors="coerce").fillna(0).sum(axis=1)
    elif "PHPMD_SmellCount" in audit_df.columns:
        smell_sum = pd.to_numeric(audit_df["PHPMD_SmellCount"], errors="coerce").fillna(0)
    else:
        smell_sum = pd.Series(0, index=audit_df.index)
    return ((god_col >= 1) | (smell_sum >= 3)).astype(int)


def verify_php_class(content: str, fqcn: str) -> bool:
    parts = fqcn.strip("\\").split("\\")
    short_name = parts[-1]
    expected_ns = "\\".join(parts[:-1])

    if not re.search(rf"\b(?:abstract\s+|final\s+|readonly\s+)*class\s+{re.escape(short_name)}\b", content):
        return False
    if expected_ns:
        return bool(re.search(rf"\bnamespace\s+{re.escape(expected_ns)}\s*[;{{]", content))
    return True


def resolve_php_file(project: str, fqcn: str, hint_path: str = "") -> Path | None:
    if hint_path and hint_path.lower() not in {"nan", "none", "<na>", ""}:
        for base in [SCRIPT_DIR, DATA_DIR, PROJECTS_ROOT / project]:
            cand = Path(hint_path) if Path(hint_path).is_absolute() else (base / hint_path)
            if cand.is_file() and verify_php_class(cand.read_text(encoding="utf-8", errors="ignore"), fqcn):
                return cand

    proj_dir = PROJECTS_ROOT / project
    if not proj_dir.is_dir():
        return None

    short_cls = fqcn.strip("\\").split("\\")[-1]
    target_file = f"{short_cls}.php"
    for root, dirs, files in os.walk(proj_dir):
        dirs[:] = [d for d in dirs if d.lower() not in {"vendor", "dependencies", "node_modules", ".git"}]
        if target_file in files:
            cand = Path(root) / target_file
            if verify_php_class(cand.read_text(encoding="utf-8", errors="ignore"), fqcn):
                return cand
    return None


def locate_queue_files() -> dict[str, list[Path]]:
    queues: dict[str, list[Path]] = {}
    for split in ["train", "val", "test"]:
        fname = f"gold_review_queue_{split}.csv"
        found = [folder / fname for folder in [DATA_DIR, SCRIPT_DIR] if (folder / fname).exists()]
        if found:
            queues[split] = found
    if not queues:
        raise FileNotFoundError("Could not find gold_review_queue_{train,val,test}.csv in output_merged_85/ or script root.")
    return queues


def safe_write_csv(df: pd.DataFrame, target_path: Path) -> Path:
    try:
        df.to_csv(target_path, index=False, encoding="utf-8-sig")
        return target_path
    except PermissionError:
        alt_path = target_path.with_name(f"{target_path.stem}_updated{target_path.suffix}")
        df.to_csv(alt_path, index=False, encoding="utf-8-sig")
        print(f"  [WARNING] {target_path.name} is open in another program; wrote to {alt_path.name} instead.")
        return alt_path


def save_outputs(
    feat_df: pd.DataFrame,
    all_label_rows: list[dict],
    audit_workbook_rows: list[dict],
    total_queue_items: int,
):
    if all_label_rows:
        labels_out = pd.DataFrame(all_label_rows).drop_duplicates(subset=JOIN_KEYS)
        written_labels = safe_write_csv(labels_out, LABELS_PATH)
        print(f"\nSaved {written_labels} ({len(labels_out)}/{total_queue_items} classes labeled)")

        joined_check = feat_df.merge(labels_out[JOIN_KEYS + ["Label"]], on=JOIN_KEYS, how="inner")
        print(f"Join verification against ck_features.csv : {len(joined_check)}/{len(labels_out)} matched cleanly")
        for sp in ["train", "val", "test"]:
            sub = joined_check[joined_check["Split"] == sp]
            print(
                f"  {sp:<5} : {len(sub):>4} classes | "
                f"God Class (1) = {int((sub['Label'] == 1).sum()):>3} | "
                f"Non-God (0) = {int((sub['Label'] == 0).sum()):>3}"
            )
    else:
        print("\nNo valid binary labels collected yet.")

    if audit_workbook_rows:
        wb = Workbook()
        ws = wb.active
        ws.title = "Blind_Expert_Audit"
        headers = list(audit_workbook_rows[0].keys())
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

        for r_idx, rec in enumerate(audit_workbook_rows, start=2):
            ws.append([sanitize_excel_val(v) for v in rec.values()])
            if rec["Label"] == 1:
                ws.cell(row=r_idx, column=lbl_col).fill = gc_fill
            if rec["Needs_Human_Review"]:
                ws.cell(row=r_idx, column=rev_col).fill = warn_fill

        dv = DataValidation(type="list", formula1='"0,1,-1"', allow_blank=False)
        ws.add_data_validation(dv)
        col_letter = ws.cell(row=1, column=lbl_col).column_letter
        dv.add(f"{col_letter}2:{col_letter}{len(audit_workbook_rows)+1}")

        ws.freeze_panes = "D2"
        wb.save(XLSX_PATH)
        print(f"Saved Excel review workbook: {XLSX_PATH}")


def main():
    parser = argparse.ArgumentParser(description="Blinded Expert-Rationalized Labeler (v3.3.4)")
    parser.add_argument("--import-json", type=Path, help="Import JSON array of audit results into cache")
    args = parser.parse_args()

    if not FEATURES_PATH.exists():
        raise FileNotFoundError(f"Missing required features file: {FEATURES_PATH}")

    queues_by_split = locate_queue_files()
    feat_df = normalize_keys(pd.read_csv(FEATURES_PATH, encoding="utf-8-sig"))

    if args.import_json:
        imported = json.loads(args.import_json.read_text(encoding="utf-8"))
        with open(CACHE_PATH, "a", encoding="utf-8") as cf:
            for item in imported:
                key = item["key"]
                audit = item.get("audit", item)
                cf.write(json.dumps({"key": key, "audit": audit}, ensure_ascii=False) + "\n")
        print(f"Imported {len(imported)} items into {CACHE_PATH}")

    auditor = MultiKeyGeminiAuditor()

    canonical_lookup: dict[tuple[str, str, str], tuple[str, str, str, str]] = {}
    for _, r in feat_df[JOIN_KEYS].drop_duplicates().iterrows():
        p, c, sha, sp = r["Project"], r["Class"], r["CommitSHA"], r["Split"]
        canonical_lookup[(p, c, sp)] = (p, c, sha, sp)
        canonical_lookup[(p, c.lstrip("\\"), sp)] = (p, c, sha, sp)

    existing_manual: dict[tuple[str, str, str], tuple[int, str]] = {}
    if LABELS_PATH.exists():
        lbl_existing = normalize_keys(pd.read_csv(LABELS_PATH, encoding="utf-8-sig"))
        for _, r in lbl_existing.iterrows():
            parsed = extract_row_manual_label(r)
            if parsed is not None:
                p, c, sp = r.get("Project", ""), r.get("Class", ""), r.get("Split", "")
                existing_manual[(p, c, sp)] = (parsed, str(r.get("Reviewer_Notes", "Pre-existing manual label")))
                existing_manual[(p, c.lstrip("\\"), sp)] = (parsed, str(r.get("Reviewer_Notes", "Pre-existing manual label")))

    for split, paths in queues_by_split.items():
        for qfile in paths:
            q_scan = normalize_keys(pd.read_csv(qfile, encoding="utf-8-sig"))
            for _, r in q_scan.iterrows():
                parsed = extract_row_manual_label(r)
                if parsed is not None:
                    p, c = r.get("Project", ""), r.get("Class", "")
                    note = str(r.get("Reviewer_Notes", "Pre-existing manual label"))
                    existing_manual[(p, c, split)] = (parsed, note)
                    existing_manual[(p, c.lstrip("\\"), split)] = (parsed, note)

    if existing_manual:
        unique_manual_count = len({k for k in existing_manual if not k[1].startswith("\\")})
        print(f"Preserving {unique_manual_count} pre-existing human-verified labels.\n")

    phpmd_lookup: dict[tuple[str, str, str], int] = {}
    if AUDIT_PATH.exists():
        aud = normalize_keys(pd.read_csv(AUDIT_PATH, encoding="utf-8-sig"))
        aud["PHPMD_Flag"] = build_phpmd_flag(aud)
        for _, r in aud.iterrows():
            p, c, sp = r.get("Project", ""), r.get("Class", ""), r.get("Split", "")
            flag = int(r["PHPMD_Flag"])
            phpmd_lookup[(p, c, sp)] = flag
            phpmd_lookup[(p, c.lstrip("\\"), sp)] = flag

    cache: dict[str, dict] = {}
    if CACHE_PATH.exists():
        with open(CACHE_PATH, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        rec = json.loads(line)
                        cache[rec["key"]] = rec["audit"]
                    except json.JSONDecodeError:
                        continue

    all_label_rows: list[dict] = []
    audit_workbook_rows: list[dict] = []
    total_queue_items = 0
    quota_halted = False

    with open(CACHE_PATH, "a", encoding="utf-8") as cf:
        for split, paths in queues_by_split.items():
            primary_qpath = paths[0]
            qdf = normalize_keys(pd.read_csv(primary_qpath, encoding="utf-8-sig"))
            total_queue_items += len(qdf)
            if "Split" not in qdf.columns:
                qdf["Split"] = split

            file_col = next((c for c in qdf.columns if c.lower() in {"file", "filepath", "file_path", "path"}), None)
            updated_rows = []

            for idx, row in qdf.iterrows():
                raw_repo = row["Project"]
                raw_fqcn = row["Class"]
                canon = canonical_lookup.get((raw_repo, raw_fqcn, split)) or canonical_lookup.get(
                    (raw_repo, raw_fqcn.lstrip("\\"), split)
                )
                if canon is not None:
                    repo, fqcn, sha, _ = canon
                else:
                    repo = raw_repo
                    fqcn = raw_fqcn
                    sha = str(row.get("CommitSHA", "")).strip()

                fhint = str(row[file_col]).strip() if file_col and pd.notna(row[file_col]) else ""
                triple_key = (repo, fqcn, split)
                alt_triple_key = (repo, fqcn.lstrip("\\"), split)
                cache_key = f"{repo}::{sha}::{fqcn}"

                manual_hit = existing_manual.get(triple_key) or existing_manual.get(alt_triple_key)
                if manual_hit is not None:
                    final_lbl, prev_note = manual_hit
                    lbl_source = "Human-Verified"
                    audit = {
                        "class_type": row.get("Class_Type", "Manual"),
                        "identified_responsibilities": ["Pre-existing human annotation"],
                        "property_cohesion_analysis": "Verified manually by human author.",
                        "delegation_assessment": "Verified manually by human author.",
                        "label": final_lbl,
                        "confidence": "High",
                        "reviewer_notes": prev_note,
                    }
                elif cache_key in cache:
                    audit = cache[cache_key]
                    parsed_lbl = parse_binary_label(audit.get("label"))
                    final_lbl = parsed_lbl if parsed_lbl is not None else -1
                    conf = audit.get("confidence", "Medium")
                    lbl_source = "LLM-Expert-HighConf" if conf == "High" else "LLM-Expert-ReviewNeeded"
                elif quota_halted:
                    row_dict = row.to_dict()
                    row_dict["CommitSHA"] = sha
                    updated_rows.append(row_dict)
                    continue
                else:
                    resolved = resolve_php_file(repo, fqcn, fhint)
                    if resolved is None:
                        audit = {
                            "class_type": "Other",
                            "identified_responsibilities": ["FILE_OR_NAMESPACE_MISMATCH"],
                            "property_cohesion_analysis": "Skipped due to file/namespace mismatch.",
                            "delegation_assessment": "Skipped.",
                            "label": -1,
                            "confidence": "Low",
                            "reviewer_notes": "SKIPPED: File/namespace mismatch in repository",
                        }
                    else:
                        code = resolved.read_text(encoding="utf-8", errors="ignore")
                        print(
                            f"[{split.upper()} {idx+1}/{len(qdf)}] "
                            f"(Key #{auditor.current_key_idx+1} | {auditor.model}) {repo} -> {fqcn}"
                        )
                        try:
                            audit = auditor.rationalize(fqcn, code)
                            time.sleep(auditor.request_delay)
                        except QuotaExhaustedError as qe:
                            print(f"\n[Quota Paused] {qe}")
                            quota_halted = True
                            row_dict = row.to_dict()
                            row_dict["CommitSHA"] = sha
                            updated_rows.append(row_dict)
                            continue

                    cache[cache_key] = audit
                    cf.write(json.dumps({"key": cache_key, "audit": audit}, ensure_ascii=False) + "\n")
                    cf.flush()

                    parsed_lbl = parse_binary_label(audit.get("label"))
                    final_lbl = parsed_lbl if parsed_lbl is not None else -1
                    conf = audit.get("confidence", "Medium")
                    lbl_source = "LLM-Expert-HighConf" if conf == "High" else "LLM-Expert-ReviewNeeded"

                phpmd_flag = phpmd_lookup.get(triple_key, phpmd_lookup.get(alt_triple_key, -1))
                needs_review = (
                    lbl_source != "Human-Verified"
                    and (
                        final_lbl == -1
                        or audit.get("confidence") != "High"
                        or (phpmd_flag in (0, 1) and final_lbl != phpmd_flag)
                    )
                )

                row_dict = row.to_dict()
                row_dict["CommitSHA"] = sha
                row_dict["Label"] = final_lbl if final_lbl in (0, 1) else ""
                row_dict["LabelSource"] = lbl_source
                row_dict["AI_Confidence"] = audit.get("confidence", "")
                row_dict["Reviewer_Notes"] = audit.get("reviewer_notes", "")
                row_dict["Needs_Human_Review"] = needs_review
                updated_rows.append(row_dict)

                if final_lbl in (0, 1):
                    all_label_rows.append({
                        "Project": repo,
                        "Class": fqcn,
                        "CommitSHA": sha,
                        "Split": split,
                        "Label": final_lbl,
                        "LabelSource": lbl_source,
                        "Reviewer_Notes": audit.get("reviewer_notes", ""),
                    })

                audit_workbook_rows.append({
                    "Split": split,
                    "Project": repo,
                    "Class": fqcn,
                    "CommitSHA": sha,
                    "Class_Type": audit.get("class_type", "Other"),
                    "PHPMD_Flag": phpmd_flag if phpmd_flag in (0, 1) else "",
                    "Label": final_lbl,
                    "LabelSource": lbl_source,
                    "Confidence": audit.get("confidence", ""),
                    "Needs_Human_Review": needs_review,
                    "Responsibilities": " | ".join(str(x) for x in audit.get("identified_responsibilities", [])),
                    "Cohesion_Analysis": audit.get("property_cohesion_analysis", ""),
                    "Delegation_Analysis": audit.get("delegation_assessment", ""),
                    "Reviewer_Notes": audit.get("reviewer_notes", ""),
                })

            updated_df = pd.DataFrame(updated_rows)
            for qpath in paths:
                written = safe_write_csv(updated_df, qpath)
                print(f"Updated queue CSV: {written}")

    save_outputs(feat_df, all_label_rows, audit_workbook_rows, total_queue_items)


if __name__ == "__main__":
    main()