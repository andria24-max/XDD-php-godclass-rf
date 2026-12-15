@'
"""
expert_rationalized_labeler.py - Blinded Expert-Rationalized Ground-Truth Labeler
Supports:
  1. Google Gemini REST API (GEMINI_API_KEY from a personal @gmail.com AI Studio account)
  2. Local Ollama (http://localhost:11434, auto-detected)
  3. OpenAI-compatible APIs (GROQ_API_KEY / OPENROUTER_API_KEY)
  4. Offline Batch Export/Import (--export-prompts / --import-json)
XDD Research - Stage 3/4: Anti-Circularity & Anti-Leakage Dataset Annotation (v3.3.2)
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
    "gemini-2.5-flash",
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-2.0-flash",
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


class MultiBackendAuditor:
    def __init__(self):
        self.gemini_key = os.environ.get("GEMINI_API_KEY", "").strip()
        self.groq_key = os.environ.get("GROQ_API_KEY", "").strip()
        self.openrouter_key = os.environ.get("OPENROUTER_API_KEY", "").strip()

        self.backend = ""
        self.model = ""
        self.endpoint = ""
        self.api_key = ""
        self.gemini_models: list[str] = []
        self.gemini_idx = 0
        self.request_delay = 1.0

        if self.gemini_key:
            self._init_gemini()
        elif self._try_init_ollama():
            pass
        elif self.groq_key:
            self._init_openai_compat(
                "groq",
                "https://api.groq.com/openai/v1/chat/completions",
                "llama-3.3-70b-versatile",
                self.groq_key,
                delay=2.2,
            )
        elif self.openrouter_key:
            self._init_openai_compat(
                "openrouter",
                "https://openrouter.ai/api/v1/chat/completions",
                "google/gemini-2.5-flash",
                self.openrouter_key,
                delay=1.0,
            )
        else:
            raise RuntimeError(
                "No valid API key found.\n"
                "Create a free personal @gmail.com API key at https://aistudio.google.com/apikey, then run:\n"
                "  $env:GEMINI_API_KEY='AIzaSy...'\n"
                "  py expert_rationalized_labeler.py"
            )

    def _discover_gemini_models(self) -> list[str]:
        discovered: list[str] = []
        try:
            list_url = f"https://generativelanguage.googleapis.com/v1beta/models?key={self.gemini_key}"
            body = http_json_request(list_url, None, {}, method="GET", timeout=30)
            data = json.loads(body)
            for m in data.get("models", []):
                methods = m.get("supportedGenerationMethods", [])
                name = m.get("name", "").replace("models/", "")
                if "generateContent" in methods and "flash" in name.lower():
                    discovered.append(name)
        except Exception:
            pass

        merged: list[str] = []
        for m in GEMINI_CANDIDATE_MODELS + discovered:
            if m and m not in merged:
                merged.append(m)
        return merged

    def _init_gemini(self):
        if self.gemini_key.startswith("github_pat_") or self.gemini_key.startswith("ghp_"):
            raise RuntimeError(
                "GEMINI_API_KEY contains a GitHub token. "
                "Paste a Google AI Studio key starting with 'AIza...' from a personal @gmail.com account."
            )
        print("Testing Google Gemini REST API...")
        candidates = self._discover_gemini_models()
        last_err = ""
        for idx, model in enumerate(candidates):
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={self.gemini_key}"
            try:
                body = http_json_request(
                    url,
                    {"contents": [{"parts": [{"text": "Reply with OK"}]}]},
                    {"Content-Type": "application/json"},
                )
                data = json.loads(body)
                if "candidates" in data:
                    self.backend = "gemini"
                    self.gemini_models = candidates
                    self.gemini_idx = idx
                    self.model = model
                    self.request_delay = 4.2
                    print(f"Connected to Google Gemini REST API | model={self.model}\n")
                    return
                last_err = body[:250]
            except urllib.error.HTTPError as e:
                err_body = e.read().decode("utf-8", errors="replace")
                last_err = f"HTTP {e.code} ({model}): {err_body[:250]}"
            except Exception as e:
                last_err = f"{model}: {e}"
        raise RuntimeError(f"Gemini API preflight failed:\n  {last_err}")

    def _try_init_ollama(self) -> bool:
        try:
            body = http_json_request("http://localhost:11434/api/tags", None, {}, method="GET", timeout=2)
            data = json.loads(body)
            models = [m["name"] for m in data.get("models", [])]
            if models:
                self.backend = "ollama"
                self.endpoint = "http://localhost:11434/api/chat"
                self.model = models[0]
                self.request_delay = 0.1
                print(f"Auto-detected local Ollama | model={self.model}\n")
                return True
        except Exception:
            pass
        return False

    def _init_openai_compat(self, name: str, endpoint: str, model: str, api_key: str, delay: float = 1.0):
        body = http_json_request(
            endpoint,
            {"model": model, "messages": [{"role": "user", "content": "Reply with OK"}], "max_tokens": 5},
            {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        )
        data = json.loads(body)
        if "choices" not in data:
            raise RuntimeError(f"{name} preflight unexpected response: {body[:250]}")
        self.backend = name
        self.endpoint = endpoint
        self.model = model
        self.api_key = api_key
        self.request_delay = delay
        print(f"Connected to {name} | model={self.model}\n")

    def rationalize(self, fqcn: str, code: str, max_retries: int = 5) -> dict:
        lines = code.splitlines()
        if len(lines) > 950:
            code = "\n".join(
                lines[:475]
                + ["\n// ... [MIDDLE SECTION OMITTED FOR CONTEXT LIMIT] ...\n"]
                + lines[-475:]
            )

        user_prompt = f"Target Class FQCN: {fqcn}\n\n```php\n{code}\n```"

        for attempt in range(max_retries):
            try:
                if self.backend == "gemini":
                    url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent?key={self.gemini_key}"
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

                elif self.backend == "ollama":
                    payload = {
                        "model": self.model,
                        "messages": [
                            {"role": "system", "content": EXPERT_SYSTEM_PROMPT},
                            {"role": "user", "content": user_prompt},
                        ],
                        "format": "json",
                        "stream": False,
                        "options": {"temperature": 0.1},
                    }
                    body = http_json_request(self.endpoint, payload, {"Content-Type": "application/json"}, timeout=180)
                    data = json.loads(body)
                    raw_text = data["message"]["content"]

                else:
                    payload = {
                        "model": self.model,
                        "messages": [
                            {"role": "system", "content": EXPERT_SYSTEM_PROMPT},
                            {"role": "user", "content": user_prompt},
                        ],
                        "response_format": {"type": "json_object"},
                        "temperature": 0.1,
                    }
                    body = http_json_request(
                        self.endpoint,
                        payload,
                        {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
                    )
                    data = json.loads(body)
                    raw_text = data["choices"][0]["message"]["content"]

                parsed = extract_json_object(raw_text)
                lbl = parse_binary_label(parsed.get("label"))
                parsed["label"] = lbl if lbl is not None else -1
                return parsed

            except urllib.error.HTTPError as http_err:
                err_body = http_err.read().decode("utf-8", errors="replace").strip()
                if http_err.code == 429:
                    if (
                        self.backend == "gemini"
                        and ("per_day" in err_body.lower() or "daily" in err_body.lower())
                        and self.gemini_idx + 1 < len(self.gemini_models)
                    ):
                        self.gemini_idx += 1
                        self.model = self.gemini_models[self.gemini_idx]
                        print(f"  [Model Fallback] Daily quota hit; switching to {self.model}")
                        continue
                    wait_sec = min(65, 12 * (attempt + 1))
                    print(f"  [HTTP 429] Rate limit on {self.model}; sleeping {wait_sec}s ({attempt+1}/{max_retries})...")
                    time.sleep(wait_sec)
                    continue
                if http_err.code in (500, 502, 503, 504):
                    wait_sec = min(30, 5 * (attempt + 1))
                    print(f"  [HTTP {http_err.code}] Transient server error; sleeping {wait_sec}s...")
                    time.sleep(wait_sec)
                    continue
                raise RuntimeError(f"HTTP {http_err.code} on {fqcn}: {err_body[:400]}") from http_err

            except (json.JSONDecodeError, KeyError, IndexError) as parse_err:
                if attempt + 1 < max_retries:
                    time.sleep(2)
                    continue
                raise RuntimeError(f"JSON parse error on {fqcn}: {parse_err}") from parse_err

        raise RuntimeError(f"Exceeded max retries on {fqcn}. Re-run to resume from cache.")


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


def main():
    parser = argparse.ArgumentParser(description="Blinded Expert-Rationalized Labeler (v3.3.2)")
    parser.add_argument("--export-prompts", action="store_true", help="Export uncached items into batch prompt files")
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

    auditor = None if args.export_prompts else MultiBackendAuditor()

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

    if args.export_prompts:
        BATCH_EXPORT_DIR.mkdir(parents=True, exist_ok=True)
        pending = []
        for split, paths in queues_by_split.items():
            qdf = normalize_keys(pd.read_csv(paths[0], encoding="utf-8-sig"))
            file_col = next((c for c in qdf.columns if c.lower() in {"file", "filepath", "file_path", "path"}), None)
            for _, row in qdf.iterrows():
                canon = canonical_lookup.get((row["Project"], row["Class"], split)) or canonical_lookup.get(
                    (row["Project"], row["Class"].lstrip("\\"), split)
                )
                repo, fqcn, sha, _ = canon if canon else (row["Project"], row["Class"], str(row.get("CommitSHA", "")), split)
                if (repo, fqcn, split) in existing_manual or (repo, fqcn.lstrip("\\"), split) in existing_manual:
                    continue
                cache_key = f"{repo}::{sha}::{fqcn}"
                if cache_key in cache:
                    continue
                fhint = str(row[file_col]).strip() if file_col and pd.notna(row[file_col]) else ""
                resolved = resolve_php_file(repo, fqcn, fhint)
                if resolved:
                    code_lines = resolved.read_text(encoding="utf-8", errors="ignore").splitlines()
                    if len(code_lines) > 600:
                        code_lines = code_lines[:300] + ["// ... [MIDDLE OMITTED] ..."] + code_lines[-300:]
                    pending.append((cache_key, fqcn, "\n".join(code_lines)))

        batch_size = 15
        for b_idx in range(0, len(pending), batch_size):
            chunk = pending[b_idx : b_idx + batch_size]
            out_md = BATCH_EXPORT_DIR / f"batch_{(b_idx // batch_size) + 1:02d}.md"
            parts = [
                EXPERT_SYSTEM_PROMPT,
                "\nReturn a JSON array where each element has `key` and the audit fields above.\n",
            ]
            for k, fqcn, code in chunk:
                parts.append(f"### KEY: `{k}` | FQCN: `{fqcn}`\n```php\n{code}\n```\n")
            out_md.write_text("\n".join(parts), encoding="utf-8")
        print(f"Exported {len(pending)} uncached classes into {BATCH_EXPORT_DIR}/ ({batch_size} per file).")
        return

    all_label_rows = []
    audit_workbook_rows = []

    with open(CACHE_PATH, "a", encoding="utf-8") as cf:
        for split, paths in queues_by_split.items():
            primary_qpath = paths[0]
            qdf = normalize_keys(pd.read_csv(primary_qpath, encoding="utf-8-sig"))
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
                else:
                    if cache_key in cache:
                        audit = cache[cache_key]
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
                            print(f"[{split.upper()} {idx+1}/{len(qdf)}] Blind architectural audit ({auditor.model}): {repo} -> {fqcn}")
                            audit = auditor.rationalize(fqcn, code)
                            time.sleep(auditor.request_delay)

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

    labels_out = pd.DataFrame(all_label_rows).drop_duplicates(subset=JOIN_KEYS)
    written_labels = safe_write_csv(labels_out, LABELS_PATH)
    print(f"\nSaved {written_labels} ({len(labels_out)} labeled classes)")

    joined_check = feat_df.merge(labels_out[JOIN_KEYS + ["Label"]], on=JOIN_KEYS, how="inner")
    print(f"Join verification against ck_features.csv : {len(joined_check)}/{len(labels_out)} matched cleanly")
    for sp in ["train", "val", "test"]:
        sub = joined_check[joined_check["Split"] == sp]
        print(f"  {sp:<5} : {len(sub):>4} classes | God Class (1) = {int((sub['Label'] == 1).sum()):>3} | Non-God (0) = {int((sub['Label'] == 0).sum()):>3}")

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


if __name__ == "__main__":
    main()
'@ | Set-Content -Path "C:\EXP004\expert_rationalized_labeler.py" -Encoding UTF8