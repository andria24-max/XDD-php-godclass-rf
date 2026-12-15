#!/usr/bin/env python3
"""
select_and_clone_repos.py  (v1.2)

Selects PHP repositories with the GitHub Search API according to written criteria,
clones them, checks them after cloning, pins every project to a commit SHA, and writes
a manifest for the rest of the pipeline (extraction, labeling, project-grouped splits).

WHY THIS SCRIPT EXISTS
  A god-class dataset is only as trustworthy as its projects. This script makes the
  selection explicit, reproducible and auditable:
    * stratified by application domain (quotas), so no domain dominates;
    * owner cap, so sibling repos of one organisation do not leak into each other;
    * rejects forks, mirrors, archived, inactive, tiny, generated and SDK-style repos;
    * rejects static-analysis / refactoring tools (PHPMD, PHPStan, Psalm, PHPCS, Rector),
      so the tools that produce the labels are never also the subjects (circularity);
    * post-clone gates (commits, authors, php files, class count, generated-code ratio,
      PSR-4 autoloading, unique PSR-4 root namespaces);
    * every project is pinned to a SHA (optionally frozen at a snapshot date);
    * train/val/test split is assigned per OWNER group (no owner on both sides) and
      balanced by CLASS VOLUME, not by project count.

WHAT CHANGED IN v1.2
  * refuses --shallow together with --snapshot-date (the previous combination silently
    ignored the requested snapshot);
  * refuses to resume an existing manifest created with another script/config version;
  * stores per-project source-file fingerprints and rejects strong cross-repository
    source overlap (conservative exact-file hash test);
  * validates owner-disjoint, non-empty train/val/test partitions;
  * defaults GitHub candidate discovery to recently updated repositories rather than
    selecting only the highest-starred search results;
  * reads complete PHP files for selection counts (the declaration count remains an
    approximate regex-based prefilter, not the final extracted class count).

WHAT CHANGED IN v1.1
  * defaults: --scale 0.5 (about 43 projects), --max-classes 2500, --max-size-kb 150000,
    --max-per-owner 1 (no sibling / subtree-split repos of one organisation);
  * devtool no longer searches "static-analysis" / "code-generation"; names and
    descriptions mentioning phpmd, phpstan, psalm, phpcs or rector are rejected;
  * a composer.json with a non-empty autoload.psr-4 is required (--allow-no-psr4 relaxes
    this), and a project whose PSR-4 root namespace equals, contains or is contained in
    one already accepted is rejected (duplicate_psr4_namespace);
  * migrations, stubs, views, resources and lang are excluded from the analysis scope;
  * splits are balanced by total class count; the summary reports projects and classes.

TOKEN
  Used only for API calls (higher rate limit). A fine-grained token with read-only
  access to public repositories is enough; no scopes are needed. Never put the token in
  the script, in a git remote URL, or in a chat message.
    PowerShell:  $env:GITHUB_TOKEN = "<your token>"
  Cloning uses plain https URLs without the token (public repos), so the token is never
  stored in .git/config.

TYPICAL USE (PowerShell, from the folder that holds your experiment)
  1) Look at candidates first, nothing is cloned:
       python select_and_clone_repos.py --dry-run
  2) Real run, frozen at a date so the dataset is reproducible:
       python select_and_clone_repos.py --snapshot-date 2026-12-01 --out projects_v3 --manifest-dir manifest_v3
  3) Add repos you want to force in (one "owner/repo[,domain]" per line):
       python select_and_clone_repos.py --include must_have.txt

OUTPUT (in --manifest-dir, default "manifest_v3")
  candidates.csv        every repo found by the search, with the pre-filter verdict
  projects.csv          accepted projects: SHA, domain, owner split, PSR-4 namespaces, metrics
  source_fingerprints/  exact in-scope PHP file hashes used to reject copied repositories
  rejected.csv          rejected repos and the reason
  selection_config.json all settings, versions and the config hash (for the paper)
  analysis_scope.json   directory exclusions: reuse them in PhpMetrics AND PHPMD
  selection_log.txt     log of the run

Only the Python standard library and git are required.
"""
import argparse
import csv
import datetime as dt
import hashlib
import json
import os
import random
import re
import shutil
import stat
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path

VERSION = "1.2"
API = "https://api.github.com"
SPLITS = ["train", "val", "test"]

# --------------------------------------------------------------------------------------
# EDITABLE SETTINGS
# --------------------------------------------------------------------------------------
# domain -> (quota, [GitHub topics searched]). Quotas are multiplied by --scale.
DOMAINS = {
    "framework":     (8,  ["php-framework", "framework", "mvc"]),
    "cms":           (10, ["cms", "content-management-system", "blog-engine"]),
    "ecommerce":     (8,  ["ecommerce", "e-commerce", "shopping-cart"]),
    "business_app":  (12, ["erp", "crm", "invoicing", "accounting", "helpdesk", "project-management"]),
    "community_app": (10, ["forum", "wiki", "lms", "social-network", "bulletin-board", "chat"]),
    "data_layer":    (8,  ["orm", "query-builder", "database-migrations", "dbal", "mongodb"]),
    "web_library":   (12, ["http-client", "router", "template-engine", "middleware", "validation", "queue", "cache"]),
    # No "static-analysis" / "code-generation": analysis tools must not be study subjects.
    "devtool":       (10, ["testing", "cli", "console", "debugging"]),
    "admin_tool":    (8,  ["monitoring", "network-monitoring", "server-management", "control-panel", "hosting"]),
}

# Directories ignored when counting classes. Use the SAME list in PhpMetrics and PHPMD
# (see analysis_scope.json) so both tools analyse the same files.
EXCLUDE_DIRS = {
    ".git", "vendor", "node_modules", "bower_components", "tests", "test", "spec", "specs",
    "fixtures", "fixture", "build", "dist", "cache", "storage", "docs", "doc", "examples",
    "example", "samples", "third_party", "thirdparty", "3rdparty",
    "migrations", "stubs", "views", "resources", "lang",
}

# Static-analysis / refactoring tools. In names the term must not follow a letter or digit
# (so "directory" does not match "rector"); in descriptions it must be a whole word.
ANALYSIS_TOOLS = r"phpmd|phpstan|psalm|phpcs|rector"

EXCLUDE_NAME_RE = re.compile(
    r"(sdk|api-client|bindings|dotfiles|awesome|tutorial|examples?$|demo|boilerplate|"
    r"skeleton|starter|course|cheatsheet|interview|-docs$|website)"
    r"|(?<![a-z0-9])(" + ANALYSIS_TOOLS + r")", re.I)
EXCLUDE_DESC_RE = re.compile(
    r"(\bsdk\b|api client|read-only|read only|subtree split|\bmirror\b|auto-?generated|"
    r"code generated|\bdeprecated\b)"
    r"|\b(" + ANALYSIS_TOOLS + r")\b", re.I)

GENERATED_MARKERS = ("@generated", "auto-generated", "autogenerated", "this file was generated",
                     "code generated", "automatically generated", "do not edit")

# Framework-default PSR-4 roots shared by unrelated applications (every Laravel and
# Symfony app declares App\, CodeIgniter 4 apps also Config\). They satisfy the PSR-4 gate
# but are skipped by the duplicate-namespace check, otherwise only one Laravel/Symfony app
# could ever be accepted. Lower case, no trailing backslash. Empty this set to apply the
# duplicate check to every namespace. Keep the project id in every merge key downstream.
GENERIC_PSR4_NAMESPACES = {
    "app", "config", "modules", "tests", "database", "database\\factories", "database\\seeders",
}

CLASS_RE = re.compile(
    r"^[ \t]*(?:(?:abstract|final|readonly)[ \t]+)*(class|interface|trait|enum)[ \t]+[A-Za-z_]\w*",
    re.M)

PROJECT_FIELDS = [
    "project", "full_name", "owner", "url", "domain", "split", "sha", "commit_date",
    "snapshot_date", "default_branch", "stars", "forks", "license", "topics", "created_at",
    "pushed_at", "size_kb", "commits", "authors", "php_files", "classes", "interfaces",
    "traits", "enums", "generated_files", "generated_ratio", "has_vendor_dir",
    "composer_name", "composer_type", "psr4_namespaces", "unique_source_file_hashes",
    "source_fingerprint_sha256", "forced", "cloned_at", "script_version",
]
CAND_FIELDS = [
    "full_name", "domain", "domains_seen", "prefilter", "stars", "forks", "size_kb", "license",
    "language", "created_at", "pushed_at", "topics", "description", "url", "forced",
]
REJ_FIELDS = ["full_name", "domain", "stage", "reason"]

LOGFILE = None


def log(msg):
    line = "[%s] %s" % (time.strftime("%H:%M:%S"), msg)
    print(line, flush=True)
    if LOGFILE:
        with open(LOGFILE, "a", encoding="utf-8") as f:
            f.write(line + "\n")


# --------------------------------------------------------------------------------------
# GitHub API
# --------------------------------------------------------------------------------------
class Api:
    def __init__(self, token):
        self.headers = {
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "godclass-dataset-selector",
        }
        if token:
            self.headers["Authorization"] = "Bearer " + token

    def get(self, path, params=None):
        url = API + path + ("?" + urllib.parse.urlencode(params) if params else "")
        for attempt in range(6):
            req = urllib.request.Request(url, headers=self.headers)
            try:
                with urllib.request.urlopen(req, timeout=60) as r:
                    return json.loads(r.read().decode("utf-8"))
            except urllib.error.HTTPError as e:
                body = e.read().decode("utf-8", "replace")[:300]
                if e.code == 401:
                    raise SystemExit("GitHub API: 401 (bad or expired token).")
                if e.code == 404:
                    return None
                if e.code in (403, 429):
                    retry_after = e.headers.get("Retry-After")
                    remaining = e.headers.get("X-RateLimit-Remaining")
                    reset = e.headers.get("X-RateLimit-Reset")
                    limited = (retry_after or remaining == "0" or "rate limit" in body.lower()
                               or "secondary" in body.lower())
                    if not limited:
                        raise RuntimeError("GitHub API 403: " + body)
                    if retry_after:
                        wait = int(retry_after) + 1
                    elif remaining == "0" and reset:
                        wait = max(int(reset) - int(time.time()), 1) + 2
                    else:
                        wait = 30 * (attempt + 1)
                    if wait > 1500:
                        raise RuntimeError("Rate limit reset is too far away (%ss)." % wait)
                    log("Rate limited, sleeping %ss ..." % wait)
                    time.sleep(wait)
                    continue
                if e.code == 422:
                    raise RuntimeError("GitHub API 422 (invalid query): " + body)
                if e.code >= 500:
                    time.sleep(5 * (attempt + 1))
                    continue
                raise RuntimeError("GitHub API %s: %s" % (e.code, body))
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                log("Network error (%s), retrying ..." % e)
                time.sleep(5 * (attempt + 1))
        raise RuntimeError("GitHub API failed after retries: " + url)


def search_repos(api, query, pages, delay, search_sort="updated"):
    items = []
    for page in range(1, pages + 1):
        data = api.get("/search/repositories",
                       {"q": query, "sort": search_sort, "order": "desc", "per_page": 100, "page": page})
        time.sleep(delay)
        if not data:
            break
        got = data.get("items", [])
        items += got
        if len(got) < 100:
            break
    return items


def meta_from_item(it):
    lic = it.get("license") or {}
    return {
        "full_name": it["full_name"],
        "owner": it["owner"]["login"],
        "repo": it["name"],
        "url": it["html_url"],
        "clone_url": it.get("clone_url") or (it["html_url"] + ".git"),
        "stars": it.get("stargazers_count", 0),
        "forks": it.get("forks_count", 0),
        "size_kb": it.get("size", 0),
        "license": lic.get("spdx_id") or "",
        "created_at": it.get("created_at", ""),
        "pushed_at": it.get("pushed_at", ""),
        "default_branch": it.get("default_branch", ""),
        "topics": ";".join(it.get("topics") or []),
        "description": (it.get("description") or "").replace("\n", " ").replace("\r", " ")[:200],
        "language": it.get("language") or "",
        "fork": bool(it.get("fork")),
        "archived": bool(it.get("archived")),
        "disabled": bool(it.get("disabled")),
        "is_template": bool(it.get("is_template")),
        "mirror": bool(it.get("mirror_url")),
        "domain": "",
        "domains_seen": set(),
        "prefilter": "",
        "forced": False,
    }


def prefilter(m, a, cutoff):
    """Return a rejection reason, or None if the repo may be cloned."""
    if m["fork"]:
        return "fork"
    if m["archived"] or m["disabled"]:
        return "archived_or_disabled"
    if m["is_template"]:
        return "template"
    if m["mirror"]:
        return "mirror"
    if m["language"] != "PHP":
        return "primary_language_not_php"
    if m["stars"] < a.min_stars:
        return "too_few_stars"
    if m["pushed_at"][:10] < cutoff:
        return "inactive"
    if a.min_size_kb and m["size_kb"] < a.min_size_kb:
        return "repo_too_small"
    if a.max_size_kb and m["size_kb"] > a.max_size_kb:
        return "repo_too_large"
    if a.require_license and (not m["license"] or m["license"] == "NOASSERTION"):
        return "no_license"
    if EXCLUDE_NAME_RE.search(m["repo"]):
        return "name_pattern"
    if EXCLUDE_DESC_RE.search(m["description"]):
        return "description_pattern"
    return None


# --------------------------------------------------------------------------------------
# git + filesystem helpers
# --------------------------------------------------------------------------------------
GIT_ENV = dict(os.environ, GIT_TERMINAL_PROMPT="0")


def git(args, cwd=None, timeout=600, check=True):
    r = subprocess.run(["git"] + args, cwd=cwd, capture_output=True, text=True, encoding="utf-8",
                       errors="replace", timeout=timeout, stdin=subprocess.DEVNULL, env=GIT_ENV)
    if check and r.returncode != 0:
        raise RuntimeError("git %s failed: %s" % (" ".join(args[:2]), (r.stderr or r.stdout).strip()[:300]))
    return r


def _rm_readonly(func, path, _exc):
    os.chmod(path, stat.S_IWRITE)
    func(path)


def rmtree(path):
    if not os.path.exists(path):
        return
    if sys.version_info >= (3, 12):
        shutil.rmtree(path, onexc=_rm_readonly)
    else:
        shutil.rmtree(path, onerror=_rm_readonly)


def scan_php(root):
    """Count PHP files/declarations and fingerprint non-generated in-scope PHP files.

    `classes` is an approximate selection-stage count based on a declaration regex. The
    authoritative class count must come from the downstream PHP parser/PhpMetrics output.
    """
    php = gen = 0
    kinds = Counter()
    has_vendor = False
    file_hashes = set()
    for dirpath, dirnames, filenames in os.walk(root):
        keep = []
        for d in dirnames:
            if d.lower() in EXCLUDE_DIRS:
                if d.lower() == "vendor":
                    has_vendor = True
                continue
            keep.append(d)
        dirnames[:] = keep
        for fn in filenames:
            if not fn.lower().endswith(".php"):
                continue
            php += 1
            full_path = os.path.join(dirpath, fn)
            try:
                data = Path(full_path).read_bytes()
            except OSError:
                continue
            text = data.decode("utf-8", "ignore")
            head = text[:1024].lower()
            is_generated = any(mk in head for mk in GENERATED_MARKERS)
            if is_generated:
                gen += 1
            else:
                # Exact content hashes are conservative: they catch copied files without
                # conflating merely similar classes or classes with the same metric vector.
                file_hashes.add(hashlib.sha256(data).hexdigest())
            for m in CLASS_RE.finditer(text):
                kinds[m.group(1)] += 1
    return {"php_files": php, "classes": kinds["class"], "interfaces": kinds["interface"],
            "traits": kinds["trait"], "enums": kinds["enum"], "generated_files": gen,
            "generated_ratio": round(gen / php, 4) if php else 0.0, "has_vendor_dir": has_vendor,
            "_source_hashes": sorted(file_hashes)}


def source_fingerprint_hash(file_hashes):
    payload = "\n".join(sorted(file_hashes)).encode("ascii")
    return hashlib.sha256(payload).hexdigest()


def source_overlap(left, right):
    """Return (overlap_count, smaller_set_size, is_strong_copy_overlap).

    Require at least 10 exact files and >=50% of the smaller repository's fingerprint
    set to overlap. This deliberately favors precision over catching every partial copy.
    """
    if not left or not right:
        return 0, min(len(left), len(right)), False
    smaller = min(len(left), len(right))
    overlap = len(left.intersection(right))
    threshold = max(10, int((0.5 * smaller) + 0.999999))
    return overlap, smaller, smaller >= 10 and overlap >= threshold


def fingerprint_file(mdir, full_name):
    key = hashlib.sha256(full_name.lower().encode("utf-8")).hexdigest()[:20]
    return mdir / "source_fingerprints" / (key + ".json")


def save_source_fingerprint(mdir, full_name, sha, file_hashes):
    path = fingerprint_file(mdir, full_name)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {"full_name": full_name, "sha": sha, "file_hashes": sorted(file_hashes),
            "fingerprint_sha256": source_fingerprint_hash(file_hashes)}
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def load_source_fingerprint(mdir, full_name, sha):
    path = fingerprint_file(mdir, full_name)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("full_name", "").lower() != full_name.lower() or data.get("sha") != sha:
            return None
        hashes = set(data.get("file_hashes") or [])
        if data.get("fingerprint_sha256") != source_fingerprint_hash(hashes):
            return None
        return hashes
    except (OSError, ValueError, TypeError):
        return None


def normalize_ns(prefix):
    """'Foo\\\\Bar\\\\' -> 'Foo\\\\Bar'; the empty fallback prefix '' stays ''."""
    return str(prefix).strip().strip("\\").strip()


def read_composer(dest):
    """Return (composer_name, composer_type, psr4_namespaces) from the root composer.json.

    psr4_namespaces are the keys of autoload.psr-4 (autoload-dev is ignored), without the
    trailing backslash, de-duplicated case-insensitively and sorted. The empty fallback
    prefix "" names no namespace and is dropped. Missing or broken composer.json gives
    ("", "", [])."""
    p = Path(dest) / "composer.json"
    try:
        data = json.loads(p.read_text(encoding="utf-8-sig", errors="ignore"))
    except Exception:
        return "", "", []
    if not isinstance(data, dict):
        return "", "", []
    name = str(data.get("name") or "")
    ctype = str(data.get("type") or "")
    autoload = data.get("autoload")
    mapping = autoload.get("psr-4") if isinstance(autoload, dict) else None
    namespaces, seen = [], set()
    if isinstance(mapping, dict):
        for key in mapping:
            ns = normalize_ns(key)
            if ns and ns.lower() not in seen:
                seen.add(ns.lower())
                namespaces.append(ns)
    return name, ctype, sorted(namespaces, key=str.lower)


def split_ns(value):
    return [x for x in (value or "").split(";") if x]


def ns_overlaps(x, y):
    """True if two PSR-4 roots are equal or one contains the other (PHP namespaces are
    case-insensitive): 'Symfony' overlaps 'Symfony\\\\Component\\\\Console'."""
    x, y = x.lower(), y.lower()
    return x == y or x.startswith(y + "\\") or y.startswith(x + "\\")


def find_psr4_conflict(namespaces, seen):
    """seen: {namespace_lower: full_name}. Return (namespace, full_name) of the first clash."""
    for ns in namespaces:
        if ns.lower() in GENERIC_PSR4_NAMESPACES:
            continue
        for other, owner_repo in seen.items():
            if ns_overlaps(ns, other):
                return ns, owner_repo
    return None


def register_psr4(namespaces, full_name, seen):
    for ns in namespaces:
        if ns.lower() not in GENERIC_PSR4_NAMESPACES:
            seen.setdefault(ns.lower(), full_name)


def clone_and_check(m, a, dest):
    """Clone, optionally freeze at snapshot date, run gates. Returns (row, None) or (None, reason)."""
    if os.path.exists(dest):
        rmtree(dest)
    args = ["clone", "--quiet", "--single-branch", "-c", "core.longpaths=true", "-c", "core.autocrlf=false"]
    args += ["--depth", "1"] if a.shallow else ["--filter=blob:none"]
    args += [m["clone_url"], str(dest)]
    try:
        git(args, timeout=a.clone_timeout)
    except Exception as e:
        rmtree(dest)
        return None, "clone_failed: %s" % str(e)[:150]
    try:
        if a.snapshot_date and not a.shallow:
            sha = git(["rev-list", "-1", "--before=%s 23:59:59" % a.snapshot_date, "HEAD"],
                      cwd=dest).stdout.strip()
            if not sha:
                rmtree(dest)
                return None, "no_commit_before_snapshot_date"
            git(["checkout", "--quiet", "--detach", sha], cwd=dest, timeout=a.clone_timeout)
        sha = git(["rev-parse", "HEAD"], cwd=dest).stdout.strip()
        commit_date = git(["show", "-s", "--format=%cI", "HEAD"], cwd=dest).stdout.strip()
        commits = int(git(["rev-list", "--count", "HEAD"], cwd=dest).stdout.strip())
        shortlog = git(["shortlog", "-s", "-n", "HEAD"], cwd=dest).stdout
        authors = len([ln for ln in shortlog.splitlines() if ln.strip()])
    except Exception as e:
        rmtree(dest)
        return None, "git_metadata_failed: %s" % str(e)[:150]

    reasons = []
    if not a.shallow:
        if commits < a.min_commits:
            reasons.append("few_commits(%d)" % commits)
        if authors < a.min_authors:
            reasons.append("few_authors(%d)" % authors)
    scan = scan_php(dest)
    if scan["php_files"] < a.min_php_files:
        reasons.append("few_php_files(%d)" % scan["php_files"])
    if scan["classes"] < a.min_classes:
        reasons.append("few_classes(%d)" % scan["classes"])
    if a.max_classes and scan["classes"] > a.max_classes:
        reasons.append("too_many_classes(%d)" % scan["classes"])
    if scan["generated_ratio"] > a.max_generated_ratio:
        reasons.append("generated_code_ratio(%.2f)" % scan["generated_ratio"])
    cname, ctype, psr4 = read_composer(dest)
    if not psr4 and not a.allow_no_psr4:
        reasons.append("no_psr4_autoload")
    if reasons:
        rmtree(dest)
        return None, ";".join(reasons)

    row = {
        "project": Path(dest).name, "full_name": m["full_name"], "owner": m["owner"], "url": m["url"],
        "domain": m["domain"], "split": "", "sha": sha, "commit_date": commit_date,
        "snapshot_date": a.snapshot_date or "", "default_branch": m["default_branch"],
        "stars": m["stars"], "forks": m["forks"], "license": m["license"], "topics": m["topics"],
        "created_at": m["created_at"], "pushed_at": m["pushed_at"], "size_kb": m["size_kb"],
        "commits": commits, "authors": authors, "composer_name": cname, "composer_type": ctype,
        "psr4_namespaces": ";".join(psr4),
        "forced": m["forced"], "cloned_at": dt.datetime.now().isoformat(timespec="seconds"),
        "script_version": VERSION,
    }
    file_hashes = scan.pop("_source_hashes", [])
    row.update(scan)
    row["unique_source_file_hashes"] = len(file_hashes)
    row["source_fingerprint_sha256"] = source_fingerprint_hash(file_hashes)
    row["_source_hashes"] = file_hashes
    return row, None


# --------------------------------------------------------------------------------------
# CSV helpers, split assignment
# --------------------------------------------------------------------------------------
def load_csv(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def save_csv(path, fields, rows):
    tmp = str(path) + ".tmp"
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            r = dict(r)
            for k, v in list(r.items()):
                if isinstance(v, set):
                    r[k] = ";".join(sorted(v))
            w.writerow(r)
    os.replace(tmp, path)


def class_count(r):
    try:
        return int(r.get("classes") or 0)
    except (TypeError, ValueError):
        return 0


def assign_splits(rows, fracs, seed):
    """Group-aware split balanced by class volume.

    All projects of one owner land in the same split. Owner groups are placed largest
    (by total classes) first, each into the split with the largest class deficit, measured
    per domain and (with weight 0.25) globally, so train/val/test match --split by number
    of classes rather than number of repositories."""
    rng = random.Random(seed)
    groups = {}
    for r in rows:
        groups.setdefault(r["owner"].lower(), []).append(r)
    order = sorted(groups.items(), key=lambda kv: kv[0])   # independent of input row order
    rng.shuffle(order)                                     # seeded tie-break between equal sizes
    order.sort(key=lambda kv: -sum(class_count(r) for r in kv[1]))

    dom_tot = Counter()
    for r in rows:
        dom_tot[r["domain"]] += class_count(r)
    dom_cnt = {d: {n: 0 for n in SPLITS} for d in {r["domain"] for r in rows}}
    glob = {n: 0 for n in SPLITS}
    total = sum(dom_tot.values())

    if len(order) < 3:
        raise SystemExit("At least three distinct repository owners are required for non-empty train/val/test partitions.")

    for owner_idx, (_owner, rs) in enumerate(order):
        g_cls = Counter()
        for r in rs:
            g_cls[r["domain"]] += class_count(r)
        g_total = sum(g_cls.values())
        weights = ({d: w / g_total for d, w in g_cls.items()} if g_total
                   else {d: 1.0 / max(len(g_cls), 1) for d in g_cls})
        if owner_idx < 3:
            # Seed one owner group into each partition so a small sample cannot silently
            # produce an empty validation or test partition.
            best = SPLITS[owner_idx]
        else:
            best, best_score = None, None
            for i, n in enumerate(SPLITS):
                dom_term = sum(wt * (fracs[i] * dom_tot[d] - dom_cnt[d][n]) for d, wt in weights.items())
                score = dom_term + 0.25 * (fracs[i] * total - glob[n])
                if best_score is None or score > best_score:
                    best, best_score = n, score
        for r in rs:
            r["split"] = best
            dom_cnt[r["domain"]][best] += class_count(r)
            glob[best] += class_count(r)


def validate_owner_splits(rows):
    owner_to_split = {}
    for r in rows:
        owner = (r.get("owner") or "").strip().lower()
        split = (r.get("split") or "").strip().lower()
        if not owner or split not in SPLITS:
            raise SystemExit("Invalid owner/split in manifest row: %s" % r.get("full_name", r))
        prior = owner_to_split.setdefault(owner, split)
        if prior != split:
            raise SystemExit("Owner leakage: %s appears in both %s and %s" % (owner, prior, split))
    empty = [s for s in SPLITS if not any(r.get("split") == s for r in rows)]
    if empty:
        raise SystemExit("One or more partitions are empty: %s" % ", ".join(empty))


def log_split_summary(rows, fracs):
    n_proj = Counter(r["split"] for r in rows)
    n_cls = Counter()
    for r in rows:
        n_cls[r["split"]] += class_count(r)
    p_all = len(rows) or 1
    c_all = sum(n_cls.values()) or 1
    log("split   projects          classes             target")
    for i, n in enumerate(SPLITS):
        log("  %-5s %4d (%5.1f%%)   %8d (%5.1f%%)   %5.1f%%" % (
            n, n_proj[n], 100.0 * n_proj[n] / p_all, n_cls[n], 100.0 * n_cls[n] / c_all,
            100.0 * fracs[i]))
    log("  %-5s %4d             %8d" % ("all", len(rows), sum(n_cls.values())))
    log("per domain (projects / classes):")
    tab_p = Counter((r["domain"], r["split"]) for r in rows)
    tab_c = Counter()
    for r in rows:
        tab_c[(r["domain"], r["split"])] += class_count(r)
    for dom in sorted({r["domain"] for r in rows}):
        log("  %-14s total=%-3d %s" % (
            dom, sum(tab_p[(dom, s)] for s in SPLITS),
            "  ".join("%s=%d/%d" % (s, tab_p[(dom, s)], tab_c[(dom, s)]) for s in SPLITS)))


# --------------------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description="Select and clone PHP repos for a god-class study.")
    p.add_argument("--token", default=os.environ.get("GITHUB_TOKEN", ""),
                   help="GitHub token (default: env GITHUB_TOKEN)")
    p.add_argument("--token-file", default="", help="Read the token from this file")
    p.add_argument("--out", default="projects_v3", help="Folder for the clones")
    p.add_argument("--manifest-dir", default="manifest_v3")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--domains", default="", help="Comma list to restrict domains (default: all)")
    p.add_argument("--scale", type=float, default=0.5,
                   help="Multiply all domain quotas (0.5 -> 43 projects, 1.0 -> 86)")
    p.add_argument("--pages", type=int, default=3, help="Search pages (100 repos each) per topic; raise to broaden the discovery frame")
    p.add_argument("--search-sort", choices=["updated", "stars", "forks"], default="updated",
                   help="GitHub ordering used to build the candidate frame (default: updated)")
    p.add_argument("--search-delay", type=float, default=2.5)
    p.add_argument("--pick", choices=["random", "stars"], default="random",
                   help="Order of eligible repos inside a domain")
    p.add_argument("--min-stars", type=int, default=300)
    p.add_argument("--max-age-months", type=int, default=18, help="Last push must be newer than this")
    p.add_argument("--min-size-kb", type=int, default=500)
    p.add_argument("--max-size-kb", type=int, default=150000, help="0 = no limit")
    p.add_argument("--require-license", action="store_true")
    p.add_argument("--max-per-owner", type=int, default=1,
                   help="Max accepted projects per owner (forced repos do not count)")
    p.add_argument("--min-commits", type=int, default=200)
    p.add_argument("--min-authors", type=int, default=3)
    p.add_argument("--min-php-files", type=int, default=30)
    p.add_argument("--min-classes", type=int, default=100)
    p.add_argument("--max-classes", type=int, default=2500, help="0 = no limit")
    p.add_argument("--max-generated-ratio", type=float, default=0.20)
    p.add_argument("--allow-no-psr4", action="store_true",
                   help="Accept repos without composer.json or without autoload.psr-4")
    p.add_argument("--attempt-factor", type=int, default=6, help="Max clone attempts = quota x this")
    p.add_argument("--snapshot-date", default="", help="YYYY-MM-DD: check out the last commit before it")
    p.add_argument("--shallow", action="store_true",
                   help="--depth 1 (fast, but no history: commit/author gates are skipped)")
    p.add_argument("--clone-timeout", type=int, default=1800)
    p.add_argument("--include", default="", help="File with 'owner/repo[,domain]' lines to force in")
    p.add_argument("--split", default="0.6,0.2,0.2", help="train,val,test fractions (of classes)")
    p.add_argument("--retry-rejected", action="store_true")
    p.add_argument("--dry-run", action="store_true", help="Search and write candidates.csv only")
    return p.parse_args()


def main():
    global LOGFILE
    a = parse_args()
    out = Path(a.out)
    mdir = Path(a.manifest_dir)
    mdir.mkdir(parents=True, exist_ok=True)
    LOGFILE = str(mdir / "selection_log.txt")

    token = a.token
    if a.token_file:
        token = Path(a.token_file).read_text(encoding="utf-8").strip()
    if a.snapshot_date:
        try:
            dt.date.fromisoformat(a.snapshot_date)
        except ValueError:
            raise SystemExit("--snapshot-date must be YYYY-MM-DD")
    if a.snapshot_date and a.shallow:
        raise SystemExit("--snapshot-date cannot be combined with --shallow; shallow history cannot honor a historical snapshot")
    if a.scale <= 0:
        raise SystemExit("--scale must be greater than zero")
    if a.max_per_owner < 1 or a.attempt_factor < 1:
        raise SystemExit("--max-per-owner and --attempt-factor must be at least 1")
    if not 1 <= a.pages <= 10:
        raise SystemExit("--pages must be between 1 and 10 (GitHub Search API exposes at most 1,000 results per query)")
    if a.max_age_months < 1 or a.min_stars < 0 or a.min_php_files < 1 or a.min_classes < 1:
        raise SystemExit("--max-age-months must be >=1; min-stars >=0; min-php-files and min-classes >=1")
    if not 0.0 <= a.max_generated_ratio <= 1.0:
        raise SystemExit("--max-generated-ratio must be between 0 and 1")
    fr = [float(x) for x in a.split.split(",")]
    if len(fr) != 3 or any(x <= 0 for x in fr) or sum(fr) <= 0:
        raise SystemExit("--split needs three positive numbers, e.g. 0.6,0.2,0.2")
    fr = [x / sum(fr) for x in fr]

    domains = dict(DOMAINS)
    if a.domains:
        wanted = [d.strip() for d in a.domains.split(",") if d.strip()]
        unknown = [d for d in wanted if d not in DOMAINS]
        if unknown:
            raise SystemExit("Unknown domain(s): %s. Known: %s" % (unknown, list(DOMAINS)))
        domains = {d: DOMAINS[d] for d in wanted}

    def eff_quota(q):
        return max(1, round(q * a.scale))

    git_version = git(["--version"]).stdout.strip()
    cutoff = (dt.date.today() - dt.timedelta(days=30 * a.max_age_months)).isoformat()
    include_hash = ""
    if a.include and Path(a.include).exists():
        include_hash = hashlib.sha256(Path(a.include).read_bytes()).hexdigest()
    cfg = {"script_version": VERSION, "git": git_version, "python": sys.version.split()[0],
           "args": {k: v for k, v in vars(a).items() if k not in ("token", "token_file", "dry_run")},
           "domains": {d: {"quota": q, "effective_quota": eff_quota(q), "topics": t}
                       for d, (q, t) in domains.items()},
           "exclude_dirs": sorted(EXCLUDE_DIRS), "generated_markers": list(GENERATED_MARKERS),
           "exclude_name_re": EXCLUDE_NAME_RE.pattern, "exclude_desc_re": EXCLUDE_DESC_RE.pattern,
           "generic_psr4_namespaces": sorted(GENERIC_PSR4_NAMESPACES),
           "class_count_method": "approximate regex declaration count; final count must use PhpMetrics",
           "source_duplicate_policy": "exact PHP file SHA256 overlap >=10 files and >=50% of smaller project",
           "cutoff_date": cutoff, "include_file_sha256": include_hash,
           "started": dt.datetime.now().isoformat(timespec="seconds")}
    # The hash covers the selection criteria (arguments AND the editable settings above), so
    # a change in DOMAINS, EXCLUDE_DIRS or the patterns gives a different hash.
    hashed = {k: cfg[k] for k in ("script_version", "args", "domains", "exclude_dirs",
                                  "generated_markers", "exclude_name_re", "exclude_desc_re",
                                  "generic_psr4_namespaces", "class_count_method", "source_duplicate_policy",
                                  "cutoff_date", "include_file_sha256")}
    cfg["config_hash"] = hashlib.sha256(json.dumps(hashed, sort_keys=True).encode()).hexdigest()[:16]
    prior_projects = mdir / "projects.csv"
    prior_cfg_path = mdir / "selection_config.json"
    if prior_projects.exists():
        try:
            prior_cfg = json.loads(prior_cfg_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            raise SystemExit("Existing projects.csv has no readable selection_config.json. Use a fresh --out and --manifest-dir for a clean v1.2 experiment.")
        if prior_cfg.get("config_hash") != cfg["config_hash"]:
            raise SystemExit("Existing manifest was created with different selection settings or script version. Use NEW --out and --manifest-dir directories; do not mix datasets.")
    (mdir / "selection_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    (mdir / "analysis_scope.json").write_text(json.dumps(
        {"note": "Use these directory names as exclusions in BOTH PhpMetrics and PHPMD "
                 "(match whole path segments, not substrings).",
         "exclude_dirs": sorted(EXCLUDE_DIRS)}, indent=2), encoding="utf-8")

    api = Api(token)
    rl = api.get("/rate_limit")
    if rl:
        s = rl["resources"]["search"]
        log("API ok. Search limit: %s/%s per minute. Token: %s" %
            (s["remaining"], s["limit"], "yes" if token else "NO (unauthenticated, slow)"))
    # ---- discovery --------------------------------------------------------------------
    cands = {}
    for dom, (quota, topics) in domains.items():
        for topic in topics:
            q = "language:php topic:%s stars:>=%d pushed:>=%s fork:false archived:false" % (
                topic, a.min_stars, cutoff)
            log("search [%s] %s" % (dom, topic))
            for it in search_repos(api, q, a.pages, a.search_delay, a.search_sort):
                fn = it["full_name"]
                if fn not in cands:
                    m = meta_from_item(it)
                    m["domain"] = dom
                    cands[fn] = m
                cands[fn]["domains_seen"].add(dom)

    forced = {}
    if a.include:
        for line in Path(a.include).read_text(encoding="utf-8").splitlines():
            line = line.split("#")[0].strip()
            if not line:
                continue
            fn, _, dom = line.partition(",")
            fn, dom = fn.strip(), dom.strip() or "manual"
            data = api.get("/repos/" + fn)
            if not data:
                log("include: %s not found, skipped" % fn)
                continue
            m = meta_from_item(data)
            m["domain"], m["forced"] = dom, True
            m["domains_seen"].add(dom)
            forced[m["full_name"]] = m
            cands[m["full_name"]] = m

    for m in cands.values():
        m["prefilter"] = "" if m["forced"] else (prefilter(m, a, cutoff) or "")
    save_csv(mdir / "candidates.csv", CAND_FIELDS, cands.values())

    elig = Counter(m["domain"] for m in cands.values() if not m["prefilter"])
    why = Counter(m["prefilter"] for m in cands.values() if m["prefilter"])
    log("candidates: %d found, %d eligible after metadata filters" % (len(cands), sum(elig.values())))
    log("eligible per domain: %s" % dict(elig))
    log("pre-filter rejections: %s" % dict(why.most_common()))
    if a.dry_run:
        log("dry run finished; review %s" % (mdir / "candidates.csv"))
        return

    # ---- selection + cloning ----------------------------------------------------------
    out.mkdir(parents=True, exist_ok=True)
    accepted = {r["full_name"]: r for r in load_csv(mdir / "projects.csv")}
    rejected = {r["full_name"]: r for r in load_csv(mdir / "rejected.csv")}

    legacy = [r["full_name"] for r in accepted.values() if r.get("script_version") != VERSION]
    if legacy:
        raise SystemExit("Existing manifest contains projects selected by another script version. Use fresh --out and --manifest-dir folders: %s" % ", ".join(legacy[:10]))

    # Reconstruct/verify fingerprints for already accepted projects before considering new
    # candidates. A missing clone is not silently treated as an empty project.
    fingerprint_sets = {}
    for r in accepted.values():
        clone = out / r["project"]
        if not clone.is_dir():
            raise SystemExit("Accepted project clone is missing: %s. Use a fresh manifest/output pair or restore the clone." % clone)
        hashes = load_source_fingerprint(mdir, r["full_name"], r.get("sha", ""))
        if hashes is None or r.get("source_fingerprint_sha256") != source_fingerprint_hash(hashes):
            scan_existing = scan_php(clone)
            hashes = set(scan_existing.pop("_source_hashes", []))
            save_source_fingerprint(mdir, r["full_name"], r.get("sha", ""), hashes)
            r["unique_source_file_hashes"] = len(hashes)
            r["source_fingerprint_sha256"] = source_fingerprint_hash(hashes)
        fingerprint_sets[r["full_name"]] = hashes
        if not r.get("psr4_namespaces") and (clone / "composer.json").exists():
            r["psr4_namespaces"] = ";".join(read_composer(clone)[2])

    owner_count = Counter(r["owner"].lower() for r in accepted.values())
    seen_composer = {r["composer_name"] for r in accepted.values() if r.get("composer_name")}
    seen_psr4 = {}
    for r in accepted.values():
        register_psr4(split_ns(r.get("psr4_namespaces")), r["full_name"], seen_psr4)

    def persist():
        save_csv(mdir / "projects.csv", PROJECT_FIELDS, accepted.values())
        save_csv(mdir / "rejected.csv", REJ_FIELDS, rejected.values())

    def reject(m, reason):
        log("  rejected: %s" % reason)
        rejected[m["full_name"]] = {"full_name": m["full_name"], "domain": m["domain"],
                                    "stage": "post_clone", "reason": reason}
        persist()
        return False

    def try_project(m, count_owner=True):
        dest = out / ("%s__%s" % (m["owner"], m["repo"]))
        log("clone %s -> %s" % (m["full_name"], dest.name))
        t0 = time.time()
        row, reason = clone_and_check(m, a, dest)
        if row is None:
            return reject(m, reason)
        candidate_hashes = set(row.pop("_source_hashes", []))
        for other_name, other_hashes in fingerprint_sets.items():
            overlap, smaller, strong = source_overlap(candidate_hashes, other_hashes)
            if strong:
                rmtree(dest)
                return reject(m, "source_overlap_with:%s(%d/%d)" % (other_name, overlap, smaller))
        if row["composer_name"] and row["composer_name"] in seen_composer:
            rmtree(dest)
            return reject(m, "duplicate_composer_package")
        psr4 = split_ns(row["psr4_namespaces"])
        clash = find_psr4_conflict(psr4, seen_psr4)
        if clash:
            rmtree(dest)
            log("  PSR-4 root %s overlaps %s" % clash)
            return reject(m, "duplicate_psr4_namespace(%s)" % clash[0])
        if row["composer_name"]:
            seen_composer.add(row["composer_name"])
        register_psr4(psr4, m["full_name"], seen_psr4)
        accepted[m["full_name"]] = row
        fingerprint_sets[m["full_name"]] = candidate_hashes
        save_source_fingerprint(mdir, m["full_name"], row["sha"], candidate_hashes)
        if count_owner:
            owner_count[m["owner"].lower()] += 1
        persist()
        log("  accepted: classes=%s commits=%s authors=%s psr4=%s sha=%s (%.0fs)" %
            (row["classes"], row["commits"], row["authors"], row["psr4_namespaces"] or "-",
             row["sha"][:10], time.time() - t0))
        return True

    for fn, m in forced.items():
        if fn not in accepted:
            try_project(m, count_owner=False)

    for dom, (quota, _topics) in domains.items():
        quota = eff_quota(quota)
        need = quota - sum(1 for r in accepted.values() if r["domain"] == dom)
        pool = [m for m in cands.values()
                if m["domain"] == dom and not m["prefilter"] and not m["forced"]
                and m["full_name"] not in accepted
                and (a.retry_rejected or m["full_name"] not in rejected)]
        if a.pick == "random":
            random.Random("%s-%s" % (a.seed, dom)).shuffle(pool)
        else:
            pool.sort(key=lambda m: (-m["stars"], m["full_name"].lower()))
        log("== %s: quota %d, need %d, pool %d" % (dom, quota, max(need, 0), len(pool)))
        attempts = 0
        for m in pool:
            if need <= 0 or attempts >= quota * a.attempt_factor:
                break
            if owner_count[m["owner"].lower()] >= a.max_per_owner:
                continue
            attempts += 1
            if try_project(m):
                need -= 1
        if need > 0:
            log("!! %s: only %d of %d reached; relax filters or add topics" % (dom, quota - need, quota))

    # ---- splits + summary -------------------------------------------------------------
    rows = list(accepted.values())
    assign_splits(rows, fr, a.seed)
    validate_owner_splits(rows)
    save_csv(mdir / "projects.csv", PROJECT_FIELDS, rows)
    log("DONE: %d projects accepted, %d rejected" % (len(rows), len(rejected)))
    log_split_summary(rows, fr)
    cls = sorted((class_count(r) for r in rows), reverse=True)
    if cls and sum(cls):
        log("classes in total: %d; largest project share: %.1f%%" % (sum(cls), 100 * cls[0] / sum(cls)))
    log("Manifest: %s" % (mdir / "projects.csv"))


if __name__ == "__main__":
    main()
