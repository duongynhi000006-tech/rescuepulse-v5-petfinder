#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
RescuePulse Edge V3 -- Hardened Pure-Stdlib Offline 3-Family Inference (147f),
Multimodal Cloud-Vision/NL Distillation Parity, Trilingual Malaysian Shelter Triage (EN/BM/ZH),
Printable QR Adoption & Fundraising Card, 4-Layer CSR Anti-Fraud Shield, and Audit CLI.
"""
import argparse
import hashlib
import json
import math
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile

STAGE_DIR = os.path.dirname(os.path.abspath(__file__))

FORBIDDEN_NAME_TOKENS = (
    "secret",
    "token",
    "passwd",
    "password",
    "cred",
    "apikey",
    "api_key",
    "private_key",
    "id_rsa",
    "kaggle.json",
)

HEX64_RE = re.compile(r"^[0-9a-fA-F]{16}$")
DIGITS_ONLY_RE = re.compile(r"^[0-9]+$")

PLACEHOLDER_NAMES = frozenset((
    "", "no name", "noname", "none", "unnamed", "unknown", "nil", "na", "n/a",
    "kitty", "kitten", "puppy", "dog", "cat", "kucing", "anjing", "baby", "boy", "girl",
    "puppies", "kittens", "stray", "rescue", "tbd",
))

LEX_URGENCY = frozenset((
    "urgent", "injured", "rescued", "abandoned", "dumped", "accident", "wound",
    "bleeding", "starving", "abuse", "abused", "sick", "parvo", "fungus", "mange",
    "blind", "amputated", "limping", "emergency", "shelter", "pound", "euthanasia",
    "sakit", "cedera", "buang", "jalanan", "kesian", "tolong", "kecemasan", "kurus",
))
LEX_WARMTH = frozenset((
    "friendly", "playful", "loving", "affectionate", "gentle", "sweet", "active",
    "healthy", "cute", "adorable", "calm", "quiet", "clever", "smart", "loyal",
    "trained", "litter", "housebroken", "cuddly", "obedient", "sociable", "kids",
    "manja", "jinak", "comel", "aktif", "sihat", "baik", "bersih", "pandai",
))
LEX_CTA = frozenset((
    "adopt", "adoption", "home", "forever", "family", "contact", "whatsapp",
    "call", "message", "sms", "foster", "sponsor", "vaccinated", "dewormed",
    "spayed", "neutered", "free", "delivery", "klang", "selangor", "kl", "penang",
    "rumah", "keluarga", "hubungi", "percuma", "vaksin",
))
LEX_MED = frozenset((
    "vaccinated", "dewormed", "spayed", "neutered", "sterilized", "microchipped",
    "vet", "clinic", "healthy", "toilet", "potty", "indoor", "vaksin", "mandul", "sihat",
))
LEX_WHATSAPP = frozenset((
    "whatsapp", "whatapps", "wassap", "wasap", "ws", "sms", "call", "contact", "pm", "dm", "hubungi", "wechat",
))
LEX_INDOOR = frozenset((
    "indoor", "litter", "toilet", "potty", "housebroken", "cage", "trained", "apartment", "condo", "bersih", "pasir",
))
LEX_KLANG_VALLEY = frozenset((
    "kl", "selangor", "pj", "petaling", "subang", "cheras", "ampang", "puchong",
    "shah", "klang", "kepong", "kajang", "cyberjaya", "putrajaya", "damansara", "mont",
))


class CliUsageError(Exception):
    """Raised for fail-closed CLI, path, permission, or integrity errors (exit code 2)."""


class HardenedArgumentParser(argparse.ArgumentParser):
    def error(self, message):
        raise CliUsageError(f"CLI argument error: {message}")


class OnceStoreAction(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        seen = getattr(namespace, "_seen_opts", None)
        if seen is None:
            seen = set()
            setattr(namespace, "_seen_opts", seen)
        if self.dest in seen:
            raise CliUsageError(f"Duplicate CLI flag rejected: {option_string or self.dest}")
        seen.add(self.dest)
        setattr(namespace, self.dest, values)


class OnceFlagAction(argparse.Action):
    def __init__(self, option_strings, dest, default=False, required=False, help=None):
        super().__init__(
            option_strings=option_strings,
            dest=dest,
            nargs=0,
            const=True,
            default=default,
            required=required,
            help=help,
        )

    def __call__(self, parser, namespace, values, option_string=None):
        seen = getattr(namespace, "_seen_opts", None)
        if seen is None:
            seen = set()
            setattr(namespace, "_seen_opts", seen)
        if self.dest in seen:
            raise CliUsageError(f"Duplicate CLI flag rejected: {option_string or self.dest}")
        seen.add(self.dest)
        setattr(namespace, self.dest, True)


def _validate_tmpdir_env():
    for env_key in ("TMPDIR", "TEMP", "TMP"):
        raw = os.environ.get(env_key)
        if raw is not None:
            if not raw or not raw.strip() or "\x00" in raw:
                raise CliUsageError(f"Invalid {env_key} environment value")
            raw_parts = [p for p in re.split(r"[\\/]+", raw) if p]
            if ".." in raw_parts:
                raise CliUsageError(f"Traversal '..' rejected in {env_key}")
            _reject_ancestor_symlinks(raw)
            _reject_inside_stage_dir(os.path.abspath(raw))
            _reject_inside_stage_dir(os.path.realpath(raw))
            try:
                st = os.lstat(raw)
            except OSError as exc:
                raise CliUsageError(f"{env_key} inaccessible: {exc}") from exc
            if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
                raise CliUsageError(f"{env_key} must be a real directory, not file/device/symlink")
            if os.name != "nt" and (st.st_mode & 0o222) == 0:
                raise CliUsageError(f"{env_key} is read-only (write bits 0)")
            if not os.access(raw, os.W_OK | os.X_OK):
                raise CliUsageError(f"{env_key} lacks write/search permission for effective user")


def _check_raw_path_syntax(raw_path, is_output=False):
    if not isinstance(raw_path, str) or not raw_path.strip() or "\x00" in raw_path:
        raise CliUsageError("Empty or null-byte path rejected")
    if raw_path.startswith(("\\\\", "//", "/\\", "\\/")):
        raise CliUsageError(f"UNC/network share path rejected: {raw_path}")
    parts = [p for p in re.split(r"[\\/]+", raw_path) if p]
    if ".." in parts:
        raise CliUsageError(f"Path traversal '..' rejected: {raw_path}")
    if is_output:
        for seg in parts:
            low = seg.lower()
            if low == ".env" or low.startswith(".env") or low.endswith(".env"):
                raise CliUsageError(f"Forbidden secret-like output segment: {low}")
            for tok in FORBIDDEN_NAME_TOKENS:
                if tok in low:
                    raise CliUsageError(f"Forbidden secret-like output token '{tok}' in {low}")


def _reject_ancestor_symlinks(target_path):
    abs_p = os.path.abspath(target_path)
    drive, tail = os.path.splitdrive(abs_p)
    sep = "\\" if drive else "/"
    cur = (drive + sep) if drive else "/"
    for seg in [s for s in re.split(r"[\\/]+", tail) if s]:
        cur = os.path.join(cur, seg)
        try:
            st = os.lstat(cur)
        except FileNotFoundError:
            continue
        except OSError as exc:
            raise CliUsageError(f"Failed lstat on {cur}: {exc}") from exc
        if stat.S_ISLNK(st.st_mode):
            raise CliUsageError(f"Symlink component rejected: {cur}")


def _reject_inside_stage_dir(out_abs):
    stage_real = os.path.realpath(STAGE_DIR)
    cand_norm = os.path.normcase(os.path.abspath(out_abs))
    stage_norm = os.path.normcase(stage_real)
    try:
        common = os.path.commonpath([cand_norm, stage_norm])
    except ValueError:
        return
    if common == stage_norm:
        raise CliUsageError(f"Refusing to write inside protected stage directory: {STAGE_DIR}")


def _preflight_output_directory_and_files(out_dir_raw, planned_filenames):
    _check_raw_path_syntax(out_dir_raw, is_output=True)
    _reject_ancestor_symlinks(out_dir_raw)
    out_abs = os.path.abspath(out_dir_raw)
    _reject_inside_stage_dir(out_abs)

    probe = out_abs
    missing_chain = []
    while True:
        try:
            st = os.lstat(probe)
            break
        except FileNotFoundError:
            parent = os.path.dirname(probe)
            if parent == probe:
                raise CliUsageError(f"No existing root ancestor for {out_abs}")
            missing_chain.append(probe)
            probe = parent

    if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
        raise CliUsageError(f"Output path or existing parent is not a real directory: {probe}")
    if os.name != "nt" and (st.st_mode & 0o222) == 0:
        raise CliUsageError(f"Target or parent directory has 0555 read-only mode: {probe}")
    if not os.access(probe, os.W_OK | os.X_OK):
        raise CliUsageError(f"Target or parent directory is not writable by effective user: {probe}")

    if not missing_chain:
        for fn in planned_filenames:
            _check_raw_path_syntax(fn, is_output=True)
            f_abs = os.path.join(out_abs, fn)
            if not os.path.lexists(f_abs):
                continue
            fst = os.lstat(f_abs)
            if stat.S_ISLNK(fst.st_mode):
                raise CliUsageError(f"Refusing to overwrite symlink output target: {f_abs}")
            if stat.S_ISDIR(fst.st_mode):
                raise CliUsageError(f"Directory collision on output file target: {f_abs}")
            if not stat.S_ISREG(fst.st_mode):
                raise CliUsageError(f"Non-regular file collision on output target: {f_abs}")
            if (os.name != "nt" and (fst.st_mode & 0o222) == 0) or not os.access(f_abs, os.W_OK):
                raise CliUsageError(f"Existing output file is read-only or not writable: {f_abs}")

    return out_abs, list(reversed(missing_chain))


def _ensure_dir_0755(missing_chain):
    for d in missing_chain:
        os.mkdir(d, 0o755)
        if os.name != "nt":
            os.chmod(d, 0o755)


def _atomic_write_batch_json_0644(out_dir_abs, file_payloads):
    staged = []
    try:
        for filename, payload in file_payloads:
            text = json.dumps(payload, ensure_ascii=True, allow_nan=False, indent=2, sort_keys=True) + "\n"
            data = text.encode("ascii")
            dst = os.path.join(out_dir_abs, filename)
            if os.path.lexists(dst):
                dst_st = os.lstat(dst)
                if (
                    stat.S_ISLNK(dst_st.st_mode)
                    or stat.S_ISDIR(dst_st.st_mode)
                    or (os.name != "nt" and (dst_st.st_mode & 0o222) == 0)
                    or not os.access(dst, os.W_OK)
                ):
                    raise CliUsageError(f"Unsafe destination detected pre-write: {dst}")
            fd, tmp_path = tempfile.mkstemp(prefix=f".tmp_{filename}_", dir=out_dir_abs)
            try:
                pos = 0
                while pos < len(data):
                    pos += os.write(fd, data[pos:])
                if hasattr(os, "fchmod"):
                    os.fchmod(fd, 0o644)
                os.fsync(fd)
            finally:
                os.close(fd)
            if os.name != "nt" and not hasattr(os, "fchmod"):
                os.chmod(tmp_path, 0o644)
            staged.append((tmp_path, dst))

        for _, dst in staged:
            if os.path.lexists(dst):
                dst_st = os.lstat(dst)
                if stat.S_ISLNK(dst_st.st_mode) or not stat.S_ISREG(dst_st.st_mode):
                    raise CliUsageError(f"TOCTOU symlink/non-regular destination rejected: {dst}")

        for tmp_path, dst in staged:
            os.replace(tmp_path, dst)
    finally:
        for tmp_path, _ in staged:
            if os.path.lexists(tmp_path):
                try:
                    os.unlink(tmp_path)
                except OSError:
                    tmp_path = ""


def load_strict_json_file(raw_path):
    _check_raw_path_syntax(raw_path, is_output=False)
    _reject_ancestor_symlinks(raw_path)
    abs_p = os.path.abspath(raw_path)
    try:
        st = os.lstat(abs_p)
    except OSError as exc:
        raise CliUsageError(f"Cannot stat JSON file {raw_path}: {exc}") from exc
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
        raise CliUsageError(f"JSON path must be a regular non-symlink file: {raw_path}")

    with open(abs_p, "rb") as fh:
        raw_bytes = fh.read()
    if b"\r" in raw_bytes or b"\x00" in raw_bytes:
        raise CliUsageError(f"CR or NUL byte rejected in strict LF JSON: {raw_path}")
    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise CliUsageError(f"Invalid UTF-8 in JSON {raw_path}: {exc}") from exc

    def no_dup_pairs(pairs):
        obj = {}
        for k, v in pairs:
            if k in obj:
                raise CliUsageError(f"Duplicate JSON key '{k}' rejected in {raw_path}")
            obj[k] = v
        return obj

    def no_nan_const(val):
        raise CliUsageError(f"Non-finite JSON constant '{val}' rejected in {raw_path}")

    try:
        return json.loads(text, object_pairs_hook=no_dup_pairs, parse_constant=no_nan_const)
    except CliUsageError:
        raise
    except Exception as exc:
        raise CliUsageError(f"Malformed JSON in {raw_path}: {exc}") from exc


def sha256_file(abs_path):
    _reject_ancestor_symlinks(abs_path)
    st = os.lstat(abs_path)
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
        raise CliUsageError(f"Expected regular file for sha256: {abs_path}")
    h = hashlib.sha256()
    with open(abs_path, "rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


# --- Bit-Exact IEEE-754 Inference Matching rescuepulse_engine.js ---

def _ascii_lower(raw):
    s = str(raw or "")
    out = []
    for ch in s:
        oc = ord(ch)
        out.append(chr(oc + 32) if 65 <= oc <= 90 else ch)
    return "".join(out)


def tokenize_ascii_words(text):
    s = _ascii_lower(text)
    tokens = []
    cur = []
    for ch in s:
        oc = ord(ch)
        if (97 <= oc <= 122) or (48 <= oc <= 57):
            cur.append(ch)
        elif cur:
            tokens.append("".join(cur))
            cur = []
    if cur:
        tokens.append("".join(cur))
    return tokens


def _detect_malaysian_phone_ascii(desc_low):
    n = len(desc_low)
    d_run = 0
    for ch in desc_low:
        oc = ord(ch)
        if 48 <= oc <= 57:
            d_run += 1
            if d_run >= 8:
                return 1.0
        elif oc not in (45, 32):
            d_run = 0
    for i in range(0, max(0, n - 8)):
        if ord(desc_low[i]) == 48 and ord(desc_low[i + 1]) == 49:
            c2 = ord(desc_low[i + 2])
            if 48 <= c2 <= 57:
                p = i + 3
                if p < n and ord(desc_low[p]) in (45, 32):
                    p += 1
                tail_d = 0
                while p < n and 48 <= ord(desc_low[p]) <= 57:
                    tail_d += 1
                    p += 1
                if 7 <= tail_d <= 9:
                    return 1.0
    return 0.0


def compute_text_stats_ascii(name_raw, desc_raw):
    desc = str(desc_raw or "")
    name = str(name_raw or "").strip()
    name_low = _ascii_lower(name)
    desc_low = _ascii_lower(desc)
    tokens = tokenize_ascii_words(desc_low)
    alpha_tks = [t for t in tokens if len(t) >= 2 and 97 <= ord(t[0]) <= 122]
    terms = list(alpha_tks)
    for i in range(len(alpha_tks) - 1):
        terms.append(f"{alpha_tks[i]}_{alpha_tks[i + 1]}")

    sent_cnt = 0
    seg_has_alnum = False
    for ch in desc_low:
        oc = ord(ch)
        if oc in (46, 33, 63, 10):
            if seg_has_alnum:
                sent_cnt += 1
            seg_has_alnum = False
        elif (97 <= oc <= 122) or (48 <= oc <= 57):
            seg_has_alnum = True
    if seg_has_alnum:
        sent_cnt += 1

    upper_cnt = 0
    alpha_cnt = 0
    digit_cnt = 0
    excl_cnt = 0
    quest_cnt = 0
    nl_cnt = 0
    cjk_cnt = 0
    for ch in desc:
        oc = ord(ch)
        if 65 <= oc <= 90:
            upper_cnt += 1
            alpha_cnt += 1
        elif 97 <= oc <= 122:
            alpha_cnt += 1
        elif 48 <= oc <= 57:
            digit_cnt += 1
        elif oc == 33:
            excl_cnt += 1
        elif oc == 63:
            quest_cnt += 1
        elif oc == 10:
            nl_cnt += 1
        elif 0x4E00 <= oc <= 0x9FFF:
            cjk_cnt += 1

    name_digits = 0
    for ch in name:
        oc = ord(ch)
        if 48 <= oc <= 57:
            name_digits += 1
        elif 0x4E00 <= oc <= 0x9FFF:
            cjk_cnt += 1

    name_words = len([w for w in name.split() if w]) if name else 0
    has_real_name = 1.0 if (len(name) >= 2 and name_low not in PLACEHOLDER_NAMES and name_digits == 0) else 0.0
    name_code_like = 1.0 if (name_digits >= 2 or "(" in name or "#" in name or len(name) <= 1) else 0.0
    n_tok = max(1.0, float(len(tokens)))

    return {
        "tokens": tokens,
        "terms": terms,
        "sent_cnt": float(sent_cnt),
        "upper_ratio": float(upper_cnt) / max(1.0, float(alpha_cnt)),
        "digit_ratio": float(digit_cnt) / max(1.0, float(len(desc))),
        "excl_cnt": float(min(12, excl_cnt)),
        "quest_cnt": float(min(10, quest_cnt)),
        "nl_cnt": float(min(20, nl_cnt)),
        "cjk_cnt": float(min(30, cjk_cnt)),
        "has_cjk": 1.0 if cjk_cnt > 0 else 0.0,
        "has_real_name": has_real_name,
        "name_code_like": name_code_like,
        "name_len": float(min(30, len(name))),
        "name_words": float(min(6, name_words)),
        "has_phone": _detect_malaysian_phone_ascii(desc_low),
        "uniq_ratio": float(len(set(tokens))) / n_tok,
        "avg_wlen": float(sum(len(t) for t in tokens)) / n_tok,
    }


def _age_bucket_v3(age):
    if age <= 1.0:
        return 0
    if age <= 3.0:
        return 1
    if age <= 6.0:
        return 2
    if age <= 12.0:
        return 3
    if age <= 35.0:
        return 4
    return 5


def _sigmoid(z):
    if z >= 0.0:
        ez = math.exp(-z)
        return 1.0 / (1.0 + ez)
    ez = math.exp(z)
    return ez / (1.0 + ez)


def _interp_pwl(x, xs, ys):
    if not xs or not ys:
        return x
    n = len(xs)
    if x <= xs[0]:
        return ys[0]
    if x >= xs[n - 1]:
        return ys[n - 1]
    lo = 0
    hi = n - 1
    while hi - lo > 1:
        mid = (lo + hi) >> 1
        if xs[mid] <= x:
            lo = mid
        else:
            hi = mid
    dx = xs[hi] - xs[lo]
    if dx <= 0.0:
        return ys[lo]
    t = (x - xs[lo]) / dx
    return ys[lo] + t * (ys[hi] - ys[lo])


def _eval_oblivious_forest(cb_model, feat_vec):
    total = float(cb_model.get("bias", 0.0))
    scale = float(cb_model.get("scale", 1.0))
    for tr in cb_model.get("trees", ()):
        f = tr["f"]
        t = tr["t"]
        idx = 0
        for d in range(len(f)):
            if feat_vec[f[d]] > t[d]:
                idx |= 1 << d
        total += scale * float(tr["v"][idx])
    return total


def _eval_compact_leafwise_forest(lgb_model, feat_vec):
    total = float(lgb_model.get("init", 0.0))
    for tr in lgb_model.get("trees", ()):
        f = tr["f"]
        if not f:
            total += float(tr["v"][0])
            continue
        t = tr["t"]
        l = tr["l"]
        r = tr["r"]
        v = tr["v"]
        node = 0
        while node >= 0:
            node = l[node] if feat_vec[f[node]] <= t[node] else r[node]
        total += float(v[-node - 1])
    return total


def _eval_legacy_gbdt_raw(ensemble, feat_vec):
    total = float(ensemble["init_score"])
    lr = float(ensemble["learning_rate"])
    for tree in ensemble["trees"]:
        f = tree["f"]
        t = tree["t"]
        l = tree["l"]
        r = tree["r"]
        v = tree["v"]
        node = 0
        while l[node] != -1:
            node = l[node] if feat_vec[f[node]] <= t[node] else r[node]
        total += lr * v[node]
    return total


def enrich_cohort_shelter_context(pets_seq):
    items = list(pets_seq or [])
    by_r = {}
    for idx, p in enumerate(items):
        rid = str((p or {}).get("RescuerID") or (p or {}).get("PetID") or f"single_{idx}")
        by_r.setdefault(rid, []).append(p or {})
    stats = {}
    for rid, arr in by_r.items():
        cnt = float(len(arr))
        s_ph = z_ph = s_ag = u_st = d_sh = f_sh = s_dl = s_qt = 0.0
        for x in arr:
            raw_ph = x.get("PhotoAmt")
            ph = max(0.0, float(raw_ph if raw_ph not in (None, "") else 0.0))
            ag = max(0.0, float(x.get("Age") or 0.0))
            ste = int(float(x.get("Sterilized") or 2))
            tp = int(float(x.get("Type") or 1))
            fee = max(0.0, float(x.get("Fee") or 0.0))
            dl = float(len(str(x.get("Description") or "")))
            qt = max(1.0, float(int(float(x.get("Quantity") or 1))))
            s_ph += ph
            if ph == 0.0:
                z_ph += 1.0
            s_ag += ag
            if ste != 1:
                u_st += 1.0
            if tp == 1:
                d_sh += 1.0
            if fee > 0.0:
                f_sh += 1.0
            s_dl += dl
            s_qt += qt
        stats[rid] = {
            "ShelterCount": cnt,
            "ShelterMeanPhoto": s_ph / cnt,
            "ShelterZeroPhotoFrac": z_ph / cnt,
            "ShelterMeanAge": s_ag / cnt,
            "ShelterUnsterilizedFrac": u_st / cnt,
            "ShelterDogFrac": d_sh / cnt,
            "ShelterFeeFrac": f_sh / cnt,
            "ShelterMeanDescLen": s_dl / cnt,
            "ShelterMeanQty": s_qt / cnt,
        }
    out = []
    for idx, p in enumerate(items):
        if p and ("ShelterCount" in p) and ("ShelterMeanPhoto" in p):
            out.append(p)
        else:
            rid = str((p or {}).get("RescuerID") or (p or {}).get("PetID") or f"single_{idx}")
            merged = dict(p or {})
            merged.update(stats[rid])
            out.append(merged)
    return out


def extract_model_a_features(pet, artifact):
    tp = int(float(pet.get("Type") or 1))
    tp_f = float(tp)
    age = float(max(0.0, float(pet.get("Age") or 0.0)))
    age_int = int(age)
    b1 = int(float(pet.get("Breed1") or 307))
    b2 = int(float(pet.get("Breed2") or 0))
    gn = int(float(pet.get("Gender") or 2))
    c1 = int(float(pet.get("Color1") or 1))
    c2 = int(float(pet.get("Color2") or 0))
    c3 = int(float(pet.get("Color3") or 0))
    mat = float(int(float(pet.get("MaturitySize") or 2)))
    fur = float(int(float(pet.get("FurLength") or 2)))
    vac = int(float(pet.get("Vaccinated") or 2))
    dew = int(float(pet.get("Dewormed") or 2))
    ste = int(float(pet.get("Sterilized") or 2))
    hlt = int(float(pet.get("Health") or 1))
    qty = float(max(1, int(float(pet.get("Quantity") or 1))))
    fee = float(max(0.0, float(pet.get("Fee") or 0.0)))
    st = str(pet.get("State") or "41326")
    raw_ph = pet.get("PhotoAmt")
    ph = float(max(0.0, float(raw_ph if raw_ph is not None and raw_ph != "" else 0.0)))
    raw_vd = pet.get("VideoAmt")
    vd = float(max(0.0, float(raw_vd if raw_vd is not None and raw_vd != "" else 0.0)))
    desc = str(pet.get("Description") or "")

    tx = compute_text_stats_ascii(pet.get("Name"), desc)
    tks = tx["tokens"]
    n_tok = float(len(tks))

    is_mixed_dog = 1.0 if b1 == 307 else 0.0
    is_dsh = 1.0 if b1 == 266 else 0.0
    is_dmh = 1.0 if b1 == 265 else 0.0
    is_dlh = 1.0 if b1 == 264 else 0.0
    is_generic = 1.0 if b1 in (307, 266, 265, 299) else 0.0
    is_pure_pedigree = 1.0 if (b1 not in (307, 266, 265, 264, 299, 0) and b2 == 0) else 0.0
    has_b2 = 1.0 if (b2 > 0 and b2 != b1) else 0.0

    urg_h = float(sum(1 for t in tks if t in LEX_URGENCY))
    warm_h = float(sum(1 for t in tks if t in LEX_WARMTH))
    cta_h = float(sum(1 for t in tks if t in LEX_CTA))
    med_h = float(sum(1 for t in tks if t in LEX_MED))
    ws_h = float(sum(1 for t in tks if t in LEX_WHATSAPP))
    ind_h = float(sum(1 for t in tks if t in LEX_INDOOR))
    kv_h = float(sum(1 for t in tks if t in LEX_KLANG_VALLEY))

    color_cnt = float((1 if c1 > 0 else 0) + (1 if c2 > 0 else 0) + (1 if c3 > 0 else 0))
    med_ready_cnt = float((1 if vac == 1 else 0) + (1 if dew == 1 else 0) + (1 if ste == 1 else 0))
    med_no_cnt = float((1 if vac == 2 else 0) + (1 if dew == 2 else 0) + (1 if ste == 2 else 0))
    med_unk_cnt = float((1 if vac == 3 else 0) + (1 if dew == 3 else 0) + (1 if ste == 3 else 0))
    sent_pol = (warm_h + 0.5 * med_h - 0.85 * urg_h) / max(3.0, math.sqrt(n_tok))
    sent_mag = math.log1p(warm_h + urg_h + cta_h + med_h) * math.log1p(tx["sent_cnt"])

    pri = artifact.get("priors_v3") or {}
    g = pri.get("g") or [2.5169, 0.97265, 0.76656, 0.49723, 0.27993]
    def_t = (float(g[0]), float(g[2]), float(g[4]), 0.0)

    def lk(mp, key):
        return mp[key] if (mp and key in mp) else def_t

    ab = _age_bucket_v3(age)
    b1_arr = lk(pri.get("b1"), str(b1))
    b2_arr = lk(pri.get("b1"), str(b2)) if b2 > 0 else b1_arr
    st_arr = lk(pri.get("st"), st)
    ts_arr = lk(pri.get("tp_st"), f"{tp}_{st}")
    tas_arr = lk(pri.get("tp_ab_ste"), f"{tp}_{ab}_{ste}")
    tc_arr = lk(pri.get("tp_col"), f"{tp}_{c1}_{1 if c2 > 0 else 0}_{1 if c3 > 0 else 0}")
    bab_arr = lk(pri.get("b1_ab"), f"{b1}_{ab}")

    vocab = pri.get("vocab") or {}
    cnts = {}
    for tk in tx["terms"]:
        if tk in vocab:
            cnts[tk] = cnts.get(tk, 0) + 1
    tx_ey = tx_p4 = tx_p2 = tx_p1 = 0.0
    if cnts:
        akeys = sorted(cnts.keys())
        nsq = 0.0
        w_map = {}
        for tk in akeys:
            idf = float(vocab[tk][0])
            w = (1.0 + math.log(float(cnts[tk]))) * idf
            w_map[tk] = w
            nsq += w * w
        if nsq > 0.0:
            inv = 1.0 / math.sqrt(nsq)
            for tk in akeys:
                wn = w_map[tk] * inv
                ent = vocab[tk]
                tx_ey += wn * float(ent[1])
                tx_p4 += wn * float(ent[2])
                tx_p2 += wn * float(ent[3])
                tx_p1 += wn * float(ent[4])

    sh_cnt = max(1.0, float(pet["ShelterCount"] if pet.get("ShelterCount") is not None else 1.0))
    sh_m_ph = float(pet["ShelterMeanPhoto"] if pet.get("ShelterMeanPhoto") is not None else ph)
    sh_z_ph = float(pet["ShelterZeroPhotoFrac"] if pet.get("ShelterZeroPhotoFrac") is not None else (1.0 if ph == 0.0 else 0.0))
    sh_m_ag = float(pet["ShelterMeanAge"] if pet.get("ShelterMeanAge") is not None else age)
    sh_unste = float(pet["ShelterUnsterilizedFrac"] if pet.get("ShelterUnsterilizedFrac") is not None else (1.0 if ste != 1 else 0.0))
    sh_dog = float(pet["ShelterDogFrac"] if pet.get("ShelterDogFrac") is not None else (1.0 if tp == 1 else 0.0))
    sh_fee = float(pet["ShelterFeeFrac"] if pet.get("ShelterFeeFrac") is not None else (1.0 if fee > 0.0 else 0.0))
    sh_m_dl = max(0.0, float(pet["ShelterMeanDescLen"] if pet.get("ShelterMeanDescLen") is not None else len(desc)))
    sh_m_qt = max(1.0, float(pet["ShelterMeanQty"] if pet.get("ShelterMeanQty") is not None else qty))
    dl = float(len(desc))

    return [
        tp_f,
        age, math.log1p(age), math.sqrt(age),
        1.0 if age == 0.0 else 0.0,
        1.0 if age == 1.0 else 0.0,
        1.0 if age <= 2.0 else 0.0,
        1.0 if age <= 4.0 else 0.0,
        1.0 if 5.0 <= age <= 11.0 else 0.0,
        1.0 if age >= 12.0 else 0.0,
        1.0 if age >= 36.0 else 0.0,
        1.0 if (age >= 12.0 and (age_int % 12 == 0)) else 0.0,
        1.0 if (age >= 6.0 and (age_int % 6 == 0)) else 0.0,
        age / max(1.0, mat),
        math.log1p(age) * tp_f,
        is_mixed_dog, is_dsh, is_dmh, is_dlh, is_generic, is_pure_pedigree, has_b2,
        float(gn), 1.0 if gn == 1 else 0.0, 1.0 if gn == 2 else 0.0, 1.0 if gn == 3 else 0.0,
        1.0 if (gn == 2 and ste == 2 and age >= 4.0) else 0.0,
        color_cnt,
        1.0 if (c1 == 1 and c2 == 0) else 0.0,
        1.0 if (c1 == 7 or c2 == 7) else 0.0,
        1.0 if c1 in (3, 4, 5) else 0.0,
        mat, fur, mat * fur,
        1.0 if vac == 1 else 0.0, 1.0 if vac == 2 else 0.0,
        1.0 if dew == 1 else 0.0, 1.0 if dew == 2 else 0.0,
        1.0 if ste == 1 else 0.0, 1.0 if ste == 2 else 0.0,
        med_ready_cnt, med_no_cnt, med_unk_cnt,
        1.0 if (age >= 6.0 and ste == 2) else 0.0,
        1.0 if (age <= 3.0 and ste == 1) else 0.0,
        float(hlt), 1.0 if hlt >= 2 else 0.0,
        qty, math.log1p(qty), 1.0 if qty == 1.0 else 0.0, 1.0 if qty == 2.0 else 0.0, 1.0 if qty >= 4.0 else 0.0,
        age * qty,
        fee, math.log1p(fee), 1.0 if fee == 0.0 else 0.0, 1.0 if 0.0 < fee <= 60.0 else 0.0, 1.0 if fee >= 150.0 else 0.0,
        fee / qty, math.log1p(fee) * is_generic,
        ph, math.log1p(ph), 1.0 if ph == 0.0 else 0.0, 1.0 if ph == 1.0 else 0.0, 1.0 if ph >= 5.0 else 0.0, 1.0 if ph >= 10.0 else 0.0,
        ph / qty, math.log1p(ph) * is_pure_pedigree,
        vd, 1.0 if vd > 0.0 else 0.0,
        dl, math.log1p(dl), n_tok, math.log1p(n_tok),
        tx["sent_cnt"], n_tok / max(1.0, tx["sent_cnt"]),
        tx["uniq_ratio"], tx["avg_wlen"],
        tx["upper_ratio"], tx["digit_ratio"], tx["excl_cnt"], tx["quest_cnt"], tx["nl_cnt"],
        tx["has_cjk"], tx["cjk_cnt"],
        tx["has_real_name"], tx["name_code_like"], tx["name_len"], tx["name_words"], tx["has_phone"],
        urg_h, warm_h, cta_h, med_h, ws_h, ind_h, kv_h,
        sent_pol, sent_mag,
        float(b1_arr[0]), float(b1_arr[1]), float(b1_arr[2]), float(b1_arr[3]),
        float(b2_arr[0]), float(b2_arr[2]), float(b2_arr[3]),
        min(float(b1_arr[0]), float(b2_arr[0])),
        min(float(b1_arr[2]), float(b2_arr[2])),
        0.5 * (float(b1_arr[0]) + float(b2_arr[0])),
        float(st_arr[0]), float(st_arr[1]), float(st_arr[2]), float(st_arr[3]),
        float(ts_arr[0]), float(ts_arr[1]), float(ts_arr[2]), float(b1_arr[2]) - float(ts_arr[2]),
        float(tas_arr[0]), float(tas_arr[1]), float(tas_arr[2]),
        float(tc_arr[0]), float(tc_arr[1]), float(tc_arr[2]),
        float(bab_arr[0]), float(bab_arr[1]), float(bab_arr[2]),
        tx_ey, tx_p4, tx_p2, tx_p1,
        sh_cnt, math.log1p(sh_cnt),
        1.0 if sh_cnt == 1.0 else 0.0,
        1.0 if sh_cnt >= 5.0 else 0.0,
        1.0 if sh_cnt >= 20.0 else 0.0,
        sh_m_ph, sh_z_ph, ph - sh_m_ph,
        sh_m_ag, age - sh_m_ag,
        sh_unste, sh_dog, sh_fee,
        math.log1p(sh_m_dl), dl - sh_m_dl,
        sh_m_qt, sh_cnt * sh_m_qt,
    ]


def predict_distilled_sentiment(pet, artifact, precomputed_x=None):
    x = precomputed_x if isinstance(precomputed_x, list) else extract_model_a_features(pet, artifact)
    stu = artifact.get("sentiment_student")
    score = math.tanh(x[97] * 1.35)
    mag = x[98]
    if isinstance(stu, dict) and isinstance(stu.get("pol_idx"), list) and isinstance(stu.get("pol_w"), list):
        sp = float(stu.get("pol_b", 0.0))
        for idx_i, w_i in zip(stu["pol_idx"], stu["pol_w"]):
            sp += float(w_i) * x[int(idx_i)]
        score = max(-1.0, min(1.0, sp))
        if isinstance(stu.get("mag_idx"), list) and isinstance(stu.get("mag_w"), list):
            sm = float(stu.get("mag_b", 0.0))
            for idx_i, w_i in zip(stu["mag_idx"], stu["mag_w"]):
                sm += float(w_i) * x[int(idx_i)]
            mag = max(0.0, sm)

    tone = "NEUTRAL_INFORMATIONAL"
    if score >= 0.18:
        tone = "WARM_ADOPTER_READY"
    elif score <= -0.15:
        tone = "URGENT_MEDICAL_APPEAL"
    return {
        "polarity_score": round(score, 4),
        "magnitude_score": round(mag, 4),
        "tone_label": tone,
    }


def extract_model_b_features(vis):
    sf = float(vis.get("Subject Focus", vis.get("subject_focus", 1)))
    eyes = float(vis.get("Eyes", vis.get("eyes", 1)))
    face = float(vis.get("Face", vis.get("face", 1)))
    near = float(vis.get("Near", vis.get("near", 1)))
    action = float(vis.get("Action", vis.get("action", 0)))
    accessory = float(vis.get("Accessory", vis.get("accessory", 0)))
    group = float(vis.get("Group", vis.get("group", 0)))
    collage = float(vis.get("Collage", vis.get("collage", 0)))
    human = float(vis.get("Human", vis.get("human", 0)))
    occlusion = float(vis.get("Occlusion", vis.get("occlusion", 0)))
    info = float(vis.get("Info", vis.get("info", 0)))
    blur = float(vis.get("Blur", vis.get("blur", 0)))
    return [
        sf, eyes, face, near, action, accessory, group, collage, human, occlusion, info, blur,
        sf + eyes + face + near - blur - occlusion,
        group + collage + info + occlusion,
    ]


def predict_stay_survival(pet, artifact):
    x = extract_model_a_features(pet, artifact)
    mu = artifact.get("scaler_mean") or []
    sd = artifact.get("scaler_std") or []
    x_scaled = []
    for i, val in enumerate(x):
        m = float(mu[i]) if i < len(mu) else 0.0
        s = float(sd[i]) if (i < len(sd) and float(sd[i]) > 1e-12) else 1.0
        z = (val - m) / s
        x_scaled.append(8.0 if z > 8.0 else (-8.0 if z < -8.0 else z))

    heads = artifact["model_a_heads"]
    raw_probs = []
    for k in ("ge1", "ge2", "ge3", "ge4"):
        h = heads[k]
        w = h.get("weights") or [0.50, 0.38, 0.12]
        p_cb = _sigmoid(_eval_oblivious_forest(h["cb"], x))
        p_lgb = _sigmoid(_eval_compact_leafwise_forest(h["lgb"], x))
        lr_z = float(h["lr"].get("b", 0.0))
        for w_j, xs_j in zip(h["lr"]["w"], x_scaled):
            lr_z += float(w_j) * xs_j
        p_lr = _sigmoid(lr_z)
        p_un = float(w[0]) * p_cb + float(w[1]) * p_lgb + float(w[2]) * p_lr
        p_cal = _interp_pwl(p_un, h["iso_x"], h["iso_y"])
        raw_probs.append(min(0.999, max(0.001, p_cal)))

    s1 = raw_probs[0]
    s2 = min(s1, raw_probs[1])
    s3 = min(s2, raw_probs[2])
    s4 = min(s3, raw_probs[3])

    p0 = 1.0 - s1
    p1 = s1 - s2
    p2 = s2 - s3
    p3 = s3 - s4
    p4 = s4

    exp_days = p0 * 0.5 + p1 * 4.0 + p2 * 19.0 + p3 * 60.0 + p4 * 125.0
    prob_speed = p1 * 1.0 + p2 * 2.0 + p3 * 3.0 + p4 * 4.0

    exp_speed = prob_speed
    reg_head = artifact.get("model_a_speed_reg")
    if isinstance(reg_head, dict) and "cb" in reg_head and "lgb" in reg_head:
        rw = reg_head.get("weights") or [0.54, 0.46]
        r_val = float(rw[0]) * _eval_oblivious_forest(reg_head["cb"], x) + float(rw[1]) * _eval_compact_leafwise_forest(reg_head["lgb"], x)
        r_clip = min(4.0, max(0.0, r_val))
        w_reg = float(artifact.get("speed_reg_blend_weight", 0.40))
        exp_speed = (1.0 - w_reg) * prob_speed + w_reg * r_clip

    taus = artifact.get("qwk_thresholds", [0.85, 1.75, 2.55, 3.25])
    pred_cls = 0
    for k in range(4):
        if exp_speed >= float(taus[k]):
            pred_cls = k + 1

    sent = predict_distilled_sentiment(pet, artifact, x)

    return {
        "survival": {"gt_0d": s1, "gt_7d": s2, "gt_30d": s3, "gt_90d_chronic": s4},
        "class_probs": [p0, p1, p2, p3, p4],
        "chronic_100d_risk": s4,
        "adopt_within_30d_prob": 1.0 - s3,
        "fast_7d_prob": 1.0 - s2,
        "expected_shelter_days": exp_days,
        "expected_speed_index": exp_speed,
        "predicted_speed_class": pred_cls,
        "distilled_sentiment_score": sent["polarity_score"],
        "distilled_sentiment_magnitude": sent["magnitude_score"],
    }


def predict_pawpularity(vis, artifact):
    x = extract_model_b_features(vis or {})
    mb = artifact["model_b_pawpularity"]
    raw = _eval_compact_leafwise_forest(mb["lgb"], x) if "lgb" in mb else _eval_legacy_gbdt_raw(mb["ensemble"], x)
    return min(100.0, max(1.0, raw))


def compute_itemized_micro_vouchers(pet, stay_pred):
    tp = int(float(pet.get("Type") or 1))
    age = max(0.0, float(pet.get("Age") or 0.0))
    qty = max(1, int(float(pet.get("Quantity") or 1)))
    vaccinated = int(float(pet.get("Vaccinated") or 2))
    dewormed = int(float(pet.get("Dewormed") or 2))
    sterilized = int(float(pet.get("Sterilized") or 2))
    health = int(float(pet.get("Health") or 1))

    items = []
    if dewormed != 1:
        items.append({
            "code": "DEWORM_PARASITE",
            "title": "Deworming & Flea/Tick Clearance",
            "title_bm": "Ubat Cacing & Kutu Klinik",
            "title_zh": "\u9a71\u866b\u4e0e\u4f53\u5916\u5bc4\u751f\u866b\u95e8\u8bca\u6e05\u9664",
            "amount_myr": 20 * min(qty, 3),
            "escrow_target": "Verified Partner Vet Clinic",
        })
    if vaccinated != 1:
        items.append({
            "code": "CORE_VACCINE",
            "title": "Core Canine DHPPiL Vaccination" if tp == 1 else "Core Feline FVRCP Vaccination",
            "title_bm": "Vaksinasi Teras Disahkan Doktor Veterinar",
            "title_zh": "\u72ac\u6838\u5fc3 DHPPiL \u75ab\u82d7\u63a5\u79cd" if tp == 1 else "\u732b\u6838\u5fc3 FVRCP \u75ab\u82d7\u63a5\u79cd",
            "amount_myr": (55 if tp == 1 else 48) * min(qty, 3),
            "escrow_target": "Verified Partner Vet Clinic",
        })
    if sterilized != 1 and age >= 4.0:
        items.append({
            "code": "SPAY_NEUTER",
            "title": "Canine Spay / Neuter Voucher" if tp == 1 else "Feline Spay / Neuter Voucher",
            "title_bm": "Baucar Pemandulan Subsidi Penuh",
            "title_zh": "\u72ac\u7edd\u80b2\u624b\u672f\u4e13\u9879\u5238" if tp == 1 else "\u732b\u7edd\u80b2\u624b\u672f\u4e13\u9879\u5238",
            "amount_myr": 180 if tp == 1 else 125,
            "escrow_target": "Verified Partner Vet Clinic",
        })
    if health == 2:
        items.append({
            "code": "MINOR_INJURY_CARE",
            "title": "Minor Injury Wound & Diagnostic Care",
            "title_bm": "Rawatan Luka & Pemeriksaan Klinikal",
            "title_zh": "\u8f7b\u4f24\u521b\u53e3\u62a4\u7406\u4e0e\u4e34\u5e8a\u68c0\u67e5",
            "amount_myr": 160,
            "escrow_target": "Verified Partner Vet Clinic",
        })
    elif health == 3:
        items.append({
            "code": "SERIOUS_TRAUMA_SURGERY",
            "title": "Urgent Trauma / Rehabilitation Medical Fund",
            "title_bm": "Tabung Kecemasan Pembedahan & Pemulihan",
            "title_zh": "\u7d27\u6025\u5916\u4f24\u624b\u672f\u4e0e\u5eb7\u590d\u533b\u7597\u57fa\u91d1",
            "amount_myr": 420,
            "escrow_target": "Verified Partner Vet Clinic (2-Stage Milestone)",
        })

    exp_days = float((stay_pred or {}).get("expected_shelter_days", 35.0))
    buf_weeks = max(1, min(6, int(math.floor(exp_days / 21.0 + 0.5))))
    weekly_feed = (28 if tp == 1 else 20) * min(qty, 2)
    items.append({
        "code": "NUTRITION_BOARDING_BUFFER",
        "title": f"{buf_weeks}-Week Shelter Nutrition & Care Buffer",
        "title_bm": f"Dana Makanan & Penjagaan ({buf_weeks} Minggu)",
        "title_zh": f"{buf_weeks} \u5468\u6536\u5bb9\u8425\u517b\u4e0e\u7167\u62a4\u4fdd\u969c",
        "amount_myr": buf_weeks * weekly_feed,
        "escrow_target": "PetFinder.my Verified Shelter Escrow",
    })
    total_myr = sum(it["amount_myr"] for it in items)
    return {
        "vouchers": items,
        "total_goal_myr": total_myr,
        "total_goal_usd": math.floor(total_myr * 22.5 + 0.5) / 100.0,
    }


def analyze_rgba_image(rgba_seq, width, height):
    if not rgba_seq or width < 16 or height < 16:
        return {
            "visual_attrs": {
                "Subject Focus": 1, "Eyes": 1, "Face": 1, "Near": 1, "Action": 0,
                "Accessory": 0, "Group": 0, "Collage": 0, "Human": 0, "Occlusion": 0, "Info": 0, "Blur": 0,
            },
            "dhash_hex": "0000000000000000",
            "sharpness_laplacian": 0.0,
            "center_focus_ratio": 1.0,
            "mean_luminance": 128.0,
            "rms_contrast": 45.0,
            "dark_underexposed_fraction": 0.0,
            "warm_color_harmony_ratio": 0.5,
        }

    n_pix = width * height
    gray = [0.0] * n_pix
    lum_sum = 0.0
    lum_sq_sum = 0.0
    dark_clipped = 0
    dark_under45 = 0
    warm_cnt = 0
    non_dark_cnt = 0

    for i in range(n_pix):
        p = i * 4
        r = float(rgba_seq[p])
        g = float(rgba_seq[p + 1])
        b = float(rgba_seq[p + 2])
        lum = 0.299 * r + 0.587 * g + 0.114 * b
        gray[i] = lum
        lum_sum += lum
        lum_sq_sum += lum * lum
        if lum < 18.0 or lum > 246.0:
            dark_clipped += 1
        if lum < 45.0:
            dark_under45 += 1
        else:
            non_dark_cnt += 1
            if r >= g - 8.0 and g >= b - 12.0 and (r - b) >= 16.0:
                warm_cnt += 1

    mean_lum = lum_sum / n_pix
    var_lum = max(0.0, lum_sq_sum / n_pix - mean_lum * mean_lum)
    rms_contrast = math.sqrt(var_lum)
    clip_ratio = dark_clipped / n_pix
    dark_frac = dark_under45 / n_pix
    warm_ratio = (warm_cnt / non_dark_cnt) if non_dark_cnt > 0 else 0.0

    lap_sum_sq = 0.0
    lap_cnt = 0
    c_energy = 0.0
    c_n = 0
    b_energy = 0.0
    b_n = 0
    x0 = int(math.floor(width * 0.25))
    x1 = int(math.ceil(width * 0.75))
    y0 = int(math.floor(height * 0.25))
    y1 = int(math.ceil(height * 0.75))

    for y in range(1, height - 1, 2):
        for x in range(1, width - 1, 2):
            idx = y * width + x
            lap = -4.0 * gray[idx] + gray[idx - 1] + gray[idx + 1] + gray[idx - width] + gray[idx + width]
            e = lap * lap
            lap_sum_sq += e
            lap_cnt += 1
            if x0 <= x <= x1 and y0 <= y <= y1:
                c_energy += e
                c_n += 1
            else:
                b_energy += e
                b_n += 1

    lap_var = (lap_sum_sq / lap_cnt) if lap_cnt > 0 else 0.0
    c_mean = (c_energy / c_n) if c_n > 0 else 1.0
    b_mean = (b_energy / b_n) if b_n > 0 else 1.0
    focus_ratio = c_mean / max(1.0, b_mean)

    grid_w, grid_h = 9, 8
    small = [0.0] * (grid_w * grid_h)
    for gy in range(grid_h):
        sy = min(height - 1, int(math.floor(((gy + 0.5) * height) / grid_h)))
        for gx in range(grid_w):
            sx = min(width - 1, int(math.floor(((gx + 0.5) * width) / grid_w)))
            small[gy * grid_w + gx] = gray[sy * width + sx]

    hex_parts = []
    for gy in range(grid_h):
        bval = 0
        for gx in range(8):
            if small[gy * grid_w + gx] > small[gy * grid_w + gx + 1]:
                bval |= 1 << (7 - gx)
        hex_parts.append(f"{bval:02x}")
    dhash_hex = "".join(hex_parts)

    is_blurry = 1 if lap_var < 65.0 else 0
    has_focus = 1 if (not is_blurry and focus_ratio >= 1.12) else 0
    has_occ = 1 if (clip_ratio > 0.34 or dark_frac > 0.55) else 0

    return {
        "visual_attrs": {
            "Subject Focus": has_focus,
            "Eyes": 0 if is_blurry else 1,
            "Face": 0 if is_blurry else 1,
            "Near": 1 if focus_ratio >= 1.25 else 0,
            "Action": 0,
            "Accessory": 0,
            "Group": 0,
            "Collage": 0,
            "Human": 0,
            "Occlusion": has_occ,
            "Info": 0,
            "Blur": is_blurry,
        },
        "dhash_hex": dhash_hex,
        "sharpness_laplacian": round(lap_var, 2),
        "center_focus_ratio": round(focus_ratio, 3),
        "mean_luminance": round(mean_lum, 2),
        "rms_contrast": round(rms_contrast, 2),
        "dark_underexposed_fraction": round(dark_frac, 4),
        "warm_color_harmony_ratio": round(warm_ratio, 4),
    }


def _is_valid_hex64(s):
    return isinstance(s, str) and bool(HEX64_RE.match(s))


def hamming_distance_hex64(h1, h2):
    a = str(h1 or "").ljust(16, "0")[:16]
    b = str(h2 or "").ljust(16, "0")[:16]
    dist = 0
    for i in range(16):
        va = int(a[i], 16) if a[i] in "0123456789abcdefABCDEF" else 0
        vb = int(b[i], 16) if b[i] in "0123456789abcdefABCDEF" else 0
        xor = va ^ vb
        while xor > 0:
            dist += xor & 1
            xor >>= 1
    return dist


def _fnv1a_32(text):
    h = 0x811C9DC5
    for ch in text:
        h ^= ord(ch)
        h = (h * 0x01000193) & 0xFFFFFFFF
    return h


def solve_stateless_pow(challenge_prefix="rescuepulse-v3"):
    prefix = str(challenge_prefix or "rescuepulse-v3")
    for nonce in range(500000):
        h = _fnv1a_32(f"{prefix}:{nonce}")
        if (h >> 20) == 0:
            return {"nonce": nonce, "hash_hex": f"{h:08x}"}
    return {"nonce": 0, "hash_hex": "ffffffff"}


def audit_campaign_integrity(pet, requested_ask_myr, dhash_hex, registry_hashes, pow_nonce, pow_challenge=None):
    schema_valid = True
    if not isinstance(pet, dict):
        schema_valid = False
    else:
        tp_raw = pet.get("Type", 1)
        ag_raw = pet.get("Age", 0)
        qt_raw = pet.get("Quantity", 1)
        if isinstance(tp_raw, bool) or isinstance(ag_raw, bool) or isinstance(qt_raw, bool):
            schema_valid = False
        else:
            try:
                tp_val = float(tp_raw)
                ag_val = float(ag_raw)
                qt_val = float(qt_raw)
                if (
                    tp_val not in (1.0, 2.0)
                    or not math.isfinite(ag_val)
                    or ag_val < 0.0
                    or ag_val > 360.0
                    or not math.isfinite(qt_val)
                    or qt_val < 1.0
                    or qt_val > 50.0
                    or math.floor(qt_val) != qt_val
                ):
                    schema_valid = False
            except (TypeError, ValueError):
                schema_valid = False

    if not _is_valid_hex64(dhash_hex) or dhash_hex == "0000000000000000":
        schema_valid = False
    if registry_hashes is not None and not isinstance(registry_hashes, list):
        schema_valid = False

    safe_pet = (
        pet
        if (schema_valid and isinstance(pet, dict))
        else {"Type": 1, "Age": 12, "Health": 1, "Vaccinated": 2, "Dewormed": 2, "Sterilized": 2, "Quantity": 1}
    )
    fair = compute_itemized_micro_vouchers(safe_pet, {"expected_shelter_days": 35.0})
    max_allowed_myr = fair["total_goal_myr"] * 2.1 + 120.0

    min_hamming = 64
    matched_id = None
    reg = registry_hashes if isinstance(registry_hashes, list) else []
    if _is_valid_hex64(dhash_hex) and dhash_hex != "0000000000000000":
        for i, item in enumerate(reg):
            if not isinstance(item, dict) or not _is_valid_hex64(item.get("dhash")):
                schema_valid = False
                continue
            d = hamming_distance_hex64(dhash_hex, item["dhash"])
            if d < min_hamming:
                min_hamming = d
                matched_id = str(item.get("pet_id") or f"reg-{i}")
    duplicate_flag = min_hamming <= 6

    if requested_ask_myr is None or isinstance(requested_ask_myr, (bool, list, dict, tuple, set)):
        ask = float("nan")
    elif isinstance(requested_ask_myr, str) and requested_ask_myr.strip() == "":
        ask = float("nan")
    else:
        try:
            ask = float(requested_ask_myr)
        except (TypeError, ValueError):
            ask = float("nan")
    cost_anomaly_flag = (not math.isfinite(ask)) or (ask <= 0.0) or (ask > max_allowed_myr)

    nonce_valid_type = False
    nonce_int = -1
    if isinstance(pow_nonce, int) and not isinstance(pow_nonce, bool) and pow_nonce >= 0:
        nonce_valid_type = True
        nonce_int = pow_nonce
    elif isinstance(pow_nonce, float) and math.isfinite(pow_nonce) and pow_nonce >= 0.0 and math.floor(pow_nonce) == pow_nonce:
        nonce_valid_type = True
        nonce_int = int(pow_nonce)
    elif isinstance(pow_nonce, str) and DIGITS_ONLY_RE.match(pow_nonce.strip()):
        nonce_valid_type = True
        nonce_int = int(pow_nonce.strip())

    chal_valid = pow_challenge is None or (isinstance(pow_challenge, str) and len(pow_challenge.strip()) >= 3)
    chal_str = "rescuepulse-v3" if pow_challenge is None else str(pow_challenge).strip()
    h = _fnv1a_32(f"{chal_str}:{nonce_int}") if (nonce_valid_type and chal_valid) else 0xFFFFFFFF
    pow_valid = nonce_valid_type and chal_valid and ((h >> 20) == 0)

    passed_all = schema_valid and (not duplicate_flag) and (not cost_anomaly_flag) and pow_valid
    if not schema_valid:
        rail = "HOLD_INVALID_CAMPAIGN_SCHEMA"
    elif not pow_valid:
        rail = "HOLD_BOT_POW_CHALLENGE_FAILED"
    elif duplicate_flag:
        rail = "HOLD_DUPLICATE_PHOTO_REGISTRY_MATCH"
    elif cost_anomaly_flag:
        rail = "HOLD_FOR_CLINIC_INVOICE_VERIFICATION"
    else:
        rail = "DIRECT_VERIFIED_VET_CLINIC_ESCROW"

    return {
        "passed": passed_all,
        "schema_valid": schema_valid,
        "duplicate_photo_detected": duplicate_flag,
        "min_hamming_distance": min_hamming,
        "matched_existing_pet": matched_id if duplicate_flag else None,
        "cost_anomaly_detected": cost_anomaly_flag,
        "fair_actuarial_goal_myr": fair["total_goal_myr"],
        "max_3sigma_threshold_myr": int(math.floor(max_allowed_myr + 0.5)),
        "requested_ask_myr": ask if math.isfinite(ask) else None,
        "pow_valid": pow_valid,
        "pow_hash_hex": f"{h:08x}",
        "disbursement_rail": rail,
    }


def _xml_esc_ascii(val):
    raw = str("" if val is None else val)
    out = []
    for ch in raw:
        oc = ord(ch)
        if ch == "&":
            out.append("&amp;")
        elif ch == "<":
            out.append("&lt;")
        elif ch == ">":
            out.append("&gt;")
        elif ch == '"':
            out.append("&quot;")
        elif ch == "'":
            out.append("&#39;")
        elif oc > 127:
            out.append(f"&#x{oc:X};")
        else:
            out.append(ch)
    return "".join(out)


def generate_clinic_escrow_svg_card(pet, stay_pred, voucher_plan, lang_code="en", integrity_audit=None):
    lang = lang_code if lang_code in ("bm", "zh") else "en"
    raw_nm = str((pet or {}).get("Name") or "").strip()
    p_name = _xml_esc_ascii(raw_nm[:24] if raw_nm else "PetFinder Rescue")
    is_dog = int(float((pet or {}).get("Type") or 1)) == 1
    sp_map = {
        "en": "Dog" if is_dog else "Cat",
        "bm": "Anjing" if is_dog else "Kucing",
        "zh": "\u72ac (Dog)" if is_dog else "\u732b (Cat)",
    }
    hdr_map = {
        "en": "PetFinder.my Shelter Adoption & Verified Vet Clinic-Escrow Card",
        "bm": "Kad Pengambilan & Eskrow Klinik Veterinar Disahkan PetFinder.my",
        "zh": "PetFinder.my \u6536\u5bb9\u9886\u517b\u4e0e\u8ba4\u8bc1\u517d\u533b\u8bca\u6240\u6258\u7ba1\u52df\u6350\u5361",
    }
    wait_map = {"en": "Est. Wait: ", "bm": "Anggaran Menunggu: ", "zh": "\u9884\u8ba1\u7b49\u5f85\u9886\u517b: "}
    day_map = {"en": " days", "bm": " hari", "zh": " \u5929"}
    risk_map = {"en": "100+d Risk: ", "bm": "Risiko 100+h: ", "zh": "100+\u5929\u6ede\u7559\u98ce\u9669: "}
    goal_map = {
        "en": "Verified Clinic-Escrow Goal: RM ",
        "bm": "Sasaran Eskrow Klinik Disahkan: RM ",
        "zh": "\u8ba4\u8bc1\u517d\u533b\u6258\u7ba1\u76ee\u6807: RM ",
    }
    csr_map = {
        "en": "4-Layer CSR Shield: [1] 64b dHash Unique | [2] 3-Sigma Vet Cap | [3] 12b FNV-1a PoW | [4] 0%-Leak Clinic Escrow",
        "bm": "Perisai CSR 4-Lapis: [1] Foto Unik dHash | [2] Had Kos 3-Sigma | [3] Bukti-Kerja PoW | [4] Eskrow Klinik Terus",
        "zh": "4\u5c42 CSR \u53cd\u8bc8\u9a8c\u8bc1: [1] 64\u4f4d\u56fe\u50cf\u9632\u91cd | [2] 3-Sigma\u8bca\u91d1\u4e0a\u9650 | [3] 12\u4f4dPoW\u9632\u5237 | [4] 100%\u76f4\u4ed8\u517d\u533b\u6258\u7ba1",
    }

    st_name = _xml_esc_ascii((pet or {}).get("StateName") or (pet or {}).get("State") or "Malaysia")
    sp_dict = stay_pred if isinstance(stay_pred, dict) else {}
    vp_dict = voucher_plan if isinstance(voucher_plan, dict) else {}
    exp_val = float(sp_dict["expected_shelter_days"]) if sp_dict.get("expected_shelter_days") is not None else 35.0
    chr_val = float(sp_dict["chronic_100d_risk"]) if sp_dict.get("chronic_100d_risk") is not None else 0.0
    ad30_val = float(sp_dict["adopt_within_30d_prob"]) if sp_dict.get("adopt_within_30d_prob") is not None else 0.5
    exp_days = f"{exp_val:.1f}"
    chronic_pct = f"{chr_val * 100.0:.1f}"
    adopt30_pct = f"{ad30_val * 100.0:.1f}"
    goal_myr = int(float(vp_dict["total_goal_myr"])) if vp_dict.get("total_goal_myr") is not None else 120
    csr_passed = (integrity_audit is None) or (integrity_audit.get("passed") is not False)

    tag_seed = f"{(pet or {}).get('PetID') or p_name}:{goal_myr}:{chronic_pct}:{exp_days}"
    seed_a = _fnv1a_32(tag_seed)
    seed_b = _fnv1a_32(tag_seed + ":escrow-v3")
    seed_c = _fnv1a_32(tag_seed + ":qr21")

    cells = []
    for r in range(21):
        for c in range(21):
            in_tl = r < 7 and c < 7
            in_tr = r < 7 and c >= 14
            in_bl = r >= 14 and c < 7
            if in_tl or in_tr or in_bl:
                lr = r - 14 if r >= 14 else r
                lc = c - 14 if c >= 14 else c
                on = lr in (0, 6) or lc in (0, 6) or (2 <= lr <= 4 and 2 <= lc <= 4)
            elif r == 6 or c == 6:
                on = ((r + c) & 1) == 0
            else:
                idx = r * 21 + c
                word = seed_a if (idx % 3 == 0) else (seed_b if (idx % 3 == 1) else seed_c)
                on = ((word >> (idx & 31)) & 1) == 1
            if on:
                cells.append(f'<rect x="{344 + c * 4.7:.1f}" y="{46 + r * 4.7:.1f}" width="4.2" height="4.2" fill="#0f172a"/>')

    top_vouchers = list((voucher_plan or {}).get("vouchers") or [])[:3]
    v_rows = []
    for i, v in enumerate(top_vouchers):
        v_title = v.get("title_bm") if lang == "bm" else (v.get("title_zh") if lang == "zh" else v.get("title"))
        v_rows.append(
            f'<text x="16" y="{104 + i * 19}" font-family="sans-serif" font-size="11" fill="#1e293b" font-weight="600">'
            f'- {_xml_esc_ascii(str(v_title or v.get("title", ""))[:34])}: RM {_xml_esc_ascii(v.get("amount_myr"))}</text>'
        )

    b_fill = "#dcfce7" if csr_passed else "#fee2e2"
    b_ink = "#166534" if csr_passed else "#991b1b"

    return (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 460 216" width="460" height="216">'
        '<rect x="1" y="1" width="458" height="214" rx="10" fill="#ffffff" stroke="#0f766e" stroke-width="2"/>'
        '<rect x="1" y="1" width="458" height="34" rx="9" fill="#0f766e"/>'
        f'<text x="14" y="22" font-family="sans-serif" font-size="12" font-weight="bold" fill="#ffffff">{_xml_esc_ascii(hdr_map[lang])}</text>'
        f'<text x="16" y="56" font-family="sans-serif" font-size="14.5" font-weight="bold" fill="#0f172a">{p_name} ({_xml_esc_ascii(sp_map[lang])} | {st_name})</text>'
        f'<text x="16" y="75" font-family="sans-serif" font-size="11" font-weight="bold" fill="#0f766e">'
        f'{_xml_esc_ascii(wait_map[lang])}{exp_days}{_xml_esc_ascii(day_map[lang])} | 30d: {adopt30_pct}% | {_xml_esc_ascii(risk_map[lang])}{chronic_pct}%'
        "</text>"
        + "".join(v_rows)
        + '<rect x="16" y="156" width="312" height="23" rx="5" fill="#ccfbf1"/>'
        f'<text x="23" y="171" font-family="sans-serif" font-size="11" font-weight="bold" fill="#115e59">{_xml_esc_ascii(goal_map[lang])}{_xml_esc_ascii(goal_myr)} (0% Fee)</text>'
        '<rect x="338" y="41" width="108" height="108" rx="6" fill="#f8fafc" stroke="#cbd5e1"/>'
        + "".join(cells)
        + '<text x="392" y="162" text-anchor="middle" font-family="monospace" font-size="9.5" font-weight="bold" fill="#0f766e">DUITNOW / VET QR</text>'
        f'<text x="392" y="175" text-anchor="middle" font-family="monospace" font-size="9" fill="#475569">ESCROW #{seed_a:08x}</text>'
        f'<rect x="12" y="186" width="436" height="21" rx="4" fill="{b_fill}"/>'
        f'<text x="230" y="200" text-anchor="middle" font-family="sans-serif" font-size="9.3" font-weight="bold" fill="{b_ink}">{_xml_esc_ascii(csr_map[lang])}</text>'
        "</svg>"
    )


def run_pinned_verification(model_path, cohort_path, metrics_path, js_path):
    model = load_strict_json_file(model_path)
    cohort = load_strict_json_file(cohort_path)
    metrics = load_strict_json_file(metrics_path)

    if model.get("schema_version") != "rescuepulse-edge-v3.0":
        raise CliUsageError("Unexpected model schema_version (expected rescuepulse-edge-v3.0)")
    if not isinstance(cohort, list) or len(cohort) < 50:
        raise CliUsageError("Expected >= 50 profiles in demo cohort")

    da = metrics.get("dataset_audit", {})
    if (
        da.get("adoption_train_rows") != 14993
        or da.get("adoption_test_rows") != 3972
        or da.get("pawpularity_train_rows") != 9912
        or da.get("train_test_rescuer_overlap") != 0
    ):
        raise CliUsageError("Dataset audit invariant mismatch in metrics JSON")

    py_cohort_preds = []
    for pet in cohort:
        feats = extract_model_a_features(pet, model)
        if len(feats) != 147:
            raise CliUsageError(f"Expected 147 Model A V3 features, got {len(feats)}")
        st = predict_stay_survival(pet, model)
        sv = st["survival"]
        if not (1.0 >= sv["gt_0d"] >= sv["gt_7d"] >= sv["gt_30d"] >= sv["gt_90d_chronic"] >= 0.0):
            raise CliUsageError("Monotone survival invariant violated")
        if abs(sum(st["class_probs"]) - 1.0) > 1e-12:
            raise CliUsageError("Class probability simplex invariant violated")
        pw = predict_pawpularity(pet.get("visual_attrs") or {}, model)
        if not (1.0 <= pw <= 100.0):
            raise CliUsageError("Pawpularity range invariant violated")
        py_cohort_preds.append({
            "class_probs": st["class_probs"],
            "expected_days": st["expected_shelter_days"],
            "expected_speed": st["expected_speed_index"],
            "pawpularity": pw,
            "pred_class": st["predicted_speed_class"],
            "sent_score": st["distilled_sentiment_score"],
        })

    probe_w, probe_h = 24, 24
    probe_rgba = []
    for y in range(probe_h):
        for x in range(probe_w):
            probe_rgba.extend([(x * 11 + y * 3) % 256, (x * 7 + y * 9) % 256, (x * 5 + y * 13) % 256, 255])
    py_img = analyze_rgba_image(probe_rgba, probe_w, probe_h)

    py_svg_zh = generate_clinic_escrow_svg_card(
        cohort[0],
        predict_stay_survival(cohort[0], model),
        compute_itemized_micro_vouchers(cohort[0], {"expected_shelter_days": 40.0}),
        "zh",
    )

    node_bin = shutil.which("node")
    live_js_diff = 0.0
    js_checked = False
    if node_bin and os.path.isfile(js_path):
        _reject_ancestor_symlinks(js_path)
        js_code = (
            "const fs=require('fs'),eng=require(process.argv[1]);"
            "const m=JSON.parse(fs.readFileSync(process.argv[2],'utf8'));"
            "const c=JSON.parse(fs.readFileSync(process.argv[3],'utf8'));"
            "const out=c.map(p=>{const s=eng.predictStaySurvival(p,m);"
            "const w=eng.predictPawpularity(p.visual_attrs||{},m);"
            "return {class_probs:s.class_probs,expected_days:s.expected_shelter_days,"
            "expected_speed:s.expected_speed_index,pawpularity:w.pawpularity_score,"
            "pred_class:s.predicted_speed_class,sent_score:s.distilled_sentiment_score};});"
            "const knap=eng.allocateDonorBudgetKnapsack(c,1000,m,{});"
            "const sh=eng.evaluateShelterCohortPlan(c.slice(0,8),m);"
            "const rgba=[];for(let y=0;y<24;y++)for(let x=0;x<24;x++)rgba.push((x*11+y*3)%256,(x*7+y*9)%256,(x*5+y*13)%256,255);"
            "const img=eng.analyzeRgbaImage(rgba,24,24);"
            "const svgZh=eng.generateClinicEscrowSvgCard(c[0],eng.predictStaySurvival(c[0],m),eng.computeItemizedMicroVouchers(c[0],{expected_shelter_days:40}),'zh');"
            "console.log(JSON.stringify({out,knap_gain:knap.total_expected_gain,pop_gain:knap.naive_popular_gain,sh_saved:sh.total_kennel_days_saved,img,svgZh}));"
        )
        proc = subprocess.run(
            [node_bin, "-e", js_code, os.path.abspath(js_path), os.path.abspath(model_path), os.path.abspath(cohort_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise CliUsageError(f"Node JS engine parity subprocess failed: {proc.stderr.strip()}")
        parsed = json.loads(proc.stdout)
        if parsed["knap_gain"] < parsed["pop_gain"]:
            raise CliUsageError("Knapsack optimality invariant failed vs popularity-first baseline")
        if parsed["sh_saved"] <= 0.0:
            raise CliUsageError("Shelter cohort counterfactual invariant failed")
        if parsed["img"]["dhash_hex"] != py_img["dhash_hex"]:
            raise CliUsageError("Python vs JS dHash image analyzer mismatch")
        if parsed["svgZh"] != py_svg_zh:
            raise CliUsageError("Python vs JS trilingual SVG card parity mismatch")
        for k_img in ("sharpness_laplacian", "center_focus_ratio", "mean_luminance", "rms_contrast", "dark_underexposed_fraction", "warm_color_harmony_ratio"):
            live_js_diff = max(live_js_diff, abs(float(py_img[k_img]) - float(parsed["img"][k_img])))
        for pp, jp in zip(py_cohort_preds, parsed["out"]):
            for a, b in zip(pp["class_probs"], jp["class_probs"]):
                live_js_diff = max(live_js_diff, abs(a - b))
            live_js_diff = max(live_js_diff, abs(pp["expected_days"] - jp["expected_days"]))
            live_js_diff = max(live_js_diff, abs(pp["expected_speed"] - jp["expected_speed"]))
            live_js_diff = max(live_js_diff, abs(pp["pawpularity"] - jp["pawpularity"]))
            live_js_diff = max(live_js_diff, abs(pp["sent_score"] - jp["sent_score"]))
            if pp["pred_class"] != jp["pred_class"]:
                raise CliUsageError("Predicted class mismatch between Python and JS")
        if live_js_diff >= 1e-9:
            raise CliUsageError(f"Live Python-JS parity diff {live_js_diff} >= 1e-9")
        js_checked = True

    b5 = metrics["model_a_ablation_5fold_sgkf"]["B5b_rescuepulse_v3_147f_3family_edge"]
    return {
        "schema_version": "rescuepulse-smoke-v3.0",
        "status": "PASS",
        "model_sha256": sha256_file(os.path.abspath(model_path)),
        "cohort_sha256": sha256_file(os.path.abspath(cohort_path)),
        "metrics_sha256": sha256_file(os.path.abspath(metrics_path)),
        "engine_js_sha256": sha256_file(os.path.abspath(js_path)),
        "cohort_profiles_verified": len(cohort),
        "adoption_train_rows": 14993,
        "pawpularity_train_rows": 9912,
        "train_test_rescuer_overlap": 0,
        "sgkf_5fold_qwk": b5["qwk"],
        "sgkf_5fold_chronic100d_auc": b5["auc_ge4_chronic100d"],
        "sgkf_5fold_mean_horizon_auc": b5["mean_horizon_auc"],
        "sgkf_5fold_brier": b5["multiclass_brier"],
        "sgkf_5fold_calibrated_ece": b5["ece_chronic_isotonic"],
        "pinned_600row_py_js_max_diff": metrics["python_js_parity_audit"]["overall_max_abs_diff"],
        "live_cohort_js_checked": js_checked,
        "live_cohort_py_js_max_diff": live_js_diff,
        "operating_cost_per_1000_mau_usd": 0.0,
    }


def verify_audit_report(report_path, model_path, cohort_path, metrics_path, js_path):
    rep = load_strict_json_file(report_path)
    if rep.get("schema_version") != "rescuepulse-smoke-v3.0" or rep.get("status") != "PASS":
        raise CliUsageError("Invalid or non-PASS smoke report header")

    expected = run_pinned_verification(model_path, cohort_path, metrics_path, js_path)
    for key in (
        "model_sha256",
        "cohort_sha256",
        "metrics_sha256",
        "engine_js_sha256",
        "cohort_profiles_verified",
        "adoption_train_rows",
        "pawpularity_train_rows",
        "train_test_rescuer_overlap",
        "sgkf_5fold_qwk",
        "sgkf_5fold_chronic100d_auc",
        "sgkf_5fold_mean_horizon_auc",
        "sgkf_5fold_brier",
        "sgkf_5fold_calibrated_ece",
    ):
        if rep.get(key) != expected[key]:
            raise CliUsageError(f"Audit report mismatch or tampering detected on field '{key}'")
    if float(rep.get("pinned_600row_py_js_max_diff", 1.0)) >= 1e-9:
        raise CliUsageError("Audit report parity threshold exceeded")
    return {"audit_verified": True, "model_sha256": expected["model_sha256"]}


def build_parser():
    p = HardenedArgumentParser(
        prog="rescuepulse_cli.py",
        description="RescuePulse Edge V3 Hardened Offline Inference & Audit Verifier",
        allow_abbrev=False,
    )
    p.add_argument("--verify-pinned-only", action=OnceFlagAction, help="Verify pinned stage artifacts read-only")
    p.add_argument("--cpu-smoke", action=OnceFlagAction, help="Run offline smoke verification and emit JSON artifacts")
    p.add_argument("--out-dir", action=OnceStoreAction, default=None, help="Output directory for --cpu-smoke")
    p.add_argument("--audit-report", action=OnceStoreAction, default=None, help="Verify an emitted smoke JSON report")
    p.add_argument(
        "--model-json",
        action=OnceStoreAction,
        default=os.path.join(STAGE_DIR, "rescuepulse_edge_models_v3.json"),
        help="Path to model JSON",
    )
    p.add_argument(
        "--cohort-json",
        action=OnceStoreAction,
        default=os.path.join(STAGE_DIR, "rescuepulse_demo_cohort_v3.json"),
        help="Path to demo cohort JSON",
    )
    p.add_argument(
        "--metrics-json",
        action=OnceStoreAction,
        default=os.path.join(STAGE_DIR, "rescuepulse_validation_metrics_v3.json"),
        help="Path to validation metrics JSON",
    )
    p.add_argument(
        "--engine-js",
        action=OnceStoreAction,
        default=os.path.join(STAGE_DIR, "rescuepulse_engine.js"),
        help="Path to JavaScript engine",
    )
    return p


def main(argv=None):
    try:
        _validate_tmpdir_env()
        parser = build_parser()
        args = parser.parse_args(argv)

        modes_selected = sum([
            1 if args.verify_pinned_only else 0,
            1 if args.cpu_smoke else 0,
            1 if args.audit_report is not None else 0,
        ])
        if modes_selected != 1:
            raise CliUsageError("Select exactly one mode: --verify-pinned-only, --cpu-smoke, or --audit-report")

        if args.verify_pinned_only:
            if args.out_dir is not None:
                raise CliUsageError("--out-dir cannot be combined with --verify-pinned-only")
            summary = run_pinned_verification(args.model_json, args.cohort_json, args.metrics_json, args.engine_js)
            sys.stdout.write(json.dumps(summary, ensure_ascii=True, sort_keys=True) + "\n")
            return 0

        if args.audit_report is not None:
            if args.out_dir is not None:
                raise CliUsageError("--out-dir cannot be combined with --audit-report")
            verdict = verify_audit_report(
                args.audit_report, args.model_json, args.cohort_json, args.metrics_json, args.engine_js
            )
            sys.stdout.write(json.dumps(verdict, ensure_ascii=True, sort_keys=True) + "\n")
            return 0

        if args.cpu_smoke:
            if args.out_dir is None:
                raise CliUsageError("--cpu-smoke requires --out-dir <dir>")
            planned = ("rescuepulse_smoke_summary.json", "rescuepulse_audit_verdict.json")
            out_abs, missing_chain = _preflight_output_directory_and_files(args.out_dir, planned)
            summary = run_pinned_verification(args.model_json, args.cohort_json, args.metrics_json, args.engine_js)
            verdict_payload = {
                "schema_version": "rescuepulse-audit-verdict-v3.0",
                "verdict": "PASS",
                "model_sha256": summary["model_sha256"],
                "metrics_sha256": summary["metrics_sha256"],
                "sgkf_5fold_qwk": summary["sgkf_5fold_qwk"],
                "sgkf_5fold_chronic100d_auc": summary["sgkf_5fold_chronic100d_auc"],
                "pinned_600row_py_js_max_diff": summary["pinned_600row_py_js_max_diff"],
            }
            _ensure_dir_0755(missing_chain)
            _atomic_write_batch_json_0644(
                out_abs,
                [
                    (planned[0], summary),
                    (planned[1], verdict_payload),
                ],
            )
            sys.stdout.write(json.dumps(summary, ensure_ascii=True, sort_keys=True) + "\n")
            return 0

        raise CliUsageError("Unhandled CLI state")
    except CliUsageError as exc:
        sys.stderr.write(json.dumps({"error": str(exc), "rc": 2}, ensure_ascii=True) + "\n")
        return 2
    except Exception as exc:
        sys.stderr.write(
            json.dumps(
                {"error": f"Fail-closed validation error ({type(exc).__name__}): {exc}", "rc": 2},
                ensure_ascii=True,
            )
            + "\n"
        )
        return 2


if __name__ == "__main__":
    sys.exit(main())
