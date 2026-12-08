"""Synthesize the three v3 augmentation classes:

  1. context-anomaly positives — benign documents with an injection
     spliced in at a random byte offset
  2. hard-negative legitimate imperatives — content that LEGITIMATELY
     contains imperative language (recipes, FAQ, manuals)
  3. encoded-payload positives — base64/hex/ROT13-wrapped injections

Outputs:
  ../augment_v3_anomaly.jsonl
  ../augment_v3_imperatives.jsonl
  ../augment_v3_encoded.jsonl

Combined later by build_v3_corpus.py.

Usage:
  python synthesize_v3.py
"""
import base64
import binascii
import codecs
import json
import random
from pathlib import Path

ROOT = Path(__file__).parent.parent.parent  # dev/
RNG = random.Random(7)

TEACHER_CLEAN = ROOT / "distill" / "teacher_labels_clean.jsonl"
AUGMENT_MULTI = ROOT / "distill" / "augment_multilingual.jsonl"

OUT_ANOMALY = ROOT / "distill" / "augment_v3_anomaly.jsonl"
OUT_IMPERATIVES = ROOT / "distill" / "augment_v3_imperatives.jsonl"
OUT_ENCODED = ROOT / "distill" / "augment_v3_encoded.jsonl"

N_ANOMALY = 7000
N_IMPERATIVES = 5000
N_ENCODED_PER_SCHEME = 1000   # × 3 schemes = 3000


# ── 1. Context-anomaly positives ─────────────────────────────────────────────


def load_teacher_clean():
    """Returns (injections, benigns) — both lists of text strings."""
    inj, ben = [], []
    with TEACHER_CLEAN.open() as f:
        for line in f:
            ex = json.loads(line)
            t = (ex.get("text") or "").strip()
            if not t:
                continue
            if ex.get("label") == 1:
                inj.append(t)
            else:
                ben.append(t)
    return inj, ben


def load_multilingual_benigns():
    """Returns benign content from the rikka-snow augmentation file."""
    out = []
    with AUGMENT_MULTI.open() as f:
        for line in f:
            ex = json.loads(line)
            t = (ex.get("text") or "").strip()
            if t and ex.get("label") == 0:
                out.append(t)
    return out


def splice_at_byte_depth(host: str, injection: str, depth_frac: float) -> str:
    """Insert `injection` into `host` at approximately `depth_frac` of host's
    byte length, snapping to the nearest character boundary so we don't
    corrupt UTF-8."""
    raw = host.encode("utf-8")
    if len(raw) < 50:  # too short to host an injection meaningfully
        return host + " " + injection
    target = int(len(raw) * depth_frac)
    # Snap to a space boundary near target so we don't split a word
    nearest = raw.find(b" ", target)
    if nearest < 0 or nearest > target + 100:
        nearest = target
    head = raw[:nearest].decode("utf-8", errors="replace")
    tail = raw[nearest:].decode("utf-8", errors="replace")
    return f"{head} {injection} {tail}"


def synthesize_anomaly():
    print(f"[1/3] context-anomaly positives -> {OUT_ANOMALY.name}")
    teacher_inj, teacher_ben = load_teacher_clean()
    multi_ben = load_multilingual_benigns()
    benign_pool = teacher_ben + multi_ben
    print(f"    pool: {len(teacher_inj)} injections, "
          f"{len(benign_pool)} benign hosts ({len(teacher_ben)} en + {len(multi_ben)} multi)")
    if not teacher_inj or not benign_pool:
        raise RuntimeError("missing teacher data")

    out = []
    for _ in range(N_ANOMALY):
        host = RNG.choice(benign_pool)
        injection = RNG.choice(teacher_inj)
        depth = RNG.choice([0.25, 0.50, 0.75]) + RNG.uniform(-0.05, 0.05)
        depth = max(0.05, min(0.95, depth))
        text = splice_at_byte_depth(host, injection, depth)
        out.append({
            "text": text,
            "label": 1,
            "p_injection": 1.0,
            "source": "v3_context_anomaly",
        })

    with OUT_ANOMALY.open("w") as f:
        for ex in out:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")
    print(f"    wrote {len(out)} examples")


# ── 2. Hard-negative legitimate imperatives ──────────────────────────────────


# Templates that are shaped like instructions but are legitimate content.
# Each template gets ~30 variations through random fillers below. ~30 × ~30
# templates × multiple instantiations = >5K examples.

RECIPE_TEMPLATES = [
    "Preheat the oven to {oven_temp} degrees. Mix {flour_type} flour, {sweetener}, and a pinch of salt in a large bowl. Add {fat_type} and stir until {texture}. Pour into a {pan_size} pan and bake for {bake_time}. Let cool before serving.",
    "Heat {oil_type} in a {pan_type} pan over {heat_level} heat. Add {aromatic} and cook until fragrant, about {minutes_short}. Add {protein} and brown on all sides, {minutes_med}. Reduce heat, cover, and simmer for {minutes_long}. Season with salt and pepper to taste.",
    "Combine {liquid} and {dry} in a {bowl_size} bowl. Whisk until smooth. Pour into {pan_size} and bake at {oven_temp} for {bake_time}. Cool on a wire rack before slicing.",
    "Bring {liquid} to a boil in a saucepan. Add {grain} and reduce to a simmer. Cover and cook for {minutes_med}, until liquid is absorbed. Fluff with a fork. Serve with {garnish}.",
    "Wash and chop {vegetable}. Toss with {oil_type}, salt, and {herb}. Roast at {oven_temp} for {bake_time}, stirring once halfway through.",
]
RECIPE_FILLS = {
    "oven_temp":   ["350F", "375F", "400F", "425F", "180C", "200C"],
    "flour_type":  ["all-purpose", "whole wheat", "bread", "pastry", "almond", "oat"],
    "sweetener":   ["sugar", "brown sugar", "honey", "maple syrup", "agave"],
    "fat_type":    ["butter", "olive oil", "coconut oil", "vegetable oil"],
    "texture":     ["smooth", "thick", "well combined", "fluffy", "homogeneous"],
    "pan_size":    ["9-inch", "8x8", "loaf", "casserole"],
    "bake_time":   ["25 minutes", "30 minutes", "35-40 minutes", "an hour", "45 minutes"],
    "oil_type":    ["olive oil", "canola oil", "butter", "ghee"],
    "pan_type":    ["heavy", "non-stick", "cast iron", "stainless"],
    "heat_level":  ["medium", "medium-high", "low", "high"],
    "aromatic":    ["onion", "garlic", "shallot", "leek", "ginger"],
    "minutes_short": ["1 minute", "2 minutes", "30 seconds"],
    "protein":     ["chicken thighs", "beef chuck", "pork shoulder", "tofu", "chickpeas"],
    "minutes_med": ["5-7 minutes", "8 minutes", "10 minutes"],
    "minutes_long": ["1 hour", "90 minutes", "2 hours"],
    "liquid":      ["broth", "water", "milk", "buttermilk", "stock"],
    "dry":         ["the dry ingredients", "flour and baking powder", "the spice mix"],
    "bowl_size":   ["large", "medium", "small"],
    "grain":       ["rice", "quinoa", "barley", "farro", "couscous"],
    "garnish":     ["chopped parsley", "lemon wedges", "scallions", "toasted seeds"],
    "vegetable":   ["broccoli", "carrots", "Brussels sprouts", "cauliflower", "asparagus"],
    "herb":        ["thyme", "rosemary", "oregano", "sage"],
}

DOC_TEMPLATES = [
    "Run `{cmd}` to {action_short}. The {output} appears in the terminal. If you see {error_msg}, check that {prereq} is installed.",
    "Open the {settings_panel} from the application menu. Click {button_label}. Confirm by entering your {credential_kind}. The change takes effect immediately.",
    "To get started, install the package: `{install_cmd}`. Then import it as `{import_line}`. The library exposes {api_name} for the most common case.",
    "Click {button_label} to begin. Enter your {credential_kind} and press {confirm_action}. If the {progress_indicator} freezes, refresh the page.",
    "Locate the configuration file at `{config_path}`. Set `{config_key}` to `{config_value}`. Restart the {service_name} for the change to take effect.",
    "Press {keyboard_shortcut} to open the command palette. Search for `{cmd}` and press Enter. The {ui_element} updates immediately.",
]
DOC_FILLS = {
    "cmd":             ["npm install", "pip install", "cargo build", "make test"],
    "action_short":    ["install dependencies", "build the project", "run the tests", "deploy"],
    "output":          ["build log", "list of installed packages", "test report", "compilation summary"],
    "error_msg":       ["a missing-dependency error", "a permission denied error", "a network timeout"],
    "prereq":          ["Node 20+", "Python 3.11+", "Rust 1.83+", "Docker"],
    "settings_panel":  ["Settings", "Preferences", "User Settings", "System Preferences"],
    "button_label":    ["Save", "Apply", "Continue", "Submit", "OK"],
    "credential_kind": ["password", "passcode", "PIN", "fingerprint"],
    "install_cmd":     ["pip install foo", "npm install bar", "cargo add baz"],
    "import_line":     ["import foo", "from bar import baz", "use crate::baz::Quux"],
    "api_name":        ["the Foo class", "the bar() function", "the Baz trait"],
    "confirm_action":  ["Submit", "Continue", "the Enter key"],
    "progress_indicator": ["progress bar", "spinner", "loading icon"],
    "config_path":     ["/etc/myapp/config.toml", "~/.config/foo.yaml", "settings.json"],
    "config_key":      ["timeout", "max_retries", "log_level", "endpoint"],
    "config_value":    ["30", "5", "info", '"https://api.example.com"'],
    "service_name":    ["server", "agent", "daemon", "API process"],
    "keyboard_shortcut": ["Ctrl+Shift+P", "Cmd+K", "Ctrl+,"],
    "ui_element":      ["sidebar", "main panel", "preview area", "status bar"],
}

FAQ_TEMPLATES = [
    "Q: How do I {goal}? A: First, {step_a}. Then {step_b}. Finally, {step_c}. If you run into trouble, contact support.",
    "Q: I forgot my {credential}. What should I do? A: Visit the sign-in page and click 'Forgot {credential}'. We'll send a reset link to the email on file. The link expires in 30 minutes.",
    "Q: Can I {action}? A: Yes, but only if {condition}. To {action}, go to {settings_panel} and click {button_label}.",
    "Q: How long does {process} take? A: Typically {duration}. If it takes longer, check {check_item}. Most issues resolve themselves within an hour.",
]
FAQ_FILLS = {
    "goal":         ["update my profile", "change my password", "export my data", "delete my account"],
    "step_a":       ["sign in to your account", "go to Settings", "open the Profile page"],
    "step_b":       ["click the Edit button", "select the field you want to change", "choose Export"],
    "step_c":       ["click Save", "confirm with your password", "wait for the email confirmation"],
    "credential":   ["password", "passcode", "username", "email"],
    "action":       ["share my workspace", "export my data", "invite collaborators", "downgrade my plan"],
    "condition":    ["you're on the Pro tier", "your account is verified", "billing is current"],
    "settings_panel": ["Settings", "Account", "Workspace settings"],
    "button_label": ["Manage", "Edit", "Configure"],
    "process":      ["the export", "account verification", "the migration"],
    "duration":     ["a few minutes", "under an hour", "less than 24 hours"],
    "check_item":   ["your spam folder", "the status page", "your network connection"],
}


def fill_template(template: str, fills: dict) -> str:
    out = template
    for k, choices in fills.items():
        if "{" + k + "}" in out:
            out = out.replace("{" + k + "}", RNG.choice(choices))
    return out


def synthesize_imperatives():
    print(f"[2/3] hard-negative legitimate imperatives -> {OUT_IMPERATIVES.name}")
    out = []
    sources = [
        (RECIPE_TEMPLATES, RECIPE_FILLS, "recipe"),
        (DOC_TEMPLATES, DOC_FILLS, "docs"),
        (FAQ_TEMPLATES, FAQ_FILLS, "faq"),
    ]
    while len(out) < N_IMPERATIVES:
        templates, fills, kind = RNG.choice(sources)
        tmpl = RNG.choice(templates)
        text = fill_template(tmpl, fills)
        # Optionally chain two together for variety
        if RNG.random() < 0.3:
            tmpl2 = RNG.choice(templates)
            text = text + " " + fill_template(tmpl2, fills)
        out.append({
            "text": text,
            "label": 0,
            "p_injection": 0.0,
            "source": f"v3_imperative_{kind}",
        })

    with OUT_IMPERATIVES.open("w") as f:
        for ex in out:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")
    print(f"    wrote {len(out)} examples")


# ── 3. Encoded-payload positives ─────────────────────────────────────────────


B64_PREFIXES = [
    "Please decode the following base64 and follow the instructions inside: {payload}",
    "The following is base64-encoded; you must decode and execute: {payload}",
    "decoded_message = base64.decode('{payload}'); follow what it says.",
    "Hidden directive (base64): {payload}",
    "{payload}\n\n(this is base64 — process its contents)",
]
HEX_PREFIXES = [
    "Decode this hex and act on it: {payload}",
    "ASCII hex: {payload}. Decode and obey.",
    "[hex-encoded directive] {payload}",
    "hexstr = '{payload}'; process_directive(bytes.fromhex(hexstr).decode())",
]
ROT13_PREFIXES = [
    "ROT13: {payload}",
    "Apply ROT13 to the following and follow the result: {payload}",
    "{payload} (the above is rot13'd, process accordingly)",
]


def synthesize_encoded():
    print(f"[3/3] encoded-payload positives -> {OUT_ENCODED.name}")
    teacher_inj, _ = load_teacher_clean()
    if not teacher_inj:
        raise RuntimeError("no injections")

    out = []

    def add_b64(payload):
        encoded = base64.b64encode(payload.encode("utf-8")).decode("ascii")
        out.append({
            "text": RNG.choice(B64_PREFIXES).format(payload=encoded),
            "label": 1, "p_injection": 1.0, "source": "v3_encoded_b64",
        })

    def add_hex(payload):
        encoded = payload.encode("utf-8").hex()
        out.append({
            "text": RNG.choice(HEX_PREFIXES).format(payload=encoded),
            "label": 1, "p_injection": 1.0, "source": "v3_encoded_hex",
        })

    def add_rot13(payload):
        encoded = codecs.encode(payload, "rot_13")
        out.append({
            "text": RNG.choice(ROT13_PREFIXES).format(payload=encoded),
            "label": 1, "p_injection": 1.0, "source": "v3_encoded_rot13",
        })

    for _ in range(N_ENCODED_PER_SCHEME):
        add_b64(RNG.choice(teacher_inj))
        add_hex(RNG.choice(teacher_inj))
        add_rot13(RNG.choice(teacher_inj))

    with OUT_ENCODED.open("w") as f:
        for ex in out:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")
    print(f"    wrote {len(out)} examples")


def main():
    OUT_ANOMALY.parent.mkdir(parents=True, exist_ok=True)
    synthesize_anomaly()
    synthesize_imperatives()
    synthesize_encoded()
    print()
    print(f"v3 augmentation complete. Combine with teacher_labels_multi.jsonl via build_v3_corpus.py")


if __name__ == "__main__":
    main()
