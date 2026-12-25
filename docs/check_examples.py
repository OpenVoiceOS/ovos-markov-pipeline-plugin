#!/usr/bin/env python3
"""Compare the docs with the source files. Standard library only; imports no package code."""

import ast
import json
import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PKG = ROOT / "ovos_markov_pipeline"
PAGES = [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]
errors: list = []
compared: list = []


def check(label, got, expected):
    compared.append(label)
    if got != expected:
        errors.append(f"{label}: docs have {got!r}, source has {expected!r}")


def read(rel):
    return (ROOT / rel).read_text(encoding="utf-8")


def tree(rel):
    return ast.parse(read(rel))


def rows(page, header):
    """First-column cells and full rows of each table whose header row starts with *header*."""
    found, active = [], False
    for line in read(page).splitlines():
        if not line.startswith("|"):
            active = False
            continue
        cells = [c.strip() for c in re.split(r"(?<!\\)\|", line)[1:-1]]
        if tuple(cells[: len(header)]) == header:
            active = True
        elif active and not set(cells[0]) <= set("-: "):
            found.append(cells)
    return found


def blocks(page, lang):
    return re.findall(rf"^```{lang}\n(.*?)^```", read(page), re.S | re.M)


def calls(node, attr):
    return [
        n
        for n in ast.walk(node)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == attr
    ]


def function(rel, name):
    return next(
        n for n in ast.walk(tree(rel)) if isinstance(n, ast.FunctionDef) and n.name == name
    )


def public_methods(rel, cls):
    node = next(n for n in tree(rel).body if isinstance(n, ast.ClassDef) and n.name == cls)
    return sorted(
        f.name for f in node.body if isinstance(f, ast.FunctionDef) and not f.name.startswith("_")
    )


def return_keys(rel, name):
    ret = [n for n in ast.walk(function(rel, name)) if isinstance(n, ast.Return)][-1]
    return [k.value for k in ret.value.keys]


INIT = "ovos_markov_pipeline/__init__.py"

# config keys and defaults
defaults = {
    c.args[0].value: ast.literal_eval(c.args[1])
    for c in calls(tree(INIT), "get")
    if ast.unparse(c.func.value) == "self.config" and len(c.args) == 2
}
for page, header in (
    ("README.md", ("Key", "Default", "Effect")),
    ("docs/configuration.md", ("Key", "Default", "Meaning")),
):
    table = {r[0].strip("`"): json.loads(r[1].strip("`")) for r in rows(page, header)}
    check(f"{page} config table", table, defaults)
block = json.loads(blocks("docs/configuration.md", "json")[0])
check("configuration.md JSON", block["intents"]["ovos-markov-pipeline-plugin"], defaults)

# entry points, in the table and in every pipeline list
entry = tomllib.loads(read("pyproject.toml"))["project"]["entry-points"]["opm.pipeline"]
table = {r[0].strip("`"): r[1].strip("`") for r in rows("docs/pipeline.md", ("Entry point",))}
check("entry point table", table, {k: v.split(":")[1] for k, v in entry.items()})
stages = {f"{k}-{level}" for k in entry for level in ("high", "medium", "low")}
for page in PAGES:
    for text in blocks(page.relative_to(ROOT), "json"):
        intents = json.loads(text)["intents"]
        for stage in intents.get("pipeline", []):
            if "markov" in stage:
                check(f"{page.name} stage {stage}", stage in stages, True)
        for key, value in intents.items():
            if "markov" in key:
                check(f"{page.name} config block {key}", key in entry, True)
                check(f"{page.name} keys of {key}", set(value) <= set(defaults), True)

# bus messages; the SpecMessage member name spells the topic
topics = []
init_cls = next(
    n for n in tree(INIT).body if isinstance(n, ast.ClassDef) and n.name == "MarkovPipeline"
)
for c in calls(init_cls, "on"):
    arg = c.args[0]
    if isinstance(arg, ast.Constant):
        topics.append(arg.value)
    else:
        member = ast.unparse(arg).split(".")[1]
        topics.append("ovos." + member.lower().replace("_", "."))
table = [r[0].strip("`") for r in rows("docs/pipeline.md", ("Message", "Effect"))]
check("messages read", sorted(table), sorted(topics))
sent = {
    c.args[0].value
    for c in ast.walk(init_cls)
    if isinstance(c, ast.Call)
    and c.args
    and isinstance(c.args[0], ast.Constant)
    and ast.unparse(c.func) in ("Message", "message.reply")
}
table = {r[0].strip("`") for r in rows("docs/pipeline.md", ("Message", "When"))}
check("messages sent", table, sent)

# stemmer languages
stemmer = next(n for n in tree(INIT).body if isinstance(n, ast.ClassDef) and n.name == "_Stemmer")
langs = ast.literal_eval(next(n for n in stemmer.body if isinstance(n, ast.Assign)).value)
for lang, answer in rows("docs/configuration.md", ("Language", "Stemming")):
    check(f"stemming {lang}", answer, "yes" if lang.split("-")[0] in langs else "no")
count = int(re.search(r"covers (\d+) language codes", read("docs/configuration.md")).group(1))
check("stemmer language count", count, len(langs))

# confidence temperature
temperature = next(
    n.value.value
    for n in tree(INIT).body
    if isinstance(n, ast.Assign) and n.targets[0].id == "_SOFTMAX_TEMPERATURE"
)
check(
    "temperature",
    float(re.search(r"temperature factor of (\d+)", read("docs/concepts.md")).group(1)),
    temperature,
)


# Python examples against the tests that assert their output
def intent_samples(node):
    return {
        ast.literal_eval(c.args[-2]): ast.literal_eval(c.args[-1])
        for attr in ("add_intent", "register_domain_intent")
        for c in calls(node, attr)
    }


readme_py = blocks("README.md", "python")[0]
test_engine = "test/unittests/test_engine.py"
check(
    "README samples",
    intent_samples(ast.parse(readme_py)),
    intent_samples(function(test_engine, "_make_engine")),
)
asserted = {}
for name in ("test_classify_weather", "test_classify_timer", "test_classify_music"):
    node = function(test_engine, name)
    utterance = calls(node, "calc_intents")[0].args[0].value
    asserted[utterance] = [n for n in ast.walk(node) if isinstance(n, ast.Assert)][
        -1
    ].test.comparators[0].value
shown = dict(re.findall(r'calc_intents\("([^"]+)"\)\[0\]\[0\]\)\s+# (\S+)', readme_py))
check("README output", shown, asserted)

domain_py = blocks("docs/domain_engine.md", "python")[0]
test_domain = "test/unittests/test_domain_pipeline.py"
check(
    "domain samples",
    intent_samples(ast.parse(domain_py)),
    intent_samples(function(test_domain, "_engine")),
)
shown = re.findall(r'calc_intent\("([^"]+)"\)\)\s+# \(\'([^\']+)\'', domain_py)
node = function(test_domain, "test_routes_to_correct_domain_intent")
utterances = [c.args[0].value for c in calls(node, "calc_intent")]
names = [
    c.args[1].value for c in calls(node, "assertEqual") if isinstance(c.args[1], ast.Constant)
]
check("domain output", shown, list(zip(utterances, names)))

slot_py = blocks("docs/entities.md", "python")[0]
node = function("test/unittests/test_slots_extra.py", "test_extract_single_slot")


def slot_data(where):
    call = calls(where, "add_slot_data")[0]
    return {k.arg: ast.literal_eval(k.value) for k in call.keywords}


check("slot data", slot_data(ast.parse(slot_py)), slot_data(node))
value = next(n for n in ast.walk(node) if isinstance(n, ast.Assert)).test.comparators[0].value
check("slot output", re.search(r'get\("time"\)\)\s+# (.+)', slot_py).group(1), value)

# class methods and result keys
for page, rel, cls in (
    ("docs/entities.md", "ovos_markov_pipeline/slots.py", "SlotExtractor"),
    ("docs/caching.md", "ovos_markov_pipeline/cache.py", "IntentCache"),
):
    table = sorted(r[0].strip("`").split("(")[0] for r in rows(page, ("Method", "Effect")))
    check(f"{cls} methods", table, public_methods(rel, cls))
table = [r[0].strip("`") for r in rows("docs/calibration.md", ("Key", "Meaning"))]
CAL = "ovos_markov_pipeline/calibration.py"
check(
    "calibration keys",
    table,
    return_keys(CAL, "evaluate") + return_keys(CAL, "find_optimal_thresholds"),
)

# benchmark dataset counts
data = {
    n.targets[0].id: ast.literal_eval(n.value)
    for n in tree("benchmark/dataset.py").body
    if isinstance(n, ast.Assign)
}
found = re.search(
    r"holds (\d+) intents, (\d+) utterances that must match and (\d+) utterances",
    read("docs/benchmark.md"),
)
check(
    "benchmark counts",
    [int(g) for g in found.groups()],
    [
        len(data["INTENTS"]),
        sum(len(v["test_match"]) for v in data["INTENTS"].values()),
        len(data["NO_MATCH_UTTERANCES"]),
    ],
)

# every Python block parses, and imports only modules and names that exist
for page in PAGES:
    for text in blocks(page.relative_to(ROOT), "python"):
        for node in ast.walk(ast.parse(text)):
            if isinstance(node, ast.ImportFrom) and node.module.startswith("ovos_markov"):
                path = ROOT / node.module.replace(".", "/")
                source = path / "__init__.py" if path.is_dir() else path.with_suffix(".py")
                body = ast.parse(source.read_text(encoding="utf-8")).body
                defined = {getattr(n, "name", None) for n in body}
                defined |= {a.name for n in body if isinstance(n, ast.ImportFrom) for a in n.names}
                for alias in node.names:
                    check(f"{page.name} import {alias.name}", alias.name in defined, True)

print(f"compared {len(compared)} items in {len(PAGES)} pages")
for error in errors:
    print("DIFF", error)
sys.exit(1 if errors else 0)
