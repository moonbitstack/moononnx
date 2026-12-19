"""Check the documentation site's structure, links, translation hooks and
styling rules without a browser. Usage: python3 scripts/check_site.py
[--require-engine]. Exits non-zero on the first category with failures."""
import argparse
import importlib.util
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
PAGES = ["index.html", "guide.html", "api.html", "calibre.html"]
REPO = "https://github.com/moonbitstack/moononnx"
SITE = "https://moonbitstack.github.io/moononnx/"

REQUIRED = [
    "docs/index.html",
    "docs/guide.html",
    "docs/api.html",
    "docs/calibre.html",
    "docs/assets/logo.svg",
    "docs/assets/logo-egg.svg",
    "docs/assets/moonggml-logo.svg",
    "docs/assets/moongguf-logo.svg",
    "docs/assets/site.css",
    "docs/assets/site.js",
    "docs/assets/home.js",
    "docs/assets/calibre.js",
    "docs/skills/moononnx/SKILL.md",
    "README.md",
    ".github/workflows/docs.yml",
    "scripts/gen_api.py",
    "scripts/check_snippets.py",
    "scripts/check_site.py",
]


def load_gen_api():
    spec = importlib.util.spec_from_file_location("gen_api", ROOT / "scripts" / "gen_api.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def strip_balances(css):
    """Yield (start, end) spans of @supports not selector(::-webkit-scrollbar) { ... }."""
    spans = []
    pattern = re.compile(r"@supports\s+not\s+selector\(::-webkit-scrollbar\)\s*\{")
    for match in pattern.finditer(css):
        depth = 1
        i = match.end()
        while i < len(css) and depth:
            if css[i] == "{":
                depth += 1
            elif css[i] == "}":
                depth -= 1
            i += 1
        spans.append((match.start(), i))
    return spans


def check_css(errors):
    css_path = DOCS / "assets" / "site.css"
    css = css_path.read_text(encoding="utf-8")
    spans = strip_balances(css)
    if not spans:
        errors.append("site.css: missing @supports not selector(::-webkit-scrollbar) block")
    # The page carries exactly one scrollbar: the brass rail. The native root
    # scrollbar is removed unconditionally (standard property + webkit rule),
    # while standard scrollbar-* properties on inner areas stay behind the gate
    # so they cannot disable the custom webkit bars in Chromium 121+.
    root_blocks = [m.span(1) for m in re.finditer(r"(?m)^html\s*\{([^}]*)\}", css)]
    hides_root = any("-ms-overflow-style: none" in css[a:b] for a, b in root_blocks) and any(
        "scrollbar-width: none" in css[a:b] for a, b in spans
    )
    if not hides_root:
        errors.append("site.css: html must hide the native scrollbar (webkit display: none, -ms-overflow-style: none, scrollbar-width: none behind @supports not)")
    if not re.search(r"html::-webkit-scrollbar\s*,\s*body::-webkit-scrollbar\s*\{[^}]*display\s*:\s*none", css):
        errors.append("site.css: root webkit scrollbar must be display: none")
    if "*::-webkit-scrollbar" in css:
        errors.append("site.css: wildcard ::-webkit-scrollbar is forbidden (it would style the root bar too)")
    for prop in ("scrollbar-width", "scrollbar-color"):
        for match in re.finditer(r"(?<![A-Za-z0-9_-])" + prop + r"\s*:", css):
            pos = match.start()
            if any(a <= pos < b for a, b in root_blocks):
                if prop == "scrollbar-width" and re.match(r"scrollbar-width\s*:\s*none", css[pos:]):
                    continue
                line = css[:pos].count("\n") + 1
                errors.append(f"site.css:{line}: {prop} in an html block must only be 'scrollbar-width: none'")
                continue
            if not any(a <= pos < b for a, b in spans):
                line = css[:pos].count("\n") + 1
                errors.append(f"site.css:{line}: {prop} appears outside the @supports not gate")
    for needle, label in (
        ("::-webkit-scrollbar", "custom webkit scrollbar"),
        ("-webkit-user-select: none", "selection disabled"),
        ("font-variant-ligatures: no-contextual", "contextual ligatures off"),
        ("prefers-reduced-motion: reduce", "reduced motion query"),
    ):
        if needle not in css:
            errors.append(f"site.css: missing {label} ({needle})")
    # No coloured single-side border combined with a rounded corner.
    for rule in re.finditer(r"([^{}]+)\{([^{}]*)\}", css):
        selector = rule.group(1).strip()
        body = rule.group(2)
        if "border-radius" not in body:
            continue
        radius = re.search(r"border-radius\s*:\s*([^;]+)", body)
        if not radius or re.fullmatch(r"\s*0(px)?\s*", radius.group(1)):
            continue
        for side in ("border-left", "border-top"):
            m = re.search(side + r"\s*:\s*([^;]+)", body)
            if not m:
                continue
            value = m.group(1).strip()
            if value in ("0", "none") or value.startswith(("0 ", "0px")):
                continue
            if re.search(r"(var\(|#|rgb|color|solid|dashed|dotted)", value):
                errors.append(f"site.css: {selector[:60]} uses {side} with border-radius")


def check_page(page, errors):
    path = DOCS / page
    text = path.read_text(encoding="utf-8")
    if not re.search(r'<html[^>]*\blang="en"', text):
        errors.append(f"{page}: <html lang=\"en\"> is missing")
    if not re.search(r'<meta name="viewport"[^>]*width=device-width', text):
        errors.append(f"{page}: responsive viewport meta is missing")
    for needle, label in (
        ("assets/site.css", "site stylesheet"),
        ("assets/site.js", "site script"),
        ("assets/logo.svg", "header logo"),
        ('<link rel="icon"', "favicon"),
        ('data-finish-opt="system"', "system theme option"),
        ('data-finish-opt="light"', "light theme option"),
        ('data-finish-opt="dark"', "dark theme option"),
        ('data-finish-opt="scheduled"', "scheduled theme option"),
        ("data-lang-toggle", "language toggle"),
        ("finish-tz", "timezone selector"),
        (REPO, "repository link"),
    ):
        if needle not in text:
            errors.append(f"{page}: missing {label}")
    if 'href="data:image/svg+xml' in text:
        for m in re.finditer(r'<link rel="icon" href="(data:[^"]+)"', text):
            uri = m.group(1)
            if "xmlns=" not in uri:
                errors.append(f"{page}: favicon data URI lacks xmlns")
            if "xmlns='" not in uri:
                errors.append(f"{page}: favicon data URI should use single-quoted XML attributes")
    if len(re.findall(r'data-zh="', text)) < 5:
        errors.append(f"{page}: expected Chinese translation attributes (data-zh)")
    # navigation contains home, guide, api, calibre and GitHub
    for href in ('href="./"', 'href="./guide.html"', 'href="./api.html"', 'href="./calibre.html"', "https://github.com/moonbitstack/moononnx"):
        if href not in text:
            errors.append(f"{page}: navigation is missing {href}")
    if page == "index.html":
        # The home page carries the CP set: the wire ribbon, the live probe,
        # the specimen tabs and links to both companion pages.
        for needle, label in (
            ('id="wire-ribbon"', "wire ribbon"),
            ('id="probe-read"', "live probe read pane"),
            ('id="probe-wind"', "live probe wound pane"),
            ("data-home-sample=", "specimen tabs"),
            ("assets/moonggml-logo.svg", "moonggml official logo"),
            ("assets/moongguf-logo.svg", "moongguf official logo"),
        ):
            if needle not in text:
                errors.append(f"{page}: missing {label}")
        if '<i class="wafer"' in text or '<i class="gguf"' in text:
            errors.append(f"{page}: companion links must use the companions' own logos, not drawn chips")
        for url in ("https://moonbitstack.github.io/moonggml/", "https://moonbitstack.github.io/moongguf/"):
            if url not in text:
                errors.append(f"{page}: missing companion link {url}")
    # local links resolve and fragments exist
    ids = set(re.findall(r'\bid="([^"]+)"', text))
    for attr, value in re.findall(r'\b(href|src)="([^"]+)"', text):
        if value.startswith(("http://", "https://", "data:", "mailto:", "javascript:")):
            continue
        if value.startswith("#"):
            if value[1:] and value[1:] not in ids:
                errors.append(f"{page}: fragment {value} has no target")
            continue
        target, _, fragment = value.partition("#")
        if not target:
            continue
        resolved = (DOCS / target.split("?")[0]).resolve()
        if not resolved.exists():
            if target.endswith("engine/moononnx.js"):
                continue  # build artefact, checked separately
            errors.append(f"{page}: {attr}={value} does not resolve")
        elif fragment and resolved.suffix == ".html":
            target_text = resolved.read_text(encoding="utf-8")
            if f'id="{fragment}"' not in target_text:
                errors.append(f"{page}: {value} points at a missing anchor")
    return text


def check_api(errors):
    gen_api = load_gen_api()
    expected = gen_api.gen_expected() if hasattr(gen_api, "gen_expected") else None
    api_text = (DOCS / "api.html").read_text(encoding="utf-8")
    # generate to memory by reusing build against a temporary copy is overkill; compare by re-running
    before = api_text
    rc = gen_api.build()
    if rc != 0:
        errors.append("gen_api.py failed while checking docs/api.html")
        return
    after = (DOCS / "api.html").read_text(encoding="utf-8")
    if before != after:
        errors.append("docs/api.html is stale: run python3 scripts/gen_api.py")
    for spec in gen_api.PACKAGES:
        items = gen_api.parse_mbti(spec["dir"])
        for item in items:
            anchor = f'id="{spec["name"]}-{gen_api.slug(item["name"])}"'
            count = after.count(anchor)
            if count != 1:
                errors.append(f"docs/api.html: {anchor} appears {count} times (expected 1)")
    if re.search(r"\{\{[A-Z_]+\}\}", after):
        errors.append("docs/api.html: unresolved template placeholder")


def check_readme(errors):
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    for url, label in (
        ("https://moonbitstack.github.io/moononnx/", "home page"),
        ("https://moonbitstack.github.io/moononnx/guide.html", "guide"),
        ("https://moonbitstack.github.io/moononnx/api.html", "API reference"),
        ("https://mooncakes.io/docs/moonbitstack/moononnx", "mooncakes"),
        ("docs/assets/logo.svg", "logo"),
    ):
        if url not in text:
            errors.append(f"README.md: missing {label} entry ({url})")
    forbidden = re.compile(r"\b(CI|tests? passed|test suite|benchmark)\b", re.I)
    # keep prose free of CI/test talk; code identifiers like moonggml are fine
    prose = re.sub(r"```.*?```", "", text, flags=re.S)
    prose = re.sub(r"<[^>]+>", " ", prose)
    if forbidden.search(prose):
        errors.append("README.md: mentions CI or tests in prose")


def check_engine(require_engine, errors, notes):
    engine = DOCS / "engine" / "moononnx.js"
    if not engine.exists():
        message = "docs/engine/moononnx.js is not built; build src/examples/browser into docs/engine/ to test the live pages"
        if require_engine:
            errors.append(message)
        else:
            notes.append("note: " + message)
        return
    text = engine.read_text(encoding="utf-8", errors="replace")
    if "as probe" not in text:
        errors.append("docs/engine/moononnx.js: the compiled engine does not export probe")
    if engine.stat().st_size < 50000:
        errors.append("docs/engine/moononnx.js: unexpectedly small for the compiled library")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--require-engine", action="store_true")
    args = parser.parse_args()
    errors, notes = [], []
    for rel in REQUIRED:
        if not (ROOT / rel).exists():
            errors.append(f"missing required file: {rel}")
    if errors:
        for e in errors:
            print("FAIL " + e)
        return 1
    gitignore = (ROOT / ".gitignore").read_text(encoding="utf-8")
    if "docs/engine/" not in gitignore:
        errors.append(".gitignore: docs/engine/ must be ignored (build artefact)")
    check_css(errors)
    for page in PAGES:
        check_page(page, errors)
    check_api(errors)
    check_readme(errors)
    check_engine(args.require_engine, errors, notes)
    for note in notes:
        print(note)
    if errors:
        for e in errors:
            print("FAIL " + e)
        print(f"check_site: {len(errors)} problem(s)")
        return 1
    print(f"check_site: {len(PAGES)} pages, CSS and links checked, no problems")
    return 0


if __name__ == "__main__":
    sys.exit(main())
