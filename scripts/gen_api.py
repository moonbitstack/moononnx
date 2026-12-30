"""Write docs/api.html from each package's interface file and the `///`
comments in its sources, so the reference follows the code.

Usage: python3 scripts/gen_api.py   (from the repository root)
"""
import html
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
TEMPLATE = ROOT / "scripts" / "api.template.html"
OUTPUT = ROOT / "docs" / "api.html"

PACKAGES = [
    {
        "name": "moononnx",
        "dir": "src",
        "path": "moonbitstack/moononnx",
        "desc": "Facade package re-exporting the public types of proto, verify and lower under one import.",
        "desc_zh": "门面包：一次导入即可使用 proto、verify 与 lower 的公开类型。",
    },
    {
        "name": "proto",
        "dir": "src/proto",
        "path": "moonbitstack/moononnx/proto",
        "desc": "ONNX ModelProto, GraphProto, NodeProto, TensorProto and attribute codec over the protobuf wire format.",
        "desc_zh": "基于 protobuf 线格式的 ONNX ModelProto、GraphProto、NodeProto、TensorProto 与属性编解码。",
    },
    {
        "name": "verify",
        "dir": "src/verify",
        "path": "moonbitstack/moononnx/verify",
        "desc": "Opset range checks, SSA order and static dtype and shape inference for a decoded model.",
        "desc_zh": "对解码后的模型做 opset 范围检查、SSA 顺序检查与静态数据类型/形状推断。",
    },
    {
        "name": "pass",
        "dir": "src/pass",
        "path": "moonbitstack/moononnx/pass",
        "desc": "Inference graph simplification: Identity/Dropout removal, Conv+BatchNorm fusion, and dead-node elimination.",
        "desc_zh": "推理图简化遍：移除 Identity/Dropout、融合 Conv+BatchNorm 与死节点消除。",
    },
    {
        "name": "lower",
        "dir": "src/lower",
        "path": "moonbitstack/moononnx/lower",
        "desc": "Bidirectional lowering between verified ONNX graphs and moonggml computation graphs.",
        "desc_zh": "在已校验的 ONNX 计算图与 moonggml 计算图之间双向转换。",
    },
    {
        "name": "quant",
        "dir": "src/quant",
        "path": "moonbitstack/moononnx/quant",
        "desc": "Model-level INT8 QDQ dynamic and static calibration quantization.",
        "desc_zh": "模型级 INT8 QDQ 动态与静态校准量化。",
    },
    {
        "name": "exec",
        "dir": "src/exec",
        "path": "moonbitstack/moononnx/exec",
        "desc": "Multi-provider InferenceSession, acyclic graph partitioner, and IoBinding.",
        "desc_zh": "多执行提供者推理会话、无环子图切分器与 IoBinding。",
    },
    {
        "name": "laws",
        "dir": "src/laws",
        "path": "moonbitstack/moononnx/laws",
        "desc": "Formal invariants proved with `moon prove src/laws` and mirrored by tests.",
        "desc_zh": "由 `moon prove src/laws` 形式化证明、并由测试映照的不变量。",
    },
]

DECL = re.compile(
    r"^pub(?:\((?:all|open)\))?\s+(?:(?:async)\s+)?(fn|struct|enum|suberror|trait|let|const|type)\s+"
    r"([A-Za-z_]\w*(?:::[A-Za-z_]\w*)?)"
)
PLAIN_DECL = re.compile(
    r"^(?:(?:pub(?:\((?:all|open)\))?|priv)\s+)?(?:async\s+)?(fn|struct|enum|suberror|trait|let|type)\s+"
    r"([A-Za-z_]\w*(?:::[A-Za-z_]\w*)?)"
)
FIELD = re.compile(r"^\s+([a-z_]\w*)\s*:\s*(.+)$")
VARIANT = re.compile(r"^\s+([A-Z]\w*)\s*(\(.*)?$")

GROUP_ORDER = [
    ("function", "Functions"),
    ("type", "Types"),
    ("method", "Methods"),
    ("error", "Errors"),
    ("trait", "Traits"),
    ("alias", "Type aliases"),
    ("reexport", "Re-exports"),
]
KIND_LABEL = {
    "function": "fn",
    "type_struct": "struct",
    "type_enum": "enum",
    "method": "method",
    "error": "error",
    "trait": "trait",
    "alias": "type",
    "reexport": "using",
    "const": "const",
}


def source_docs(folder):
    """Doc comments by declared name, plus docs on enum variants and fields.
    Skips `#attribute` lines and respects `#derive` between docs and a decl."""
    out = {}
    owner = None
    kind = None
    for path in sorted((ROOT / folder).glob("*.mbt")):
        if path.name.endswith(("_test.mbt", "_wbtest.mbt")):
            continue
        pending = []
        for line in path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if stripped == "///|":
                pending = []
                continue
            if stripped.startswith("///"):
                pending.append(stripped[3:].strip())
                continue
            if stripped.startswith("#"):
                continue
            if not stripped:
                pending = []
                continue
            if owner is not None:
                if line.startswith("}"):
                    owner = None
                    pending = []
                    continue
                if kind == "enum":
                    m = VARIANT.match(line)
                    if m:
                        if pending:
                            out[owner + "." + m.group(1)] = "\n".join(pending)
                        pending = []
                        continue
                elif kind == "struct":
                    m = FIELD.match(line)
                    if m:
                        if pending:
                            out[owner + "." + m.group(1)] = "\n".join(pending)
                        pending = []
                        continue
            m = PLAIN_DECL.match(line)
            if m and line.lstrip().startswith(("pub", "priv")) or (
                m and line.startswith(("fn ", "struct ", "enum ", "trait ", "type "))
            ):
                name = m.group(2)
                if pending:
                    out[name] = "\n".join(pending)
                pending = []
                rest = line.split(m.group(0), 1)[-1].strip() if m.group(0) in line else ""
                if name in ("ModelProto", "GraphProto", "NodeProto", "TensorProto", "AttributeProto", "ValueInfoProto"):
                    pass
                if (m.group(1) == "struct" and "{" in line) or (m.group(1) == "enum" and "{" in line):
                    owner, kind = name, m.group(1)
                elif m.group(1) == "suberror" and "{" in line:
                    owner, kind = name, "enum"
                continue
            pending = []
    return out


def parse_mbti(folder):
    text = (ROOT / folder / "pkg.generated.mbti").read_text(encoding="utf-8")
    items = []
    lines = text.splitlines()
    i = 0
    derive = ""
    while i < len(lines):
        line = lines[i].rstrip()
        if line.startswith("#derive("):
            derive = line[len("#derive("):-1]
            i += 1
            continue
        if line.startswith("pub impl "):
            trait_name = line[len("pub impl "):].split(" for ")[0].strip()
            if items and trait_name:
                prev = items[-1]
                prev["impls"] = prev.get("impls", []) + [trait_name]
            i += 1
            continue
        m = re.match(r"^pub(?:\((all|open)\))?\s+(enum|struct|suberror|trait)\s+(\w+)\s*\{\s*$", line)
        if m:
            visibility, kind, name = m.group(1), m.group(2), m.group(3)
            members = []
            i += 1
            while i < len(lines) and not lines[i].startswith("}"):
                member = lines[i].strip()
                if member:
                    members.append(member)
                i += 1
            items.append({
                "kind": {"struct": "type_struct", "enum": "type_enum", "suberror": "error", "trait": "trait"}[kind],
                "name": name,
                "sig": line,
                "derive": derive,
                "members": members,
                "visibility": visibility or "",
            })
            derive = ""
            i += 1
            continue
        m = DECL.match(line)
        if m:
            kind, name = m.group(1), m.group(2)
            if kind in ("fn",) and "::" in name:
                items.append({"kind": "method", "name": name, "sig": line[len("pub "):], "type": name.split("::")[0]})
            elif kind == "fn":
                items.append({"kind": "function", "name": name, "sig": line[len("pub "):]})
            elif kind == "type":
                items.append({"kind": "alias", "name": name, "sig": line[len("pub "):]})
            else:
                # one-line enum/struct without body in the interface file
                items.append({"kind": "type_struct" if kind == "struct" else "type_enum", "name": name, "sig": line, "members": []})
            i += 1
            continue
        m = re.match(r"^pub using @\w+ \{type (\w+)\}", line)
        if m:
            items.append({"kind": "reexport", "name": m.group(1), "sig": line[len("pub "):]})
            i += 1
            continue
        m = re.match(r"^pub using @\w+ \{", line)
        if m:
            items.append({"kind": "reexport", "name": line.strip(), "sig": line[len("pub "):]})
            i += 1
            continue
        i += 1
    return items


def inline(text):
    escaped = html.escape(text, quote=False)
    return re.sub(r"`([^`]+)`", lambda m: f"<code>{m.group(1)}</code>", escaped)


def doc_html(doc):
    if not doc:
        return ""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", doc) if p.strip()]
    out = []
    for para in paragraphs:
        out.append("<p>" + inline(" ".join(line.strip() for line in para.splitlines())) + "</p>")
    return "".join(out)


def sig_html(sig):
    escaped = html.escape(sig, quote=False)
    escaped = re.sub(
        r"\b(fn|struct|enum|suberror|trait|type|let|using|raise|pub)\b",
        r'<span class="tok-k">\1</span>',
        escaped,
    )
    escaped = re.sub(
        r"\b(ModelProto|GraphProto|NodeProto|TensorProto|AttributeProto|ValueInfoProto|OpsetId|StringPair|DataType|AttrType|Dim|ShapeInfo|VerifyReport|LoweredGraph|OpLowerer|Refused|Exceeded|Broken|Int64|Int32|Float|Double|Bool|String|Bytes|BytesView|Array|Map|Self)\b",
        r'<span class="tok-n">\1</span>',
        escaped,
    )
    return escaped


def slug(name):
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "item"


def render_item(pkg_name, item, docs):
    item_id = f"{pkg_name}-{slug(item['name'])}"
    kind_label = KIND_LABEL.get(item["kind"], item["kind"])
    if item["kind"] == "type_struct":
        kind_label = "struct"
    elif item["kind"] == "type_enum":
        kind_label = "enum"
    display = item["name"]
    if item["kind"] == "reexport":
        doc = ""
    else:
        doc = docs.get(item["name"], "")
    parts = [f'<article class="api-item" id="{html.escape(item_id)}">']
    parts.append(
        '<div class="api-item-head">'
        f'<span class="api-kind">{html.escape(kind_label)}</span>'
        f'<span class="api-name">{html.escape(display)}</span>'
        "</div>"
    )
    parts.append(f'<code class="api-sig">{sig_html(item["sig"])}</code>')
    derivations = []
    if item.get("derive"):
        derivations.append("Derives " + item["derive"])
    for impl in item.get("impls", []):
        if impl.startswith("Show"):
            derivations.append("Implements Show")
        else:
            derivations.append("Implements " + impl)
    if derivations:
        parts.append(f'<span class="api-derive">{html.escape(" · ".join(derivations))}</span>')
    body = doc_html(doc)
    if not body and item["kind"] == "reexport":
        body = f"<p>Re-exported from <code>{html.escape(item['sig'].split('@', 1)[-1].split(' ', 1)[0])}</code> through the facade.</p>"
    if body:
        parts.append(f'<div class="api-doc">{body}</div>')
    members = item.get("members", [])
    if members:
        if item["kind"] in ("type_enum", "error"):
            chips = []
            for member in members:
                variant = re.match(r"^([A-Z]\w*)", member)
                if variant:
                    doc_key = item["name"] + "." + variant.group(1)
                    hint = docs.get(doc_key, "")
                    title = f' title="{html.escape(hint, quote=True)}"' if hint else ""
                    chips.append(f'<span{title}>{html.escape(member)}</span>')
                else:
                    chips.append(f'<span>{html.escape(member)}</span>')
            parts.append('<div class="api-variant">' + "".join(chips) + "</div>")
        elif item["kind"] == "trait":
            rows = []
            for member in members:
                rows.append(
                    '<div class="api-field">'
                    f'<b><code class="api-sig" style="margin:0;display:inline">{sig_html(member)}</code></b>'
                    "<span></span></div>"
                )
            parts.append('<div class="api-fields">' + "".join(rows) + "</div>")
        else:
            rows = []
            for member in members:
                fm = FIELD.match("  " + member)
                if fm:
                    field_name, field_type = fm.group(1), fm.group(2)
                    hint = docs.get(item["name"] + "." + field_name, "")
                    rows.append(
                        '<div class="api-field">'
                        f"<b>{html.escape(field_name)} : {html.escape(field_type)}</b>"
                        f"<span>{inline(hint) if hint else ''}</span></div>"
                    )
                else:
                    rows.append(
                        '<div class="api-field">'
                        f"<b>{html.escape(member)}</b><span></span></div>"
                    )
            parts.append('<div class="api-fields">' + "".join(rows) + "</div>")
    parts.append("</article>")
    return "\n".join(parts)


def build():
    template = TEMPLATE.read_text(encoding="utf-8")
    nav_parts = []
    body_parts = []
    total_items = 0
    for spec in PACKAGES:
        pkg_name = spec["name"]
        folder = spec["dir"]
        docs = source_docs(folder)
        items = parse_mbti(folder)
        if not items:
            print(f"no public items found in {folder}", file=sys.stderr)
            return 1
        total_items += len(items)
        counts = {}
        for item in items:
            counts[item["kind"]] = counts.get(item["kind"], 0) + 1
        nav_parts.append(
            f'<a class="pkg" href="#pkg-{pkg_name}">{pkg_name} <span style="color:var(--mute);font-weight:400">· {len(items)}</span></a>'
        )
        body_parts.append(f'<section class="api-pkg" id="pkg-{pkg_name}">')
        body_parts.append(
            '<div class="api-pkg-head">'
            f'<h2>{pkg_name}</h2>'
            f'<code>{html.escape(spec["path"])}</code>'
            "</div>"
        )
        body_parts.append(
            f'<p class="api-pkg-desc" data-en="{html.escape(spec["desc"], quote=True)}" data-zh="{html.escape(spec["desc_zh"], quote=True)}">{html.escape(spec["desc"])}</p>'
        )
        for kind, title in GROUP_ORDER:
            group = [item for item in items if (
                item["kind"] == kind or (kind == "type" and item["kind"] in ("type_struct", "type_enum"))
            )]
            if not group:
                continue
            body_parts.append(f'<div class="api-group-title">{html.escape(title)} · {len(group)}</div>')
            for item in group:
                body_parts.append(render_item(pkg_name, item, docs))
        body_parts.append("</section>")
    page = template.replace("{{PACKAGES_NAV}}", "\n      ".join(nav_parts))
    page = page.replace("{{BODY}}", "\n".join(body_parts))
    page = page.replace("{{ITEM_COUNT}}", str(total_items))
    page = page.replace("{{PACKAGE_COUNT}}", str(len(PACKAGES)))
    OUTPUT.write_text(page, encoding="utf-8", newline="\n")
    print(f"wrote {OUTPUT.relative_to(ROOT)}: {len(PACKAGES)} packages, {total_items} public items")
    return 0


if __name__ == "__main__":
    sys.exit(build())
