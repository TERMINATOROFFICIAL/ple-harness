"""Basic IFC STEP and ASCII DXF checks for Python-only task containers."""

from collections import Counter
import json
from pathlib import Path
import re
import sys


class UnsupportedCAD(ValueError):
    """A CAD encoding outside the scope of the standard-library checks."""


STEP_STRING = r"'(?:[^']|'')*'"
STEP_COMMENTS = re.compile(f"({STEP_STRING})|/\\*.*?\\*/", re.DOTALL)
STEP_DELIMITERS = re.compile(f"{STEP_STRING}|[;']")
STEP_ENTITY = re.compile(r"#(\d+)\s*=\s*([A-Z][A-Z0-9_]*)\s*(\(.*\))", re.DOTALL)


def step_statements(text):
    """Split at record delimiters outside STEP strings and comments."""
    text = STEP_COMMENTS.sub(lambda match: match[1] or " ", text)
    start = 0
    for token in STEP_DELIMITERS.finditer(text):
        if token[0] == "'":
            raise ValueError("unterminated STEP string")
        if token[0] == ";":
            yield text[start:token.start()].strip()
            start = token.end()
    if text[start:].strip():
        raise ValueError("unterminated STEP statement")


def inspect_ifc(path):
    raw = path.read_bytes()
    if raw.startswith(b"PK"):
        raise UnsupportedCAD("compressed IFC requires IfcOpenShell")
    statements = iter(step_statements(raw.decode("utf-8-sig", errors="replace")))
    if [next(statements, "").upper() for _ in range(2)] != ["ISO-10303-21", "HEADER"]:
        raise ValueError("expected IFC STEP signature and HEADER section")
    schema = None
    for statement in statements:
        if statement.upper() == "ENDSEC":
            break
        if re.match(r"FILE_SCHEMA\s*\(", statement, re.IGNORECASE):
            schema = re.findall(r"'(IFC[A-Z0-9_]+)'", statement, re.IGNORECASE)
    if not schema or next(statements, "").upper() != "DATA":
        raise ValueError("expected FILE_SCHEMA with an IFC schema and a DATA section")

    ids, references = set(), set()
    types = Counter()
    for statement in statements:
        if statement.upper() == "ENDSEC":
            break
        match = STEP_ENTITY.fullmatch(statement.upper())
        if not match:
            raise ValueError("malformed IFC entity record")
        entity_id, kind, attributes = match.groups()
        entity_id = int(entity_id)
        if entity_id in ids:
            raise ValueError(f"duplicate STEP instance #{entity_id}")
        ids.add(entity_id)
        types[kind] += 1
        attributes = re.sub(STEP_STRING, "''", attributes)
        depth = 0
        for char in re.findall(r"[()]", attributes):
            depth += 1 if char == "(" else -1
            if depth < 0:
                break
        if depth:
            raise ValueError(f"unbalanced attributes in STEP instance #{entity_id}")
        references.update(int(item) for item in re.findall(r"#(\d+)", attributes))
    if next(statements, "").upper() != "END-ISO-10303-21" or next(statements, None) is not None:
        raise ValueError("expected ENDSEC and END-ISO-10303-21 at the end of IFC DATA")
    missing = references - ids
    if missing:
        raise ValueError(f"{len(missing)} unresolved STEP references, including {sorted(missing)[:5]}")
    return {"schema": schema[0].upper(), "instances": len(ids)}, types


def dxf_pairs(handle):
    """Read ASCII DXF group code/value pairs without loading the drawing."""
    for raw_code in handle:
        value = handle.readline()
        if not value:
            raise ValueError("DXF group code has no corresponding value")
        try:
            code = int(raw_code)
        except ValueError:
            raise ValueError("expected an integer DXF group code") from None
        if code != 999:
            yield code, value.strip().upper()


def inspect_dxf(path):
    with path.open("rb") as handle:
        if handle.read(22).startswith(b"AutoCAD Binary DXF"):
            raise UnsupportedCAD("binary DXF requires ezdxf")
        handle.seek(0)
        pairs = iter(dxf_pairs(handle))
        section, version, units = None, None, None
        sections, types = [], Counter()
        for code, value in pairs:
            if (code, value) == (0, b"SECTION"):
                name_code, name = next(pairs, (None, b""))
                if section or name_code != 2 or not name:
                    raise ValueError("malformed DXF SECTION")
                section = name.decode("ascii")
                sections.append(section)
            elif (code, value) == (0, b"ENDSEC"):
                if section is None:
                    raise ValueError("DXF ENDSEC outside a section")
                section = None
            elif (code, value) == (0, b"EOF"):
                if section or handle.read().strip():
                    raise ValueError("DXF EOF precedes the end of the drawing")
                break
            elif section == "HEADER" and code == 9 and value in (b"$ACADVER", b"$INSUNITS"):
                field_code, field = next(pairs, (None, b""))
                if value == b"$ACADVER" and field_code == 1:
                    version = field.decode("ascii")
                if value == b"$INSUNITS" and field_code == 70:
                    units = int(field)
            elif section == "ENTITIES" and code == 0:
                if not value:
                    raise ValueError("DXF entity has no type")
                types[value.decode("ascii")] += 1
            elif section is None:
                raise ValueError("DXF data outside a section")
        else:
            raise ValueError("missing DXF EOF record")
    if "ENTITIES" not in sections:
        raise ValueError("missing DXF ENTITIES section")
    return {"version": version, "insunits_code": units, "sections": sections,
            "entities": sum(types.values())}, types


def check(path, check_type, file_format):
    """Return metadata, counts, or the outcome of a limited structural check."""
    scope = "STEP_structure_and_references" if file_format == "ifc" else "ASCII_DXF_group_structure"
    report = {"type": file_format.upper(), "backend": "stdlib", "validation_scope": scope}
    if check_type == "bounds":
        library = "IfcOpenShell" if file_format == "ifc" else "ezdxf"
        return {**report, "status": "NOT_VERIFIED", "reason": f"geometry bounds require {library}"}
    try:
        metadata, entities = (inspect_ifc if file_format == "ifc" else inspect_dxf)(path)
    except UnsupportedCAD as exc:
        return {**report, "status": "NOT_VERIFIED", "reason": str(exc)}
    except (OSError, ValueError) as exc:
        return {**report, "status": "FAIL", "reason": str(exc)}
    report.update(metadata)
    if check_type == "entities":
        report["entity_counts"] = dict(entities)
    if check_type == "validate":
        report["status"] = "PASS"
    return report


if __name__ == "__main__":
    print(json.dumps(check(Path(sys.argv[1]), sys.argv[2], sys.argv[3]), sort_keys=True))
