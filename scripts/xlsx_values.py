"""Read stored workbook values without executing formulas or external links."""
from __future__ import annotations

from pathlib import Path
import xml.etree.ElementTree as ET
import zipfile


PROJECT = Path(__file__).resolve().parents[1]
DATA = PROJECT / "data"
NS = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
REL = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"


def read_xlsx(path: Path) -> dict[str, dict[str, object]]:
    """Read stored cell values only; no formulas or external links are executed."""
    with zipfile.ZipFile(path) as archive:
        shared = []
        if "xl/sharedStrings.xml" in archive.namelist():
            root = ET.fromstring(archive.read("xl/sharedStrings.xml"))
            shared = ["".join(node.itertext()) for node in root.findall("s:si", NS)]
        relationships = ET.fromstring(archive.read("xl/_rels/workbook.xml.rels"))
        targets = {node.attrib["Id"]: node.attrib["Target"] for node in relationships}
        sheets = ET.fromstring(archive.read("xl/workbook.xml"))
        output = {}
        for sheet in sheets.findall("s:sheets/s:sheet", NS):
            target = targets[sheet.attrib[REL]]
            target = target.lstrip("/") if target.startswith("/") else "xl/" + target
            cells = {}
            root = ET.fromstring(archive.read(target))
            for cell in root.findall("s:sheetData/s:row/s:c", NS):
                kind = cell.attrib.get("t", "n")
                value = cell.findtext("s:v", default=None, namespaces=NS)
                if kind == "inlineStr":
                    value = "".join(cell.find("s:is", NS).itertext())
                elif value is None:
                    continue
                elif kind == "s":
                    value = shared[int(value)]
                elif kind == "n":
                    value = float(value) if any(c in value for c in ".Ee") else int(value)
                cells[cell.attrib["r"]] = value
            output[sheet.attrib["name"]] = cells
        return output

