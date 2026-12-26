
import zipfile
import re
import pandas as pd
import xml.etree.ElementTree as ET

from pathlib import Path
from collections import defaultdict, Counter

folder = Path("external_datasets")

files = [
    p for p in folder.glob("*.zip")
    if "juliet" in p.name.lower()
]

assert len(files) == 1, "Can dung mot file ZIP Juliet"

path = files[0]

owasp_cwes = {
    22, 78, 79, 89, 90, 327,
    328, 330, 501, 614, 643
}


# 1. Chuan hoa ten file
def normalize_path(name):
    name = name.replace("\\", "/")
    return name.rsplit("/", 1)[-1]


# 2. Che chuoi va comment
def mask_code(code):

    pattern = (
        r'"(?:\\.|[^"\\])*"'
        r"|'(?:\\.|[^'\\])*'"
        r"|/\*[\s\S]*?\*/"
        r"|//[^\r\n]*"
    )

    return re.sub(
        pattern,
        lambda m: re.sub(
            r"[^\r\n]", " ", m.group()
        ),
        code
    )


# 3. Tach phuong thuc
def extract_methods(code):

    masked = mask_code(code)

    pattern = (
        r"\b(?:public|private|protected)\s+"
        r"(?:(?:static|final|synchronized)\s+)*"
        r"void\s+(bad|good\w*)\s*"
        r"\([^)]*\)\s*"
        r"(?:throws\s+[^{};]+)?\{"
    )

    methods = []

    for match in re.finditer(pattern, masked):

        opening = match.end() - 1
        depth = 1
        end = opening + 1

        while end < len(masked) and depth:

            if masked[end] == "{":
                depth += 1

            elif masked[end] == "}":
                depth -= 1

            end += 1

        if depth != 0:
            continue

        name = match.group(1)

        body = masked[opening + 1:end - 1]

        delegated = bool(re.search(
            r"\b(?:good\w*|bad\w*)\s*\(",
            body
        ))

        start_line = (
            code.count("\n", 0, match.start()) + 1
        )

        end_line = (
            code.count("\n", 0, end) + 1
        )

        method_code = (
            code[match.start():match.start(1)]
            + "testMethod"
            + code[match.end(1):end]
        )

        methods.append({
            "name": name,
            "start_line": start_line,
            "end_line": end_line,
            "source_code": method_code,
            "delegated": delegated
        })

    return methods


# 4. Doc ZIP va sua manifest trong bo nho
records = []
excluded = []
flaw_lines = defaultdict(set)

with zipfile.ZipFile(path) as z:

    manifest = z.read(
        "Java/manifest.xml"
    ).decode("utf-8")

    lines = manifest.splitlines(keepends=True)

    # Luu so dong goc de theo doi
    original_lines = list(
        range(1, len(lines) + 1)
    )

    repaired = []

    # Tu dong xu ly the dong testcase bi thua
    while True:

        try:
            root = ET.fromstring("".join(lines))
            break

        except ET.ParseError as error:

            line_number, column = error.position
            idx = line_number - 1

            if (
                "mismatched tag" in str(error)
                and 0 < idx < len(lines)
                and lines[idx].strip() == "</testcase>"
                and lines[idx - 1].strip() == "</testcase>"
            ):

                original = original_lines[idx]

                print(
                    "Da sua the testcase thua tai dong goc:",
                    original
                )

                repaired.append(original)

                del lines[idx]
                del original_lines[idx]

            else:

                print("\nPHAT HIEN LOI XML KHAC")
                print(error)

                for i in range(
                    max(0, idx - 5),
                    min(len(lines), idx + 6)
                ):
                    print(
                        original_lines[i],
                        lines[i].rstrip()
                    )

                raise

    print("\nTACH DATASET JULIET JAVA")
    print("Tong so the XML thua da sua:", len(repaired))
    print("Danh sach dong da sua:", repaired)
    print("Manifest XML hop le")
    print("Manifest root:", root.tag)

    # Doc vi tri lo hong
    for element in root.iter():

        tag = element.tag.split("}")[-1]

        if tag != "file":
            continue

        file_path = element.get("path")

        if not file_path:
            continue

        key = normalize_path(file_path)

        for child in element.iter():

            child_tag = child.tag.split("}")[-1]

            if child_tag != "flaw":
                continue

            line = child.get("line", "")

            if line.isdigit():
                flaw_lines[key].add(int(line))

    print(
        "So file co vi tri flaw:",
        len(flaw_lines)
    )

    assert flaw_lines, "Khong doc duoc flaw"

    print("\nVI DU MANIFEST")

    for key, lines in list(flaw_lines.items())[:3]:
        print(key, sorted(lines))

    # 5. Loc CWE va Flow Variant 01
    selected = []

    for name in sorted(z.namelist()):

        if "/src/testcases/" not in name:
            continue

        if not name.endswith("_01.java"):
            continue

        match = re.search(r"CWE(\d+)_", name)

        if not match:
            continue

        cwe = int(match.group(1))

        if cwe in owasp_cwes:
            selected.append((name, cwe))

    print("\nSo file variant 01:", len(selected))

    # Kiem tra ten file trung lap
    filename_counts = Counter(
        normalize_path(name)
        for name in z.namelist()
        if name.endswith(".java")
    )

    ambiguous = [
        name for name, cwe in selected
        if filename_counts[normalize_path(name)] > 1
    ]

    print(
        "So file co ten khong duy nhat:",
        len(ambiguous)
    )

    assert not ambiguous, (
        "Can kiem tra ten file trung lap"
    )

    # 6. Tach mau va doi chieu manifest
    for name, cwe in selected:

        code = z.read(name).decode(
            "utf-8", errors="replace"
        )

        lines = flaw_lines.get(
            normalize_path(name), set()
        )

        methods = extract_methods(code)

        bad = []
        good = []

        for method in methods:

            if method["delegated"]:
                continue

            has_flaw = any(
                method["start_line"]
                <= line
                <= method["end_line"]
                for line in lines
            )

            if method["name"] == "bad":

                if has_flaw:
                    bad.append(method)

            elif method["name"].startswith("good"):

                if not has_flaw:
                    good.append(method)

        if len(bad) != 1 or not good:

            excluded.append({
                "file_name": name,
                "cwe": cwe,
                "manifest_flaws": len(lines),
                "bad_methods": len(bad),
                "good_methods": len(good)
            })

            continue

        for label, group in [
            (1, bad),
            (0, good)
        ]:

            for method in group:

                records.append({
                    "case_id": name,
                    "file_name": name,
                    "cwe_id": f"CWE-{cwe}",
                    "original_method": method["name"],
                    "label": label,
                    "start_line": method["start_line"],
                    "end_line": method["end_line"],
                    "source_code": method["source_code"]
                })


# 7. Tong hop va luu ket qua
df = pd.DataFrame(records)

print("\nKET QUA TACH DU LIEU")
print("So file ung vien:", len(selected))
print("So file bi loai:", len(excluded))
print("Tong mau tach duoc:", len(df))

pd.DataFrame(
    excluded,
    columns=[
        "file_name",
        "cwe",
        "manifest_flaws",
        "bad_methods",
        "good_methods"
    ]
).to_csv(
    folder / "juliet_excluded_cases.csv",
    index=False
)

assert not df.empty, (
    "Chua tach duoc mau hop le"
)

df.insert(
    0,
    "sample_id",
    [
        f"JULIET_{i:06d}"
        for i in range(len(df))
    ]
)

print(
    "So test case:",
    df["case_id"].nunique()
)

print("\nPHAN BO NHAN")
print(df["label"].value_counts())

print("\nPHAN BO CWE VA NHAN")
print(pd.crosstab(
    df["cwe_id"], df["label"]
))

print(
    "\nSo ma nguon trung lap:",
    df["source_code"].duplicated().sum()
)

print("\nVI DU MAU DA TACH")

for _, row in df.head(3).iterrows():

    print("\n" + "=" * 50)
    print("CWE:", row["cwe_id"])
    print("Nhan:", row["label"])
    print("Method:", row["original_method"])
    print(row["source_code"][:1000])

df.to_csv(
    folder / "juliet_methods_raw.csv",
    index=False
)

print("\nDa luu juliet_methods_raw.csv")
print("Da luu juliet_excluded_cases.csv")
print("HOAN THANH TACH DATASET JULIET")
