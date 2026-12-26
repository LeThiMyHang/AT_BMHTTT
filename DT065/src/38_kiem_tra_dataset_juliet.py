
import zipfile
import hashlib
import re

from pathlib import Path
from collections import Counter

# 1. Tim file ZIP Juliet
folder = Path("external_datasets")

files = [
    p for p in folder.glob("*.zip")
    if "juliet" in p.name.lower()
]

assert len(files) == 1, (
    "Can co dung mot file ZIP Juliet"
)

path = files[0]

print("KIEM TRA DATASET JULIET JAVA 1.3")
print("Ten file:", path.name)
print("Dung luong MB:", round(
    path.stat().st_size / 1000000, 2
))

# 2. Kiem tra SHA256
sha = hashlib.sha256()

with open(path, "rb") as f:

    for block in iter(
        lambda: f.read(1024 * 1024), b""
    ):
        sha.update(block)

checksum = sha.hexdigest()

expected = (
    "d985f4177c2bcd7b03455a05c1c8f2e755"
    "f55c9eb250accd052f05f877347e60"
)

print("\nSHA256:", checksum)
print("Trung khop file goc:", checksum == expected)

assert checksum == expected

# 3. Danh sach CWE cua OWASP
owasp_cwes = {
    22, 78, 79, 89, 90, 327,
    328, 330, 501, 614, 643
}

def get_cwe(name):

    match = re.search(
        r"CWE[-_]?(\d+)",
        name,
        re.IGNORECASE
    )

    return int(match.group(1)) if match else None


# 4. Doc truc tiep file ZIP
with zipfile.ZipFile(path, "r") as z:

    names = z.namelist()

    java_files = [
        name for name in names
        if name.lower().endswith(".java")
    ]

    manifest_files = [
        name for name in names
        if "manifest" in name.lower()
        or name.lower().endswith(".sarif")
    ]

    print("\nCAU TRUC DATASET")
    print("Tong thanh phan:", len(names))
    print("So file Java:", len(java_files))
    print("So file manifest:", len(manifest_files))

    print("\nDANH SACH FILE DAU TIEN")

    for name in names[:15]:
        print(name)

    print("\nMANIFEST")

    for name in manifest_files[:5]:
        print(name)

    # 5. Thong ke CWE
    counts = Counter(
        get_cwe(name)
        for name in java_files
        if get_cwe(name) is not None
    )

    print("\nSo CWE nhan dien tu duong dan:",
          len(counts))

    print("\nCWE CUNG PHAM VI OWASP")

    for cwe in sorted(owasp_cwes):

        print(f"CWE-{cwe}: {counts[cwe]} file")

    selected = [
        name for name in java_files
        if get_cwe(name) in owasp_cwes
    ]

    print("\nTong file Java cung CWE:",
          len(selected))

    # 6. Kiem tra mot so file mau
    print("\nKIEM TRA CAU TRUC MA NGUON")

    inspected = set()

    for name in selected:

        cwe = get_cwe(name)

        if cwe in inspected:
            continue

        code = z.read(name).decode(
            "utf-8", errors="replace"
        )

        print("\n" + "=" * 60)
        print("File:", name)
        print("CWE:", cwe)
        print("Do dai:", len(code))

        print("\nMA NGUON MAU:")
        print(code[:3000])

        inspected.add(cwe)

        if len(inspected) >= 3:
            break

print("\nHOAN THANH KIEM TRA JULIET JAVA")
