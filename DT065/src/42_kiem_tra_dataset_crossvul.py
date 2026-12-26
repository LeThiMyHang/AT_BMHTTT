
import zipfile
import hashlib
import json
import re

from pathlib import Path, PurePosixPath
from collections import Counter

folder = Path("external_datasets")
path = folder / "crossvul.zip"

assert path.is_file(), "Khong tim thay crossvul.zip"

print("KIEM TRA DATASET CROSSVUL")
print("Ten file:", path.name)

print(
    "Dung luong MB:",
    round(path.stat().st_size / 1000000, 2)
)

# 1. Kiem tra MD5
md5 = hashlib.md5()

with open(path, "rb") as f:

    for block in iter(
        lambda: f.read(1024 * 1024), b""
    ):
        md5.update(block)

checksum = md5.hexdigest()

expected = "aa95465e9dc98ce222ab2f3aa7af5997"

print("\nMD5:", checksum)
print("Trung khop file goc:", checksum == expected)

assert checksum == expected, "File khong khop MD5"

# 2. Danh sach CWE da huan luyen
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


# 3. Doc cau truc ZIP
with zipfile.ZipFile(path) as z:

    entries = [
        item for item in z.infolist()
        if not item.is_dir()
    ]

    names = [
        item.filename for item in entries
    ]

    print("\nCAU TRUC DATASET")
    print("Tong so file:", len(names))

    print("\n20 FILE DAU TIEN")

    for name in names[:20]:
        print(name)

    # 4. Tim cac file Java
    java_files = [
        name for name in names
        if name.lower().endswith(".java")
        or "java" in [
            p.lower()
            for p in PurePosixPath(name).parts[:-1]
        ]
    ]

    print("\nSo file Java:", len(java_files))

    print("\n10 FILE JAVA DAU TIEN")

    for name in java_files[:10]:
        print(name)

    # 5. Kiem tra nhan good/bad
    good_files = [
        name for name in java_files
        if PurePosixPath(name).name.startswith("good_")
    ]

    bad_files = [
        name for name in java_files
        if PurePosixPath(name).name.startswith("bad_")
    ]

    print("\nPHAN BO TEN FILE")

    print("Good:", len(good_files))
    print("Bad:", len(bad_files))

    print(
        "Khac:",
        len(java_files)
        - len(good_files)
        - len(bad_files)
    )

    # 6. Thong ke CWE theo duong dan
    counts = Counter(
        get_cwe(name)
        for name in java_files
    )

    print("\nCWE CUNG PHAM VI OWASP")

    for cwe in sorted(owasp_cwes):
        print(f"CWE-{cwe}: {counts[cwe]}")

    print(
        "Tong file cung CWE:",
        sum(counts[cwe] for cwe in owasp_cwes)
    )

    print(
        "So file chua nhan dien CWE:",
        counts[None]
    )

    # 7. Tim metadata
    metadata_files = [
        name for name in names
        if name.lower().endswith(".json")
        and "metadata" in name.lower()
    ]

    print("\nDANH SACH METADATA")

    for name in metadata_files:
        print(name)

    # 8. Kiem tra cau truc metadata
    for name in metadata_files:

        data = json.loads(
            z.read(name)
        )

        print("\nMETADATA:", name)
        print("Kieu du lieu:", type(data).__name__)
        print("So thanh phan:", len(data))

        if isinstance(data, list) and data:

            print("\nTHANH PHAN DAU TIEN")

            print(
                json.dumps(
                    data[0],
                    indent=2,
                    ensure_ascii=False
                )[:4000]
            )

        elif isinstance(data, dict):

            print(
                "Danh sach key:",
                list(data.keys())[:20]
            )

            if data:

                key = next(iter(data))

                print("Key dau tien:", key)

                print(
                    json.dumps(
                        data[key],
                        indent=2,
                        ensure_ascii=False
                    )[:4000]
                )

print("\nHOAN THANH KIEM TRA CROSSVUL")
