
import zipfile
import json
import re
import pandas as pd

from pathlib import Path, PurePosixPath
from collections import defaultdict, Counter

folder = Path("external_datasets")
path = folder / "crossvul.zip"

OWASP_CWES = {
    22, 78, 79, 89, 90, 327,
    328, 330, 501, 614, 643
}


def get_cwe(value):

    match = re.fullmatch(
        r"CWE[-_]?(\d+)",
        str(value).strip(),
        re.IGNORECASE
    )

    return int(match.group(1)) if match else None


def get_cves(value):

    return set(re.findall(
        r"CVE-\d{4}-\d+",
        str(value).upper()
    ))


# 1. Doc CVE cua Guo & Khan
guo = pd.read_csv(folder / "data_Java.csv")

guo_cves = set()

for value in guo["cve_id"]:
    guo_cves.update(get_cves(value))

print("LOC DATASET CROSSVUL")
print("So CVE duy nhat trong Guo:", len(guo_cves))

records = []
excluded = []
groups = defaultdict(list)

with zipfile.ZipFile(path) as z:

    # 2. Doc metadata
    metadata = json.loads(
        z.read("dataset_final_sorted/metadata.json")
    )

    metadata_index = defaultdict(list)

    for entry in metadata:

        for item in entry.get("files", []):

            database_name = item.get("database_name")

            if database_name:
                metadata_index[database_name].append(
                    (entry, item)
                )

    print("So ban ghi metadata:", len(metadata))

    # 3. Gom cap good va bad
    for item in z.infolist():

        if item.is_dir():
            continue

        p = PurePosixPath(item.filename)

        if p.parent.name.lower() != "java":
            continue

        match = re.fullmatch(
            r"(good|bad)_(\d+_\d+)",
            p.name
        )

        if not match:
            continue

        label, pair_id = match.groups()

        key = (str(p.parent), pair_id)

        groups[key].append(
            (label, item.filename)
        )

    print("So nhom cap ung vien:", len(groups))

    # 4. Kiem tra tung cap
    for (parent, pair_id), members in sorted(
        groups.items()
    ):

        def exclude(reason):

            excluded.append({
                "pair_id": pair_id,
                "folder": parent,
                "reason": reason
            })

        counts = Counter(
            label for label, _ in members
        )

        if counts != {"bad": 1, "good": 1}:

            exclude("missing_or_duplicate_pair")
            continue

        pair = dict(members)

        bad_path = pair["bad"]
        good_path = pair["good"]

        bad_name = PurePosixPath(bad_path).name
        good_name = PurePosixPath(good_path).name

        folder_cwe = PurePosixPath(parent).parent.name

        # 5. Doi chieu metadata
        candidates = []

        for entry, bad_item in metadata_index.get(
            bad_name, []
        ):

            if str(entry.get("cwe", "")).upper() != folder_cwe.upper():
                continue

            good_items = [
                item for item in entry.get("files", [])
                if item.get("database_name") == good_name
            ]

            if len(good_items) == 1:

                candidates.append(
                    (entry, bad_item, good_items[0])
                )

        if len(candidates) != 1:

            exclude("metadata_missing_or_ambiguous")
            continue

        entry, bad_item, good_item = candidates[0]

        original_bad = str(
            bad_item.get("original_name", "")
        )

        original_good = str(
            good_item.get("original_name", "")
        )

        # Chi lay tep Java thuc su
        if not (
            original_bad.lower().endswith(".java")
            and original_good.lower().endswith(".java")
        ):

            exclude("not_java")
            continue

        if original_bad != original_good:

            exclude("different_original_names")
            continue

        # 6. Doc ma nguon
        try:

            bad_code = z.read(bad_path).decode("utf-8-sig")
            good_code = z.read(good_path).decode("utf-8-sig")

        except UnicodeDecodeError:

            exclude("encoding_error")
            continue

        if not bad_code.strip() or not good_code.strip():

            exclude("empty_code")
            continue

        if bad_code.strip() == good_code.strip():

            exclude("identical_before_after")
            continue

        # 7. Kiem tra CWE va CVE
        cwe = get_cwe(folder_cwe)

        cve = str(entry.get("cve", ""))

        current_cves = get_cves(cve)

        overlap_guo = bool(
            current_cves & guo_cves
        )

        records.append({
            "pair_id": parent + "/" + pair_id,
            "cwe_id": folder_cwe,
            "cve_id": cve,
            "commit_url": entry.get("url", ""),
            "file_name": original_bad,
            "vul_code": bad_code,
            "patch": good_code,
            "in_scope": cwe in OWASP_CWES,
            "known_cve": bool(current_cves),
            "overlap_guo_cve": overlap_guo
        })


# 8. Tong hop dataset
df = pd.DataFrame(records)

assert not df.empty, "Khong co cap hop le"
assert df["pair_id"].is_unique

excluded_df = pd.DataFrame(
    excluded,
    columns=["pair_id", "folder", "reason"]
)

print("\nKET QUA LOC DATASET")

print("So cap hop le:", len(df))
print("So cap bi loai:", len(excluded))

print("\nLY DO LOAI")

print(excluded_df["reason"].value_counts())

print("\nPHAM VI CWE")

print(
    "So cap cung CWE:",
    int(df["in_scope"].sum())
)

print(
    "So cap ngoai CWE:",
    int((~df["in_scope"]).sum())
)

print("\nPHAN BO CWE")

print(df["cwe_id"].value_counts().to_string())

# 9. Kiem tra trung CVE voi Guo
print("\nKIEM TRA TRUNG CVE VOI GUO")

print(
    "So cap trung CVE:",
    int(df["overlap_guo_cve"].sum())
)

print(
    "So cap khong co CVE xac dinh:",
    int((~df["known_cve"]).sum())
)

eligible = df[
    df["known_cve"]
    & ~df["overlap_guo_cve"]
]

print(
    "So cap co CVE va khong trung Guo:",
    len(eligible)
)

print(
    "Trong do cung CWE OWASP:",
    int(eligible["in_scope"].sum())
)

# 10. Kiem tra trung lap ma nguon
print("\nKIEM TRA TRUNG LAP")

print(
    "Vulnerable code trung lap:",
    df["vul_code"].duplicated().sum()
)

print(
    "Patched code trung lap:",
    df["patch"].duplicated().sum()
)

print("\nVI DU CAP HOP LE")

print(
    df[[
        "cwe_id",
        "cve_id",
        "file_name",
        "in_scope",
        "overlap_guo_cve"
    ]].head(10).to_string(index=False)
)

# 11. Luu ket qua
df.to_csv(
    folder / "crossvul_java_pairs.csv",
    index=False
)

excluded_df.to_csv(
    folder / "crossvul_excluded_pairs.csv",
    index=False
)

print("\nDa luu crossvul_java_pairs.csv")
print("Da luu crossvul_excluded_pairs.csv")
print("HOAN THANH LOC DATASET CROSSVUL")
