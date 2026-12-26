import zipfile
from pathlib import Path

path = next(
    Path("external_datasets").glob("*juliet*.zip")
)

with zipfile.ZipFile(path) as z:
    content = z.read("Java/manifest.xml")

lines = content.decode("utf-8").splitlines()

print("KIEM TRA MANIFEST XML")
print("Tong so dong:", len(lines))

print("\nCAU TRUC DAU FILE")

for i in range(15):
    print(f"{i+1}: {lines[i]}")

print("\nKHU VUC XML BI LOI")

for i in range(50070, min(50096, len(lines))):

    marker = " <-- LOI" if i + 1 == 50084 else ""

    print(f"{i+1}: {lines[i]}{marker}")