import os
import sys

root = sys.argv[1] if len(sys.argv) > 1 else "data/raw"
exts = (".jpg", ".jpeg", ".png")

total = 0
for folder in sorted(os.listdir(root)):
    path = os.path.join(root, folder)
    if os.path.isdir(path):
        n = len([f for f in os.listdir(path) if f.lower().endswith(exts)])
        total += n
        print(f"{folder}: {n}")
print("Total:", total)
