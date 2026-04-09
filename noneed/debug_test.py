"""
debug_test.py - diagnose why test dataset builds 0 samples
"""
import os
import xml.etree.ElementTree as ET
from collections import Counter

TEST_INKML_DIR = r"E:\Backup-05-11-2025\rsd-gpusys\RSD-MATH2\2026-DATASETS\CROHME\crohme2019\test"
TEST_LABEL     = r"E:\Backup-05-11-2025\rsd-gpusys\RSD-MATH2\2026-DATASETS\CROHME\crohme2019_test.txt"

NS = {"ink": "http://www.w3.org/2003/InkML"}
WRAPPER_LABELS = {
    "Segmentation","Connected Strk","From ITF",
    "by hand","By Hand","segmentation","connected strk","from itf"
}

print("=" * 60)
print("TEST DATASET DIAGNOSIS")
print("=" * 60)

# 1. Check paths exist
print(f"\n1. PATH CHECK")
print(f"   test inkml dir exists : {os.path.isdir(TEST_INKML_DIR)}")
print(f"   test label exists     : {os.path.isfile(TEST_LABEL)}")

# 2. Count files
if os.path.isdir(TEST_INKML_DIR):
    files = [f for f in os.listdir(TEST_INKML_DIR) if f.endswith('.inkml')]
    print(f"\n2. FILES IN TEST DIR: {len(files)}")
    print(f"   Sample: {files[:5]}")
else:
    print("\n2. TEST DIR NOT FOUND - check path")
    exit()

# 3. Check label file format
print(f"\n3. TEST LABEL FILE")
if os.path.isfile(TEST_LABEL):
    with open(TEST_LABEL, encoding="utf-8") as f:
        lines = [l.strip() for l in f if l.strip()]
    print(f"   Total lines : {len(lines)}")
    print(f"   First 3 lines:")
    for l in lines[:3]:
        print(f"     {l[:80]}")

    # check stems match filenames
    label_stems = set()
    for line in lines:
        if "\t" in line:
            path = line.split("\t")[0].strip()
        else:
            path = line.split()[0]
        stem = os.path.splitext(os.path.basename(path))[0]
        label_stems.add(stem)

    file_stems = set(f.replace('.inkml','') for f in files)
    common     = label_stems & file_stems
    print(f"\n   Label stems  : {len(label_stems)}")
    print(f"   File stems   : {len(file_stems)}")
    print(f"   Common       : {len(common)}")
    if len(common) == 0:
        print("   *** NO OVERLAP - label paths don't match filenames ***")
        print(f"   Sample label stem : {list(label_stems)[:3]}")
        print(f"   Sample file stem  : {list(file_stems)[:3]}")
else:
    print("   LABEL FILE NOT FOUND")
    # try to find test label file
    parent = os.path.dirname(TEST_INKML_DIR)
    print(f"\n   Searching for test label in {parent}:")
    for root, dirs, fs in os.walk(parent):
        for f in fs:
            if 'test' in f.lower() and f.endswith('.txt'):
                print(f"   Found: {os.path.join(root,f)}")
        break

# 4. Check inkml structure of first test file
print(f"\n4. INKML STRUCTURE (first test file)")
if files:
    path = os.path.join(TEST_INKML_DIR, files[0])
    try:
        root = ET.parse(path).getroot()
        print(f"   File: {files[0]}")
        print(f"   Root: {root.tag}")
        traces = root.findall("ink:trace", NS)
        print(f"   Traces: {len(traces)}")
        for tg in root.findall("ink:traceGroup", NS):
            ann = tg.find("ink:annotation", NS)
            label = (ann.text or "NO_ANN").strip() if ann is not None else "NO_ANN"
            ch  = tg.findall("ink:traceGroup", NS)
            tvs = tg.findall("ink:traceView", NS)
            print(f"   L1 traceGroup: ann='{label}'  children={len(ch)}  traceViews={len(tvs)}")
    except Exception as e:
        print(f"   ERROR: {e}")

# 5. Check what wrapper labels test files use
print(f"\n5. WRAPPER LABEL DISTRIBUTION IN TEST FILES")
wrapper_counts = Counter()
sample_files   = files[:50]
for fname in sample_files:
    path = os.path.join(TEST_INKML_DIR, fname)
    try:
        root = ET.parse(path).getroot()
        for tg in root.findall("ink:traceGroup", NS):
            ann   = tg.find("ink:annotation", NS)
            label = (ann.text or "NO_ANN").strip() if ann is not None else "NO_ANN"
            wrapper_counts[label] += 1
            break
    except:
        wrapper_counts["PARSE_ERROR"] += 1

for label, cnt in wrapper_counts.most_common():
    known = "✓ known" if label in WRAPPER_LABELS else "✗ UNKNOWN"
    print(f"   '{label}': {cnt}  {known}")

print("\n" + "=" * 60)
