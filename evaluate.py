#!/usr/bin/env python3
"""Tiny honest evaluation for AskMyDocs India: python3 evaluate.py

Checks grounded answers AND refusals. A document assistant that answers
everything is worse than one that says "not found" — so half the cases
here must be refused.
"""
import os
from app import DocIndex

CASES = [
    ("What is the electricity bill amount and due date?", ["1,486"], False),
    ("What is the student's CGPA and college?", ["8.40"], False),
    ("What is the passport number?", [], True),
    ("What is the bank account number?", [], True),
    ("What is the Aadhaar number?", [], True),
]

def main():
    here = os.path.dirname(os.path.abspath(__file__))
    idx = DocIndex(os.path.join(here, "sample_docs"))
    passed = 0
    for q, must_contain, must_refuse in CASES:
        ans = idx.ask(q)
        refused = ans.startswith("Not found")
        ok = (refused == must_refuse) and all(s in ans for s in must_contain)
        passed += ok
        print(f"{'PASS' if ok else 'FAIL'}  {q}")
        print(f"      -> {ans.splitlines()[0][:110]}")
    print(f"\n{passed}/{len(CASES)} passed "
          f"({sum(1 for c in CASES if c[2])} refusal cases included)")

if __name__ == "__main__":
    main()
