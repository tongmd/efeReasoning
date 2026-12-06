#!/usr/bin/env python3
"""Add per-dim upper-bound (max) support to eval_online.py goal_region filter.

Backward compatible: min-only calls behave identically.
"""
p = "/root/le-wm/eval_online.py"
src = open(p).read()

old = """        gmin = np.asarray(list(gr.min), dtype=float).reshape(1, -1)
        in_region = (col.reshape(len(col), -1) > gmin).all(axis=1)"""
new = """        col2 = col.reshape(len(col), -1)
        in_region = np.ones(len(col), dtype=bool)
        if gr.get("min") is not None:
            gmin = np.asarray(list(gr.min), dtype=float).reshape(1, -1)
            in_region &= (col2 > gmin).all(axis=1)
        if gr.get("max") is not None:
            gmax = np.asarray(list(gr.max), dtype=float).reshape(1, -1)
            in_region &= (col2 <= gmax).all(axis=1)"""
assert src.count(old) == 1, "region-filter anchor not found (already patched?)"
src = src.replace(old, new)

oldp = '''        print(f"goal_region filter {gr.col} > {list(gr.min)}: "'''
newp = '''        print(f"goal_region filter {gr.col} min={gr.get('min')} max={gr.get('max')}: "'''
assert src.count(oldp) == 1, "print anchor not found"
src = src.replace(oldp, newp)

open(p, "w").write(src)
print("eval_online.py patched: goal_region.max supported")
