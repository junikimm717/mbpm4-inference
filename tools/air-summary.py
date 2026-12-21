#!/usr/bin/env python3
"""Summarize an AIR (LLVM IR) kernel for review: memory ops by address space and width, conversions, barriers,
private allocas, loops, math intrinsics.

Usage: tools/air-summary.py <file.ll> [more.ll ...]

Use it on spec.ll (the specialized AIR the driver compiled, see tools/metal-asm.sh). Note that spec.ll is taken
*before* the backend's own SROA/unroll passes: an `alloca` here is a candidate for stack use, the native
`Spilled bytes` / StackSize remark tells whether it survived.
"""
import re, sys
from collections import Counter

AS = {'1': 'device', '2': 'constant', '3': 'threadgroup', '0': 'thread'}


def ty_bits(t):
    t = t.strip()
    m = re.match(r'<(\d+) x (\w+)>', t)
    if m:
        n, e = int(m.group(1)), m.group(2)
        return '%dx%s' % (n, e)
    return t.split()[0]


def summarize(path):
    txt = open(path).read()
    loads, stores, conv, calls = Counter(), Counter(), Counter(), Counter()
    allocas, barriers, loops = [], 0, 0
    for line in txt.splitlines():
        s = line.strip()
        m = re.search(r'= load (.+?), (.+?) addrspace\((\d)\)\*', s)
        if m:
            loads['%s %s' % (AS.get(m.group(3), m.group(3)), ty_bits(m.group(1)))] += 1
            continue
        m = re.search(r'= load (.+?), (\S+?)\* ', s)
        if m and 'addrspace' not in s:
            loads['thread %s' % ty_bits(m.group(1))] += 1
            continue
        m = re.match(r'store ((?:<\d+ x \w+>)|\S+) .*?addrspace\((\d)\)\*', s)
        if m:
            stores['%s %s' % (AS.get(m.group(2), m.group(2)), ty_bits(m.group(1)))] += 1
            continue
        m = re.search(r'= (fpext|fptrunc|sitofp|uitofp|fptosi|fptoui) (\S+(?: x \S+>)?)', s)
        if m:
            conv[m.group(1)] += 1
        if ' alloca ' in s:
            allocas.append(s.split('=')[0].strip() + ' = ' + s.split('alloca')[1].split(',')[0].strip())
        for c in re.findall(r'call [^@]*@(air\.[\w.]+|llvm\.[\w.]+)', s):
            c = re.sub(r'\.(v\d+)?[fi]\d+$', '', c)
            if 'barrier' in c:
                barriers += 1
            calls[c] += 1
        if 'llvm.loop' in s and s.startswith('br '):
            loops += 1
    print('== %s' % path)
    print('  device/threadgroup/thread loads :', ', '.join('%s:%d' % kv for kv in sorted(loads.items())))
    print('  stores                          :', ', '.join('%s:%d' % kv for kv in sorted(stores.items())))
    print('  conversions                     :', ', '.join('%s:%d' % kv for kv in sorted(conv.items())) or '-')
    print('  barriers                        :', barriers)
    print('  loops (back-edges with metadata):', loops)
    print('  allocas (pre-backend)           :', '; '.join(allocas) or '-')
    top = [kv for kv in calls.most_common() if 'barrier' not in kv[0] and 'lifetime' not in kv[0]][:12]
    print('  intrinsics                      :', ', '.join('%s:%d' % kv for kv in top))


if __name__ == '__main__':
    for p in sys.argv[1:]:
        summarize(p)
