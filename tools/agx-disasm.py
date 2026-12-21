#!/usr/bin/env python3
"""Attempt to disassemble an AGX native shader with dougallj/applegpu (tools/third_party/applegpu) and MEASURE how
much of it decodes.

applegpu targets G13 (M1). The M4 Pro is G16 ("agx3" backend): its encoding is different. A known 4-instruction
kernel (c[i] = a[i] + b[i] on uint4) decodes as fcmpsel/fmul16 garbage on G16, so even bytes that "decode" are not
trustworthy. This script therefore prints, besides the listing, a coverage line and a plausibility check:
  - decoded%:   bytes matched by some G13 encoding (upper bound on what could be right)
  - plausible:  whether the first instruction and the `stop` terminator look like a G13 compute shader
Treat the listing as unreadable unless `plausible` is yes. Use tools/metal-native (driver statistics) and
tools/agx-meta.py (compiler metadata) for G16 numbers instead.

Usage: tools/agx-disasm.py <shader.bin> [--list]
"""
import os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, 'third_party', 'applegpu'))
try:
    import applegpu  # noqa: E402
except Exception as e:  # pragma: no cover
    raise SystemExit('applegpu not found under tools/third_party/applegpu: %s' % e)


def disasm(code):
    p, ok, bad, rows, mnems = 0, 0, 0, [], []
    while p < len(code):
        n = applegpu.opcode_to_number(code[p:])
        length, asm = 2, None
        for o in applegpu.instruction_descriptors:
            if o.matches(n):
                try:
                    length = o.decode_size(n)
                    asm = str(o.disassemble(n, pc=p))
                    mn = o.decode_mnem(n)
                except Exception:
                    asm, length = None, 2
                break
        if asm is None:
            bad += 2
            rows.append('%5x: %-20s <no G13 decode>' % (p, code[p:p + 2].hex()))
        else:
            ok += length
            mnems.append(mn)
            rows.append('%5x: %-20s %s' % (p, code[p:p + length].hex(), asm))
        p += max(length, 2)
    return ok, bad, rows, mnems


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    code = open(sys.argv[1], 'rb').read()
    # the compiler pads with `trap` (0x0008) words
    while len(code) > 2 and code[-2:] == b'\x08\x00':
        code = code[:-2]
    import io, contextlib
    with contextlib.redirect_stdout(io.StringIO()):  # applegpu prints TODO noise on import/decode
        ok, bad, rows, mnems = disasm(code)
    tot = ok + bad
    plausible = bool(mnems) and mnems[-1] == 'stop' and bad == 0
    print('# applegpu (G13) decode of %s: %d bytes, decoded %d (%.1f%%), undecodable %d, plausible=%s'
          % (os.path.basename(sys.argv[1]), tot, ok, 100.0 * ok / max(tot, 1), bad, 'yes' if plausible else 'NO'))
    if not plausible:
        print('# NOT a valid listing: G16 encodings differ from G13; do not read instructions from it.')
    if '--list' in sys.argv:
        print('\n'.join(rows))


if __name__ == '__main__':
    main()
