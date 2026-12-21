#!/usr/bin/env python3
"""Decode the compiler metadata of an Apple GPU (AGX) native compute binary.

The AGX backend stores a flatbuffer `AGCCodeGenerator.CompileReply` in the `__GPU_METADATA,__compute` section of
every native shader, and `AGCCodeGenerator.TelemetryStats` (key/value) in `__GPU_STATS_MD,__compute`. The field
layout is read at run time from the binary flatbuffer schema (BFBS) that ships inside the toolchain's AGX backend
(libapplegpu*-nt.dylib), so nothing proprietary is copied here and a toolchain update cannot silently shift fields.

Usage: tools/agx-meta.py <native.bin> [--json]
  <native.bin>: a serialized MTLBinaryArchive (fat mach-o, AppleGPU slice) or the extracted __compute section.

Reported per shader (main kernel and constant-calc prolog phases):
  temporary_register_count  GPRs per thread (drives occupancy; maxTotalThreadsPerThreadgroup drops below 1024 when high)
  spill_buffer_bytes        private (stack) memory per thread: register spills + non-promoted local arrays
  per_thread_local_memory_spill_bytes / per_simdgroup_local_memory_spill_bytes: spills placed in threadgroup memory
  user_local_memory_bytes   static threadgroup memory
  total/load/store/branch/sample_instruction_count, has_loop, shader_complexity
"""
import glob, json, os, struct, subprocess, sys

BT = ['None', 'UType', 'Bool', 'Byte', 'UByte', 'Short', 'UShort', 'Int', 'UInt', 'Long', 'ULong', 'Float', 'Double',
      'String', 'Vector', 'Obj', 'Union', 'Array', 'Vector64']
FMT = {'Bool': '?', 'Byte': 'b', 'UByte': 'B', 'Short': 'h', 'UShort': 'H', 'Int': 'i', 'UInt': 'I', 'Long': 'q',
       'ULong': 'Q', 'Float': 'f', 'Double': 'd', 'UType': 'B'}


class T:
    def __init__(s, b, pos):
        s.b, s.pos = b, pos
        s.vt = pos - struct.unpack_from('<i', b, pos)[0]
        s.vs = struct.unpack_from('<H', b, s.vt)[0]

    def off(s, i):
        o = 4 + 2 * i
        return struct.unpack_from('<H', s.b, s.vt + o)[0] if o < s.vs else 0

    def scalar(s, i, fmt, dflt=0):
        o = s.off(i)
        return struct.unpack_from('<' + fmt, s.b, s.pos + o)[0] if o else dflt

    def ref(s, i):
        o = s.off(i)
        if not o:
            return None
        p = s.pos + o
        return p + struct.unpack_from('<I', s.b, p)[0]

    def str(s, i):
        p = s.ref(i)
        if p is None:
            return None
        n = struct.unpack_from('<I', s.b, p)[0]
        return s.b[p + 4:p + 4 + n].decode(errors='replace')

    def table(s, i):
        p = s.ref(i)
        return T(s.b, p) if p is not None else None

    def vec_raw(s, i):
        p = s.ref(i)
        if p is None:
            return None, 0
        return p + 4, struct.unpack_from('<I', s.b, p)[0]

    def vec(s, i):
        p, n = s.vec_raw(i)
        if p is None:
            return []
        return [T(s.b, p + 4 * k + struct.unpack_from('<I', s.b, p + 4 * k)[0]) for k in range(n)]


def load_schema(b):
    root = T(b, struct.unpack_from('<I', b, 0)[0])
    objs = []
    for o in root.vec(0):
        fields = []
        for f in o.vec(1):
            ty = f.table(1)
            fields.append(dict(name=f.str(0), id=f.scalar(2, 'H'), base=BT[ty.scalar(0, 'b')],
                               elem=BT[ty.scalar(1, 'b')], index=ty.scalar(2, 'i', -1)))
        objs.append(dict(name=o.str(0), fields=sorted(fields, key=lambda x: x['id'])))
    return objs


def find_schema_lists():
    """Return a list of BFBS schemas (each a list of objects) from the installed AGX backend."""
    dev = os.environ.get('DEVELOPER_DIR', '/Applications/Xcode.app/Contents/Developer')
    env = dict(os.environ, DEVELOPER_DIR=dev)
    metal = subprocess.check_output(['xcrun', '-f', 'metal'], env=env, text=True).strip()
    lib = os.path.join(os.path.dirname(metal), '..', 'metal', 'current', 'lib')
    # libapplegpu25-nt serves macOS 26 (see `applegpu-nt -i`); fall back to the others
    cands = sorted(glob.glob(os.path.join(lib, 'libapplegpu*-nt.dylib')), key=lambda c: ('25' not in c, c))
    for c in cands:
        d = open(c, 'rb').read()
        res, p = [], 0
        while True:
            p = d.find(b'BFBS', p + 1)
            if p < 0:
                break
            if d.find(b'AGCCodeGenerator.', p, p + 60000) < 0:
                continue
            try:
                res.append(load_schema(d[p - 4:p - 4 + 400000]))
            except Exception:
                pass
            if len(res) >= 4:
                break
        if any(o['name'] == 'AGCCodeGenerator.CompileReply' for objs in res for o in objs):
            return res, c
    raise SystemExit('could not find the AGCCodeGenerator BFBS schema in the toolchain')


def decode(t, schemas, objname, schemas_list, depth=0):
    o = schemas[objname]
    r = {}
    for f in o['fields']:
        i, base = f['id'], f['base']
        if not t.off(i):
            continue
        if base in FMT:
            r[f['name']] = t.scalar(i, FMT[base])
        elif base == 'String':
            r[f['name']] = t.str(i)
        elif base == 'Obj':
            sub = t.table(i)
            tgt = schemas_list[f['index']]['name']
            if sub is not None and tgt in schemas and depth < 4:
                r[f['name']] = decode(sub, schemas, tgt, schemas_list, depth + 1)
        elif base == 'Vector':
            if f['elem'] == 'Obj':
                tgt = schemas_list[f['index']]['name']
                r[f['name']] = [decode(x, schemas, tgt, schemas_list, depth + 1) for x in t.vec(i)] if depth < 4 else '...'
            elif f['elem'] == 'String':
                p, n = t.vec_raw(i)
                vals = []
                for k in range(n):
                    q = p + 4 * k + struct.unpack_from('<I', t.b, p + 4 * k)[0]
                    m = struct.unpack_from('<I', t.b, q)[0]
                    vals.append(t.b[q + 4:q + 4 + m].decode(errors='replace'))
                r[f['name']] = vals
            elif f['elem'] in FMT:
                p, n = t.vec_raw(i)
                sz = struct.calcsize(FMT[f['elem']])
                vals = [struct.unpack_from('<' + FMT[f['elem']], t.b, p + sz * k)[0] for k in range(min(n, 64))]
                r[f['name']] = vals if f['name'] != 'static_constants' else '%d bytes' % n
    return r


def macho_sections(d):
    ncmds = struct.unpack_from('<I', d, 16)[0]
    off, r = 32, {}
    for _ in range(ncmds):
        cmd, sz = struct.unpack_from('<II', d, off)
        if cmd == 0x19:
            nsect = struct.unpack_from('<I', d, off + 64)[0]
            for i in range(nsect):
                s = off + 72 + 80 * i
                sect = d[s:s + 16].rstrip(b'\0').decode()
                seg = d[s + 16:s + 32].rstrip(b'\0').decode()
                _, size, fo = struct.unpack_from('<QQI', d, s + 32)
                r[seg + ',' + sect] = d[fo:fo + size]
        off += sz
    return r


def gpu_slice(d):
    magic = struct.unpack_from('>I', d, 0)[0]
    if magic in (0xcbfebabe, 0xcafebabe):
        n = struct.unpack_from('>I', d, 4)[0]
        for i in range(n):
            ct, cs, off, sz, al = struct.unpack_from('>iiIII', d, 8 + 20 * i)
            if ct == 0x1000013:
                return d[off:off + sz]
        raise SystemExit('no AppleGPU slice')
    return d


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    d = gpu_slice(open(sys.argv[1], 'rb').read())
    secs = macho_sections(d)
    if '__TEXT,__compute' in secs:  # whole archive slice -> the compute section is itself a mach-o
        secs = macho_sections(secs['__TEXT,__compute'])
    lists, src = find_schema_lists()
    out = {'schema_source': src}
    for objs in lists:
        sch = {o['name']: o for o in objs}
        md = secs.get('__GPU_METADATA,__compute')
        if md and 'AGCCodeGenerator.CompileReply' in sch:
            out['compile_reply'] = decode(T(md, struct.unpack_from('<I', md, 0)[0]), sch,
                                          'AGCCodeGenerator.CompileReply', objs)
        st = secs.get('__GPU_STATS_MD,__compute')
        if st and 'AGCCodeGenerator.TelemetryStats' in sch:
            r = decode(T(st, struct.unpack_from('<I', st, 0)[0]), sch, 'AGCCodeGenerator.TelemetryStats', objs)
            out['telemetry'] = dict(zip(r.get('keys', []), r.get('values', [])))
    text = secs.get('__TEXT,__text')
    out['text_bytes'] = len(text) if text else None
    if '--json' in sys.argv:
        print(json.dumps(out, indent=1))
        return
    cr = out.get('compile_reply', {})
    ci = cr.get('common_info', {})
    keys = ['temporary_register_count', 'shared_register_count', 'spill_buffer_bytes',
            'per_thread_local_memory_spill_bytes', 'per_simdgroup_local_memory_spill_bytes',
            'thread_invariant_spill_buffer_bytes', 'entry_spill_buffer_bytes', 'user_local_memory_bytes',
            'total_instruction_count', 'load_instruction_count', 'store_instruction_count',
            'branch_instruction_count', 'sample_instruction_count', 'has_loop', 'shader_complexity',
            'largest_ipr_bytes']
    print('main shader (_agc.main):')
    for k in keys:
        print('  %-40s %s' % (k, ci.get(k, 0)))
    for ph in ci.get('const_calc_phases', []) or []:
        print('  const-calc phase %-23s regs %s' % (ph.get('name'), ph.get('temporary_register_count')))
    print('  %-40s %s' % ('__text bytes (main + prolog)', out['text_bytes']))


if __name__ == '__main__':
    main()
