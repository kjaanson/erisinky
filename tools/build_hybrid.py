#!/usr/bin/env python3
"""Build an Inkling 2 Mini GGUF whose MoE experts are the model's native NVFP4 weights.

Takes every tensor from BASE (e.g. LM Studio's Q4_K_M) except the expert gate_up / down matrices of the layers where
DONOR stores them as NVFP4 (Unsloth's mainline-layout UD files: layers 0-19); those, and their per-expert f32 scales,
come from DONOR byte for byte. Layers whose native experts are MXFP8 (20-23) keep BASE's experts.

usage: build_hybrid.py BASE.gguf DONOR.gguf OUT.gguf
Standard library only. Tensor data is streamed, nothing is held in memory.
"""
import os
import re
import struct
import sys

NVFP4 = 40


class Reader:
    def __init__(self, path):
        self.f = open(path, 'rb')
        self.buf = self.f.read(64 << 20)  # the header (KV + tensor infos) fits easily
        self.o = 0

    def rd(self, fmt):
        v = struct.unpack_from(fmt, self.buf, self.o)
        self.o += struct.calcsize(fmt)
        return v[0]

    def rs(self):
        n = self.rd('<Q')
        s = self.buf[self.o:self.o + n].decode('utf8')
        self.o += n
        return s

    def skip_val(self, t):
        sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
        if t in sizes:
            v = struct.unpack_from({1: '<B', 2: '<H', 4: '<I', 8: '<Q'}[sizes[t]], self.buf, self.o)[0]
            if t == 6:
                v = struct.unpack_from('<f', self.buf, self.o)[0]
            self.o += sizes[t]
            return v
        if t == 8:
            return self.rs()
        if t == 9:
            at = self.rd('<I')
            n = self.rd('<Q')
            for _ in range(n):
                self.skip_val(at)
            return None
        raise ValueError(f'gguf value type {t}')


def parse(path):
    r = Reader(path)
    assert r.buf[:4] == b'GGUF', path
    r.o = 4
    version = r.rd('<I')
    n_t = r.rd('<Q')
    n_kv = r.rd('<Q')
    kv_start = r.o
    align = 32
    for _ in range(n_kv):
        k = r.rs()
        t = r.rd('<I')
        v = r.skip_val(t)
        if k == 'general.alignment':
            align = v
    kv_end = r.o
    tensors = []
    for _ in range(n_t):
        name = r.rs()
        nd = r.rd('<I')
        dims = [r.rd('<Q') for _ in range(nd)]
        ty = r.rd('<I')
        off = r.rd('<Q')
        tensors.append({'name': name, 'dims': dims, 'type': ty, 'off': off})
    data_start = (r.o + align - 1) // align * align
    size = os.path.getsize(path)
    # sizes from the offsets (tensor data is laid out in offset order)
    order = sorted(tensors, key=lambda t: t['off'])
    for a, b in zip(order, order[1:] + [None]):
        end = b['off'] if b else size - data_start
        a['size'] = end - a['off']
    for t in tensors:
        t['path'] = path
        t['abs'] = data_start + t['off']
    return {'version': version, 'kv_raw': r.buf[kv_start:kv_end], 'n_kv': n_kv, 'align': align,
            'tensors': tensors, 'by_name': {t['name']: t for t in tensors}}


def type_bytes(t):
    """exact data bytes of a tensor (without the alignment padding the offset gaps include)"""
    blk = {0: (4, 1), 1: (2, 1), 30: (2, 1), 6: (22, 32), 8: (34, 32), 12: (144, 256), 13: (176, 256), 14: (210, 256),
           NVFP4: (36, 64)}[t['type']]
    n = 1
    for d in t['dims']:
        n *= d
    return n // blk[1] * blk[0]


def main():
    base_p, donor_p, out_p = sys.argv[1:4]
    base, donor = parse(base_p), parse(donor_p)
    out = []
    swapped = []
    for t in base['tensors']:
        m = re.match(r'blk\.(\d+)\.(ffn_gate_up_exps|ffn_down_exps)\.weight$', t['name'])
        d = donor['by_name'].get(t['name']) if m else None
        if d is not None and d['type'] == NVFP4:
            assert d['dims'] == t['dims'], (t['name'], d['dims'], t['dims'])
            sc = donor['by_name'][t['name'].replace('.weight', '.scale')]
            out.append(d)
            out.append(sc)
            swapped.append(t['name'])
        else:
            out.append(t)
    align = base['align']
    # header: magic, version, n_tensors, n_kv, KV (verbatim), tensor infos
    infos = bytearray()
    off = 0
    for t in out:
        nb = t['name'].encode()
        infos += struct.pack('<Q', len(nb)) + nb + struct.pack('<I', len(t['dims']))
        infos += b''.join(struct.pack('<Q', d) for d in t['dims'])
        infos += struct.pack('<IQ', t['type'], off)
        t['new_off'] = off
        off = (off + type_bytes(t) + align - 1) // align * align
    head = b'GGUF' + struct.pack('<IQQ', base['version'], len(out), base['n_kv']) + base['kv_raw'] + bytes(infos)
    pad = (-len(head)) % align
    files = {}
    tmp = out_p + '.part'
    with open(tmp, 'wb') as f:
        f.write(head + b'\0' * pad)
        data_start = f.tell()
        for i, t in enumerate(out):
            assert f.tell() == data_start + t['new_off']
            src = files.setdefault(t['path'], open(t['path'], 'rb'))
            src.seek(t['abs'])
            left = type_bytes(t)
            while left:
                chunk = src.read(min(left, 64 << 20))
                assert chunk, t['name']
                f.write(chunk)
                left -= len(chunk)
            f.write(b'\0' * ((-f.tell()) % align))
            if i % 50 == 0:
                print(f'  {i}/{len(out)} tensors, {f.tell() / 1e9:.1f} GB', flush=True)
    os.replace(tmp, out_p)
    print(f'swapped {len(swapped)} expert tensors to NVFP4 ({swapped[0]} .. {swapped[-1]})')
    print(f'{out_p}: {os.path.getsize(out_p) / 1e9:.2f} GB (base {os.path.getsize(base_p) / 1e9:.2f} GB)')


if __name__ == '__main__':
    main()
