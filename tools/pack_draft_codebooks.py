"""Pack the Raon-1 mini DFlash2 checkpoint's BF16 codebooks without loss."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import struct

import numpy as np


def pack_codebook(source, out, name):
    offsets = np.zeros(source.shape[0], np.uint32)
    modes = np.zeros(source.shape[0], np.uint16)
    widths = np.array([2, 3, 4, 8], np.uint8)
    position = 0
    source_hash = sha256()
    packed_hash = sha256()

    with (out / f"{name}.bin").open("xb") as stream:
        for row in range(0, source.shape[0], 2048):
            original = source[row:row + 2048].reshape(-1, 8, 32)
            exponents = (original >> 7) & 255
            base = exponents.min(axis=-1)
            span = exponents.max(axis=-1) - base
            mode = np.select([span <= 3, span <= 7, span <= 15], [0, 1, 2], default=3).astype(np.uint8)
            width = widths[mode]
            delta = (exponents - base[..., None]).astype(np.uint8)
            sign_mantissa = (((original >> 8) & 128) | (original & 127)).astype(np.uint8)

            # Each page has an exponent base, 32 sign/mantissa bytes, and the packed exponent deltas.
            sizes = (33 + 4 * width).ravel().astype(np.uint32)
            starts = (np.cumsum(sizes, dtype=np.uint32) - sizes).reshape(-1, 8)
            end = row + len(original)
            offsets[row:end] = starts[:, 0] + position
            modes[row:end] = np.sum(mode.astype(np.uint16) << (2 * np.arange(8, dtype=np.uint16)), axis=1)

            payload = np.zeros(int(sizes.sum()), np.uint8)
            payload[starts] = base
            mantissa_positions = starts[..., None] + 1 + np.arange(32, dtype=np.uint32)
            payload[mantissa_positions] = sign_mantissa

            restored = np.empty_like(original)
            for bits in widths:
                selected = width == bits
                pages = starts[selected]
                exponent_positions = pages[:, None] + 33 + np.arange(4 * int(bits), dtype=np.uint32)
                shifts = np.arange(bits, dtype=np.uint8)
                delta_bits = ((delta[selected][..., None] >> shifts) & 1).reshape(-1, 32 * int(bits))
                payload[exponent_positions] = np.packbits(delta_bits, axis=-1, bitorder="little")
                decoded = np.unpackbits(payload[exponent_positions], axis=-1, bitorder="little").reshape(-1, 32, bits)
                exponent = payload[pages, None].astype(np.uint16) + (decoded << shifts).sum(axis=-1)
                mantissa = payload[mantissa_positions[selected]].astype(np.uint16)
                restored[selected] = (exponent << 7) | ((mantissa & 128) << 8) | (mantissa & 127)
            if not np.array_equal(original, restored):
                raise ValueError(f"{name} codebook did not round trip at row {row}")
            stream.write(memoryview(payload))
            packed_hash.update(memoryview(payload))
            source_hash.update(memoryview(original).cast("B"))
            position += len(payload)

    offsets.tofile(out / f"{name}.offsets")
    modes.tofile(out / f"{name}.modes")
    for index in (offsets, modes):
        packed_hash.update(memoryview(index).cast("B"))
    return {"source_bits_sha256": source_hash.hexdigest(), "packed_sha256": packed_hash.hexdigest()}


def pack(model, out):
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError(f"packed codebook output directory must be empty: {out}")
    checkpoint = model / "dflash2/model.safetensors"
    with checkpoint.open("rb") as stream:
        header_size = struct.unpack("<Q", stream.read(8))[0]
        header = json.loads(stream.read(header_size))
    manifest = {}
    for name in ("predecessor", "successor"):
        tensor = header.get(f"w.candidate_selector.{name}_codebook", {})
        if tensor.get("dtype") != "BF16" or tensor.get("shape") != [259840, 256]:
            raise ValueError(f"unsupported {name} draft codebook in {checkpoint}")
        source = np.memmap(checkpoint, dtype=np.uint16, mode="r", shape=(259840, 256),
                           offset=8 + header_size + tensor["data_offsets"][0])
        manifest[name] = pack_codebook(source, out, name)
    (out / "verification.json").write_text(json.dumps(manifest, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="directory containing dflash2/model.safetensors")
    parser.add_argument("output", type=Path, help="empty directory for the compressed codebooks")
    args = parser.parse_args()
    pack(args.model, args.output)


if __name__ == "__main__":
    main()
