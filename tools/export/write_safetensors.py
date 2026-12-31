"""Wrap qualified native GPU tensor layouts in SafeTensors, without requantization."""
import argparse
import hashlib
import json
import shutil
import struct
import tempfile
from pathlib import Path


def model_directory(group):
    if group == "edge":
        return Path("glr-edge")
    if group == "gmr":
        return Path("gmr-large")
    if group in ("glr-embedding", "glr-encoder", "glr-latent", "glr-landmark"):
        return Path("glr-large") / group
    raise ValueError(f"Unknown checkpoint group: {group}")


def entries_for(directory):
    entries = {}
    for path in directory.glob('*.json'):
        manifest = json.loads(path.read_text())
        if path.name == 'plan.json':
            entries['weights.bin'] = {k: (off, size, 'F32', [size // 4])
                                      for k, (off, size) in manifest['weights'].items()}
            continue
        if isinstance(manifest, dict):
            manifest = [manifest['embedding'], *manifest['encoder'], manifest['camera'],
                        *manifest['decoder'], manifest['heads']]
        for shard in manifest:
            weights = {}
            for name, entry in shard['weights'].items():
                parts = entry if isinstance(entry, list) else [entry]
                for i, part in enumerate(parts):
                    key = name + ('.' + str(i) if len(parts) > 1 else '')
                    fmt = part.get('format')
                    if fmt is None:
                        fmt = 'fp16' if '-fp16' in shard['file'] and name in ('q','k','v','out','up','down') else 'fp32'
                    dtype = {'fp16':'F16','fp32':'F32'}[fmt]
                    itemsize = {'F16':2,'F32':4}[dtype]
                    size = part['bytes']
                    shape = part.get('shape', [size // itemsize])
                    weights[key] = (part['offset'], size, dtype, shape)
            entries[shard['file']] = weights
    return entries


def finalize_manifests(target):
    """Write physical checkpoint filenames and a trusted GLR release inventory."""
    def physical(value):
        if isinstance(value, list):
            return [physical(item) for item in value]
        if isinstance(value, dict):
            return {key: (str(Path(item).with_suffix('.safetensors'))
                          if key == 'file' and isinstance(item, str) and item.endswith('.bin')
                          else physical(item)) for key, item in value.items()}
        return value

    for path in sorted(target.rglob('*.json')):
        if path.name == 'assets.json':
            continue
        original = json.loads(path.read_text())
        updated = physical(original)
        if updated != original:
            # Unlink/replace, never overwrite a potentially shared checkpoint inode.
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
                temporary = Path(f.name)
                f.write((json.dumps(updated, separators=(',', ':')) + '\n').encode())
            temporary.replace(path)
    large = target / 'glr-large'
    rows = {}
    for path in sorted(large.rglob('*')):
        if not path.is_file() or path.name == 'assets.json':
            continue
        with path.open('rb') as f:
            rows[path.relative_to(large).as_posix()] = {
                'bytes': path.stat().st_size,
                'sha256': hashlib.file_digest(f, 'sha256').hexdigest(),
            }
    data = json.dumps({'version': 1, 'model': 'glr-large', 'files': rows},
                      separators=(',', ':')) + '\n'
    (large / 'assets.json').write_text(data)
    print('GLR Large release inventory SHA-256:', hashlib.sha256(data.encode()).hexdigest())


def convert(source, target):
    count = payload = overhead = 0
    for directory in sorted(source.iterdir()):
        if not directory.is_dir():
            continue
        dest = target / model_directory(directory.name)
        dest.mkdir(parents=True, exist_ok=True)
        entries = entries_for(directory)
        for path in sorted(directory.iterdir()):
            if path.suffix == '.json':
                with tempfile.NamedTemporaryFile(dir=dest, delete=False) as tmp:
                    temp_path = Path(tmp.name)
                try:
                    shutil.copyfile(path, temp_path)
                    temp_path.replace(dest / path.name)
                finally:
                    temp_path.unlink(missing_ok=True)
                continue
            if path.suffix != '.bin':
                continue
            size = path.stat().st_size
            dtype = 'F16' if '-fp16' in path.stem else 'F32'
            tensors = entries.get(path.name, {path.stem:(0,size,dtype,[size//(2 if dtype=='F16' else 4)])})
            header = {'__metadata__': {'layout':'gnm-native-webgpu-v1'}}
            end = 0
            for name, (off, length, dtype, shape) in sorted(tensors.items(), key=lambda x:x[1][0]):
                if off != end:
                    raise ValueError(f'Non-contiguous tensor {path}:{name}: {off} != {end}')
                header[name] = {'dtype':dtype,'shape':shape,'data_offsets':[off,off+length]}
                end = off+length
            if end != size:
                raise ValueError(f'Incomplete checkpoint: {path}')
            data = json.dumps(header, separators=(',',':')).encode()
            data += b' ' * (-len(data)%8)
            with tempfile.NamedTemporaryFile(dir=dest, delete=False) as dst:
                temp_path = Path(dst.name)
                try:
                    with path.open('rb') as src:
                        dst.write(struct.pack('<Q',len(data))); dst.write(data); shutil.copyfileobj(src,dst)
                    dst.close()
                    temp_path.replace(dest / path.with_suffix('.safetensors').name)
                finally:
                    temp_path.unlink(missing_ok=True)
            count += 1; payload += size; overhead += 8+len(data)
    finalize_manifests(target)
    print(json.dumps(dict(files=count,payloadBytes=payload,headerBytes=overhead)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--target',type=Path,required=True)
    args = parser.parse_args()
    convert(args.source,args.target)
