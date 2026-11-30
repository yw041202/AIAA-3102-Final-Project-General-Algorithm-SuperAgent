"""Provision pinned general weights before an autonomous run; training is offline."""
from pathlib import Path
import hashlib
import shutil

from .core import SOURCES, digest, read_json, write_json


def verify_official_files(directory, spec):
    directory = Path(directory).resolve()
    catalog = read_json(Path(__file__).with_name('official_sources.json'))
    source = next((value for value in catalog.values()
                   if all(value[key] == spec.get(key) for key in ('repo_id', 'revision'))), None)
    if source is None:
        raise ValueError('unrecognized official pretrained source')
    files = {}
    for name, entry in source['files'].items():
        path = directory / name
        if path.stat().st_size != entry['size']:
            raise ValueError(f'official file size differs: {name}')
        checksum = digest(path)
        if 'lfs' in entry:
            matches = checksum == entry['lfs']['sha256']
        else:
            blob = b'blob ' + str(entry['size']).encode() + b'\0' + path.read_bytes()
            matches = hashlib.sha1(blob).hexdigest() == entry['blobId']
        if not matches:
            raise ValueError(f'official file checksum differs: {name}')
        files[name] = checksum
    return files


def fetch(size, weights_root, endpoint=None):
    from huggingface_hub import hf_hub_download
    spec = SOURCES[size]
    target = Path(weights_root).resolve() / spec['repo_id'].split('/')[-1]
    target.mkdir(parents=True, exist_ok=True)
    catalog = read_json(Path(__file__).with_name('official_sources.json'))[size]
    for name in catalog['files']:
        cached = hf_hub_download(repo_id=spec['repo_id'], revision=spec['revision'], filename=name,
                                 token=False, endpoint=endpoint)
        shutil.copyfile(cached, target / name)
    files = verify_official_files(target, spec)
    write_json(target / 'source.json', {**spec, 'files': files, 'trust_remote_code': False,
        'transport_endpoint': endpoint or 'https://huggingface.co',
        'official_catalog': catalog['official_api'], 'usage': 'general pretrained initialization; task fine-tuning'})
    return {'path': str(target), 'source': spec, 'files_verified': len(files)}
