"""Build or verify a full DCT or random patch cache."""
import argparse
import fcntl
import importlib.metadata
from pathlib import Path

from common import SOURCES, identity, read_json, save_json, sha
from patches import load_patches, prepare_split

ROOT = Path(__file__).resolve().parent
TRAIN_COUNT = 291508
SPLITS = ('train', 'validation', 'calibration', *(f'test_{s}' for s in SOURCES))
E7_PATCHES_SHA256 = 'ed13ff3bf29170efa85c793cbf161a2db2e91f9ee3e39bb1fddffe02008e599e'


def baseline_files():
    return read_json(ROOT/'expected_baseline.json')['files']


def check_inputs(base, require_clip=False):
    expected = baseline_files()
    for name, digest in expected.items():
        if name.startswith('features/') and not require_clip:
            continue
        if sha(base/name) != digest:
            raise ValueError(f'Unexpected first-round file: {name}')
    dev = read_json(base/'manifest.json')
    tests = read_json(base/'test_manifest.json')['rows']
    if len(dev['train']) != TRAIN_COUNT or set(tests) != set(SOURCES):
        raise ValueError('Expected the complete original training split and eight test sources.')
    return {**{k: dev[k] for k in SPLITS[:3]}, **{f'test_{s}': tests[s] for s in SOURCES}}


def index_hashes(root, rows):
    return {key: sha(root/'patch_cache'/key/'index.json') for key in rows}


def cache_metadata(root, rows, method):
    ready = read_json(root/'prepared.json')
    context = read_json(root/'patch_context.json')
    binding = read_json(root/'run_identity.json')
    if binding['baseline'] != baseline_files() or context['binding_sha256'] != identity(binding):
        raise ValueError('Patch cache is bound to different first-round inputs.')
    if binding.get('experiment') == 'E7':
        valid = method == 'dct' and binding['code']['patches.py'] == E7_PATCHES_SHA256
    else:
        valid = (binding.get('method') == method and binding.get('seed') == 42
                 and binding.get('patches_sha256') == sha(ROOT/'patches.py'))
    if not valid:
        raise ValueError(f'Expected the {method} patch cache for this experiment.')
    if ready['status'] != 'passed' or ready['patch_indexes'] != index_hashes(root, rows):
        raise ValueError('Patch cache indexes are incomplete or changed.')
    return context, sha(root/'prepared.json')


def prepare(base, images, root, method, workers, rows):
    binding = {'method': method, 'seed': 42, 'baseline': baseline_files(),
               'patches_sha256': sha(ROOT/'patches.py')}
    runtime = {name: importlib.metadata.version(name) for name in ('numpy', 'scipy', 'Pillow')}
    context = {'binding_sha256': identity(binding), 'runtime': runtime}
    if (root/'prepared.json').exists():
        saved_context, _ = cache_metadata(root, rows, method)
        for split, group in rows.items():
            load_patches(root/'patch_cache'/split, group, saved_context)
        print(f'Verified completed {method} patch cache.', flush=True)
        return
    for name, record in [('run_identity.json', binding), ('patch_context.json', context)]:
        path = root/name
        if path.exists() and read_json(path) != record:
            raise ValueError(f'Cache inputs or runtime changed: {path}')
        save_json(path, record)
    original_root = Path(read_json(base/'config.json')['data_root'])
    for split_id, split in enumerate(SPLITS):
        group = rows[split]
        paths = [images/Path(row['path']).relative_to(original_root) for row in group]
        prepare_split(root/'patch_cache'/split, group, paths, context, workers,
                      split_id if method == 'random' else None)
    save_json(root/'prepared.json', {'status': 'passed', 'patch_indexes': index_hashes(root, rows)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--method', required=True, choices=('dct', 'random'))
    for name in ('e0', 'image-root', 'output'):
        parser.add_argument('--'+name, required=True, type=Path)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    base, images, root = (p.expanduser().resolve() for p in (args.e0, args.image_root, args.output))
    if args.workers < 1 or not images.is_dir() or any(root.is_relative_to(p) for p in (base, images)):
        raise ValueError('Use a separate cache directory, an existing image directory and positive workers.')
    rows = check_inputs(base)
    root.mkdir(parents=True, exist_ok=True)
    with (root/'.stage.lock').open('a+b') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        prepare(base, images, root, args.method, args.workers, rows)


if __name__ == '__main__':
    main()
