"""Materialize the frozen keep_11 manifest directly from the supplied raw archives.

The manifest records the reviewed split and exclusion decisions. Labels are
independently checked against raw official lists or the retained human review.
No dataset downloader or torchvision.datasets wrapper is used.
"""
import argparse
import hashlib
import io
import json
import tarfile
from pathlib import Path, PurePosixPath

from PIL import Image

from cw2.data import read_manifest, rgb_image, sha256, validate_data


def safe_members(archive):
    for member in archive:
        path = PurePosixPath(member.name)
        if path.is_absolute() or '..' in path.parts or (path.parts and ':' in path.parts[0]):
            raise ValueError(f'Unsafe archive path: {member.name}')
        if member.isfile() and not path.name.startswith('._'):
            yield member


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--metadata', type=Path, default=Path('data_metadata'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError('Choose a new output directory; existing data are never overwritten.')
    metadata = args.metadata
    expected_archives = json.loads((metadata / 'source_archives.json').read_text(encoding='utf-8'))
    for name, expected in expected_archives.items():
        archive_path = args.source / name
        if archive_path.stat().st_size != expected['bytes'] or sha256(archive_path) != expected['sha256']:
            raise ValueError(f'Raw archive differs from the experiment source: {name}')
    rows = read_manifest(metadata / 'manifest_clean.csv')
    classes = json.loads((metadata / 'classes.json').read_text(encoding='utf-8'))
    labels = {}
    with tarfile.open(args.source / 'annotations.tar.gz', 'r:gz') as archive:
        for member in safe_members(archive):
            if PurePosixPath(member.name).name == 'list.txt':
                text = archive.extractfile(member).read().decode('utf-8')
                for line in text.splitlines():
                    if not line.strip() or line.startswith('#'):
                        continue
                    name, class_id, species, breed_id = line.split()[:4]
                    labels[name] = (int(class_id)-1, int(species))
    assert len(labels) == 7349
    reviewed = {r['name']: r for r in read_manifest(metadata / 'additional_labels.csv')}
    for row in rows:
        if row['label_source'] == 'official':
            assert labels[row['name']] == (int(row['label']), int(row['species']))
        else:
            assert row['name'] in reviewed
            assert int(reviewed[row['name']]['label']) == int(row['label'])
        assert classes[int(row['label'])]['breed'] == row['breed']
    args.output.mkdir(parents=True)
    wanted = {row['name']: row for row in rows}
    written = set()
    with tarfile.open(args.source / 'images.tar.gz', 'r:gz') as archive:
        for member in safe_members(archive):
            if PurePosixPath(member.name).suffix.lower() not in {'.jpg','.jpeg','.png','.gif'}:
                continue
            name = PurePosixPath(member.name).stem
            if name not in wanted:
                continue
            row = wanted[name]
            raw = archive.extractfile(member).read()
            with Image.open(io.BytesIO(raw)) as image:
                image.verify()
            with Image.open(io.BytesIO(raw)) as image:
                image.load()
                rgb = rgb_image(image)
            canonical_hash = hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest()
            assert canonical_hash == row['rgb_sha256'], name
            target = (args.output / row['path']).resolve()
            assert target.is_relative_to(args.output.resolve())
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.suffix.lower() == '.png':
                rgb.save(target, format='PNG')
            else:
                target.write_bytes(raw)
            written.add(name)
    assert written == set(wanted)
    for name in ('manifest_clean.csv', 'classes.json', 'class_counts.csv', 'split_species_counts.csv',
                 'manifest_test_unique_sensitivity.csv'):
        (args.output / name).write_bytes((metadata / name).read_bytes())
    result = validate_data(args.output)
    result['source_archives'] = {name: {'bytes': (args.source / name).stat().st_size,
                                      'sha256': sha256(args.source / name)}
                               for name in ('images.tar.gz', 'annotations.tar.gz')}
    (args.output / 'rebuild_verification.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
