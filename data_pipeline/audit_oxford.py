"""Read-only audit of the two supplied Oxford Pet archives (no data wrappers)."""
import argparse
import collections
import csv
import hashlib
import io
import json
import re
import tarfile
import warnings
import xml.etree.ElementTree as ET
from pathlib import Path, PurePosixPath

import numpy as np
from PIL import Image, ImageDraw, ImageOps, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = False


def write_csv(path, rows, fields=None):
    rows = list(rows)
    fields = fields or (list(rows[0]) if rows else ['note'])
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)


def rgb_image(im):
    im = ImageOps.exif_transpose(im)
    if im.mode in ('RGBA', 'LA') or 'transparency' in im.info:
        rgba = im.convert('RGBA')
        bg = Image.new('RGBA', rgba.size, (255, 255, 255, 255))
        return Image.alpha_composite(bg, rgba).convert('RGB')
    return im.convert('RGB')


def phash(im):
    a = np.asarray(im.convert('L').resize((32, 32), Image.Resampling.LANCZOS), dtype=float)
    n = np.arange(32)
    c = np.cos(np.pi / 32 * (n[None, :] + .5) * n[:, None])
    d = (c @ a @ c.T)[:8, :8].ravel()
    bits = d > np.median(d[1:])
    bits[0] = False
    return sum(int(v) << i for i, v in enumerate(bits))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--source', type=Path, required=True)
    ap.add_argument('--output', type=Path, default=Path('oxford_audit'))
    args = ap.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    issues, metadata, images, labels = [], [], [], {}
    thumbs = {}
    def issue(kind, file, detail, scope='classification', severity='review'):
        issues.append(dict(kind=kind, file=file, detail=str(detail), scope=scope, severity=severity))
    archive_stats = {}
    for archive in ['annotations.tar.gz', 'images.tar.gz']:
        p = args.source / archive
        digest = hashlib.sha256()
        with p.open('rb') as f:
            for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
                digest.update(block)
        archive_stats[archive] = dict(bytes=p.stat().st_size, sha256=digest.hexdigest())
    print('Reading annotation lists', flush=True)
    with tarfile.open(args.source / 'annotations.tar.gz', 'r:gz') as tf:
        members = tf.getmembers()
        archive_stats['annotations.tar.gz']['regular_files'] = sum(m.isfile() for m in members)
        text = {}
        for filename in ['list.txt', 'trainval.txt', 'test.txt', 'README']:
            text[filename] = tf.extractfile('annotations/' + filename).read().decode('utf-8-sig')
            (out / ('source_' + filename)).write_text(text[filename], encoding='utf-8')
        parsed = {}
        for filename in ['list.txt', 'trainval.txt', 'test.txt']:
            rows = {}
            for lineno, line in enumerate(text[filename].splitlines(), 1):
                if not line.strip() or line.startswith('#'):
                    continue
                parts = line.split()
                try:
                    name, cls, species, breed_id = parts
                    cls, species, breed_id = map(int, (cls, species, breed_id))
                    assert 1 <= cls <= 37 and species in (1, 2)
                    assert 1 <= breed_id <= (12 if species == 1 else 25)
                    assert re.fullmatch(r'[A-Za-z_]+_\d+', name)
                except Exception:
                    issue('invalid_label_row', filename, f'line {lineno}: {line}', severity='error')
                    continue
                if name in rows:
                    issue('duplicate_label_row', filename, name, severity='error')
                rows[name] = dict(name=name, class_id=cls, label=cls-1, species=species,
                                  breed_id=breed_id, breed=name.rsplit('_', 1)[0])
            parsed[filename] = rows
        labels = parsed['list.txt']
        for split, filename in [('trainval', 'trainval.txt'), ('test', 'test.txt')]:
            for name, row in parsed[filename].items():
                if name not in labels or labels[name] != row:
                    issue('split_label_mismatch', filename, name, severity='error')
                if name in labels:
                    labels[name]['official_split'] = split
        overlap = set(parsed['trainval.txt']) & set(parsed['test.txt'])
        for name in overlap:
            issue('split_filename_overlap', name, 'trainval and test', severity='error')
        for name in set(labels) ^ (set(parsed['trainval.txt']) | set(parsed['test.txt'])):
            issue('split_coverage_mismatch', name, 'list vs split union', severity='error')
        class_map = collections.defaultdict(set)
        for row in labels.values():
            class_map[row['class_id']].add((row['breed'], row['species'], row['breed_id']))
        for cls, values in class_map.items():
            if len(values) != 1:
                issue('class_mapping_conflict', str(cls), values, severity='error')
        # Check path safety and duplicate archive entries even though no extraction occurs here.
        for archive, paths in [('annotations.tar.gz', [m.name for m in members])]:
            for path, count in collections.Counter(paths).items():
                if count > 1:
                    issue('duplicate_archive_path', path, count, 'archive', 'error')
                if PurePosixPath(path).is_absolute() or '..' in PurePosixPath(path).parts:
                    issue('unsafe_archive_path', path, archive, 'archive', 'error')
    print('Decoding all JPG files and computing hashes', flush=True)
    with tarfile.open(args.source / 'images.tar.gz', 'r|gz') as tf:
        seen = set()
        for m in tf:
            if not m.isfile():
                continue
            if m.name in seen:
                issue('duplicate_archive_path', m.name, 'images archive', 'archive', 'error')
            seen.add(m.name)
            if PurePosixPath(m.name).is_absolute() or '..' in PurePosixPath(m.name).parts:
                issue('unsafe_archive_path', m.name, 'images archive', 'archive', 'error')
            data = tf.extractfile(m).read()
            if not m.name.lower().endswith('.jpg'):
                issue('non_image_auxiliary', m.name, f'{len(data)} bytes; signature={data[:16]!r}', 'archive', 'exclude_auxiliary')
                continue
            name = Path(m.name).stem
            row = dict(file=m.name, name=name, bytes=len(data), raw_sha256=hashlib.sha256(data).hexdigest(),
                       labeled=name in labels, decode_ok=False, format='', mode='', width='', height='',
                       orientation='', rgb_sha256='', phash='', gray_std='', error='')
            if name not in labels:
                issue('unlisted_image', m.name, 'not in list.txt / trainval.txt / test.txt', severity='exclude_unlabeled')
            try:
                with warnings.catch_warnings(record=True) as ws:
                    warnings.simplefilter('always')
                    with Image.open(io.BytesIO(data)) as im:
                        row.update(format=im.format, mode=im.mode, width=im.width, height=im.height)
                        im.verify()
                    with Image.open(io.BytesIO(data)) as im:
                        row['orientation'] = im.getexif().get(274, 1)
                        im.load()
                        rgb = rgb_image(im)
                        row['rgb_sha256'] = hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest()
                        row['phash'] = phash(rgb)
                        gray = np.asarray(rgb.convert('L').resize((128,128)), dtype=float)
                        row['gray_std'] = round(float(gray.std()), 4)
                        preview = ImageOps.contain(rgb, (150, 130))
                        thumbs[name] = preview.copy()
                    for w in ws:
                        issue('decoder_warning', m.name, str(w.message))
                row['decode_ok'] = True
                if row['format'] != 'JPEG':
                    issue('extension_content_mismatch', m.name, f"extension JPG, decoded format {row['format']}", severity='convert')
                if row['mode'] != 'RGB':
                    issue('non_rgb', m.name, row['mode'], severity='convert')
                if row['orientation'] in (2,3,4,5,6,7,8):
                    issue('exif_orientation', m.name, row['orientation'], severity='convert')
                elif row['orientation'] not in (None, 1):
                    issue('invalid_exif_orientation', m.name, row['orientation'], severity='convert')
                if min(row['width'], row['height']) < 64:
                    issue('small_resolution_candidate', m.name, f"{row['width']}x{row['height']}; not auto-delete")
                if max(row['width'], row['height']) / min(row['width'], row['height']) > 4:
                    issue('extreme_aspect_candidate', m.name, f"{row['width']}x{row['height']}; not auto-delete")
                if row['gray_std'] < 2:
                    issue('near_constant_candidate', m.name, row['gray_std'])
            except Exception as e:
                row['error'] = f'{type(e).__name__}: {e}'
                issue('image_decode_failure', m.name, row['error'], severity='exclude_corrupt')
            images.append(row)
            if len(images) % 1000 == 0:
                print(f'  {len(images)} images', flush=True)
    lookup = {r['name']: r for r in images}
    for name in labels:
        if name not in lookup:
            issue('missing_labeled_image', name, 'not in images archive', severity='error')
    groups = []
    for key in ['raw_sha256', 'rgb_sha256']:
        hashes = collections.defaultdict(list)
        for r in images:
            if r[key]:
                hashes[r[key]].append(r['name'])
        for digest, names in hashes.items():
            if len(names) < 2:
                continue
            lab = [labels[n] for n in names if n in labels]
            cross = len(set(r.get('official_split') for r in lab)) > 1
            conflict = len(set(r['class_id'] for r in lab)) > 1
            groups.append(dict(type=key, names=';'.join(sorted(names)), cross_split=cross,
                               label_conflict=conflict, hash=digest))
    print('Checking perceptual duplicate candidates (review only)', flush=True)
    valid = [r for r in images if r['decode_ok'] and r['labeled']]
    hash_values = np.array([r['phash'] for r in valid], dtype=np.uint64)
    pairs = []
    for i, row in enumerate(valid):
        distances = np.bitwise_count(hash_values[i+1:] ^ hash_values[i])
        for jrel in np.flatnonzero(distances <= 6):
            j = i + 1 + int(jrel)
            other = valid[j]
            if row['rgb_sha256'] == other['rgb_sha256']:
                continue
            a, b = row['name'], other['name']
            pairs.append(dict(a=a, b=b, phash_distance=int(distances[jrel]),
                              same_class=labels[a]['class_id']==labels[b]['class_id'],
                              cross_split=labels[a]['official_split']!=labels[b]['official_split'],
                              decision='REVIEW_NOT_AUTO_DELETE'))
    print('Validating mask files and XML annotations', flush=True)
    mask_names, xml_names = set(), set()
    mask_shapes = {}
    with tarfile.open(args.source / 'annotations.tar.gz', 'r|gz') as tf:
        for m in tf:
            if not m.isfile():
                continue
            basename = PurePosixPath(m.name).name
            if basename.startswith('._'):
                metadata.append(dict(file=m.name, bytes=m.size))
                continue
            if m.name.endswith('.png'):
                name = Path(m.name).stem
                mask_names.add(name)
                try:
                    with Image.open(io.BytesIO(tf.extractfile(m).read())) as im:
                        im.load()
                        values = np.unique(np.asarray(im)).tolist()
                        mask_shapes[name] = im.size
                        if not set(values).issubset({1,2,3}):
                            issue('mask_invalid_values', m.name, values, 'segmentation', 'error')
                        image = lookup.get(name)
                        if image and tuple(im.size) != (image['width'], image['height']):
                            issue('mask_image_size_mismatch', m.name, f"mask={im.size}, image={(image['width'],image['height'])}", 'segmentation')
                except Exception as e:
                    issue('mask_decode_failure', m.name, e, 'segmentation', 'error')
            elif m.name.endswith('.xml'):
                name = Path(m.name).stem
                xml_names.add(name)
                try:
                    root = ET.fromstring(tf.extractfile(m).read())
                    w, h = int(root.findtext('size/width')), int(root.findtext('size/height'))
                    image = lookup.get(name)
                    if image and (w,h) != (image['width'],image['height']):
                        issue('xml_image_size_mismatch', m.name, f"xml={(w,h)}, image={(image['width'],image['height'])}", 'detection')
                    for obj in root.findall('object'):
                        box = [int(obj.findtext('bndbox/'+k)) for k in ['xmin','ymin','xmax','ymax']]
                        x1,y1,x2,y2 = box
                        if not (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h):
                            issue('xml_invalid_box', m.name, f'{box}; size={(w,h)}', 'detection', 'error')
                except Exception as e:
                    issue('xml_parse_failure', m.name, e, 'detection', 'error')
    missing_masks = sorted(set(labels)-mask_names)
    missing_xml = sorted(set(labels)-xml_names)
    # Preserve the official test set; decontamination policy is proposed, not silently applied.
    label_rows = [dict(r, file='images/'+n+'.jpg') for n,r in sorted(labels.items())]
    write_csv(out/'image_inventory.csv', images)
    write_csv(out/'label_inventory.csv', label_rows)
    write_csv(out/'issues.csv', issues)
    write_csv(out/'metadata_files.csv', metadata)
    write_csv(out/'exact_duplicate_groups.csv', groups)
    write_csv(out/'near_duplicate_candidates.csv', pairs)
    write_csv(out/'missing_xml.csv', [dict(name=n, official_split=labels[n]['official_split']) for n in missing_xml])
    def sheet(items, dest, title):
        if not items:
            return
        cols=4
        canvas=Image.new('RGB',(cols*340,45+((len(items)+cols-1)//cols)*175),'white')
        draw=ImageDraw.Draw(canvas)
        draw.text((8,8),title,fill='black')
        for i,(a,b,caption) in enumerate(items):
            x=(i%cols)*340; y=45+(i//cols)*175
            for k,n in enumerate([a,b]):
                if n in thumbs:
                    canvas.paste(thumbs[n],(x+k*168,y))
                draw.text((x+k*168,y+132),n[:25],fill='black')
            draw.text((x,y+150),caption,fill='black')
        canvas.save(dest)
    for start in range(0,len(pairs),40):
        sheet([(p['a'],p['b'],f"d={p['phash_distance']} cross={p['cross_split']}") for p in pairs[start:start+40]],
              out/f'near_duplicates_{start//40+1:02d}.jpg','Perceptual candidates: manual review required')
    suspicious = [r for r in issues if r['kind'] in ['non_rgb','extension_content_mismatch','small_resolution_candidate','extreme_aspect_candidate','near_constant_candidate']]
    sheet([(Path(r['file']).stem,'',r['kind']) for r in suspicious[:80]],out/'image_anomalies.jpg','Format / shape candidates (not semantic errors)')
    summary=dict(archives=archive_stats, jpg_count=len(images), labeled_count=len(labels),
                 unlisted_jpg=sorted(set(lookup)-set(labels)), image_decode_failures=[r['name'] for r in images if not r['decode_ok']],
                 formats=dict(collections.Counter(r['format'] for r in images)), modes=dict(collections.Counter(r['mode'] for r in images)),
                 issue_counts=dict(collections.Counter(r['kind'] for r in issues)), metadata_count=len(metadata),
                 exact_duplicate_groups=groups, near_duplicate_candidates=len(pairs),
                 missing_masks=missing_masks, xml_count=len(xml_names), mask_count=len(mask_names),
                 missing_xml_count=len(missing_xml),
                 official_split_counts=dict(collections.Counter(r['official_split'] for r in labels.values())),
                 species_counts=dict(collections.Counter(r['species'] for r in labels.values())),
                 class_counts=dict(sorted(collections.Counter(r['class_id'] for r in labels.values()).items())),
                 notes='Image decoding, format checks and exact duplicates are exhaustive; perceptual candidates and semantic label correctness require human review.')
    (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in summary.items() if k not in ['unlisted_jpg','class_counts','exact_duplicate_groups']},ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
