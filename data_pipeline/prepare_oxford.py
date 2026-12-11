"""Prepare the supplied raw archives using the completed audit and reviewed pairs.

No torchvision.datasets, Hugging Face, model-generated labels, or source deletion.
"""
import argparse
import collections
import csv
import hashlib
import io
import json
import random
import tarfile
from pathlib import Path

from PIL import Image
from audit_oxford import rgb_image, write_csv


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


class Groups:
    def __init__(self, names):
        self.parent = {n:n for n in names}
    def find(self, n):
        while self.parent[n] != n:
            self.parent[n] = self.parent[self.parent[n]]
            n = self.parent[n]
        return n
    def union(self, a, b):
        a,b = self.find(a),self.find(b)
        self.parent[max(a,b)] = min(a,b)


def stratified_groups(rows, seed=42):
    """Per-breed 20% validation holdout, keeping related image groups together."""
    rng = random.Random(seed)
    by_class = collections.defaultdict(lambda: collections.defaultdict(list))
    result = []
    for r in rows:
        if r['official_split'] == 'test':
            result.append(dict(r, split='test'))
        else:
            by_class[int(r['label'])][r['group_id']].append(r)
    for label in sorted(by_class):
        groups = [by_class[label][g] for g in sorted(by_class[label])]
        rng.shuffle(groups)
        target = round(sum(map(len,groups)) * .2)
        # Subset-sum finds exact class counts when feasible, without splitting a group.
        choices = {0:()}
        for i,g in enumerate(groups):
            for size, selected in list(choices.items()):
                new_size = size + len(g)
                if new_size <= target and new_size not in choices:
                    choices[new_size] = selected + (i,)
        chosen = set(choices[max(choices)])
        for i,g in enumerate(groups):
            result.extend(dict(r,split='val' if i in chosen else 'train') for r in g)
    return sorted(result,key=lambda r:(r['split'],int(r['label']),r['name']))


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--source',type=Path,required=True)
    ap.add_argument('--audit',type=Path,default=Path('oxford_audit'))
    ap.add_argument('--output',type=Path,default=Path('oxford_prepared'))
    ap.add_argument('--materialize',action='store_true')
    args=ap.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    labels={r['name']:r for r in read_csv(args.audit/'label_inventory.csv')}
    images={r['name']:r for r in read_csv(args.audit/'image_inventory.csv')}
    summary=json.loads((args.audit/'summary.json').read_text(encoding='utf-8'))
    for archive, expected in summary['archives'].items():
        h=hashlib.sha256()
        with (args.source/archive).open('rb') as f:
            for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
        assert h.hexdigest()==expected['sha256'],f'Source changed: {archive}'
    for row in read_csv(args.audit/'issues.csv'):
        if row['scope'] in ('classification','archive') and row['severity']=='error':
            raise RuntimeError(f"Resolve structural issue before preparation: {row}")
    decisions=read_csv(args.audit/'reviewed_pairs.csv')
    candidates={(r['a'],r['b']) for r in read_csv(args.audit/'near_duplicate_candidates.csv')}
    assert {(r['a'],r['b']) for r in decisions}==candidates,'Every candidate needs an explicit review decision'
    same_photo=Groups(labels)
    related=Groups(labels)
    for r in decisions:
        assert r['decision'] in ('same_source_photo','same_subject_series','different','unresolved')
        assert r['decision']!='unresolved','Resolve candidate before main split'
        if r['decision'] in ('same_source_photo','same_subject_series'):
            assert labels[r['a']]['label']==labels[r['b']]['label'],'Conflicting labels require independent review'
            related.union(r['a'],r['b'])
        if r['decision']=='same_source_photo':same_photo.union(r['a'],r['b'])
    for r in summary['exact_duplicate_groups']:
        if r['type']!='rgb_sha256':continue
        names=[n for n in r['names'].split(';') if n in labels]
        for a,b in zip(names,names[1:]):
            assert labels[a]['label']==labels[b]['label']
            same_photo.union(a,b);related.union(a,b)
    clusters=collections.defaultdict(list)
    for name in labels:clusters[same_photo.find(name)].append(name)
    excluded=[];removed=set();unique_test_remove=set()
    for root,names in clusters.items():
        test=sorted(n for n in names if labels[n]['official_split']=='test')
        pool=sorted(n for n in names if labels[n]['official_split']=='trainval')
        if test:
            for n in pool:
                removed.add(n)
                excluded.append(dict(name=n,reason='same_source_as_official_test',kept_reference=';'.join(test)))
            unique_test_remove.update(test[1:])
        elif len(pool)>1:
            for n in pool[1:]:
                removed.add(n)
                excluded.append(dict(name=n,reason='redundant_same_source_in_trainval',kept_reference=pool[0]))
    rows=[]
    for n,r in sorted(labels.items()):
        assert n in images and images[n]['decode_ok']=='True',f'Non-decodable labeled image {n}'
        im=images[n]
        # Re-encode four disguised PNG files losslessly; preserve normal JPEG bytes.
        ext='.png' if im['format']!='JPEG' or im['mode']!='RGB' else '.jpg'
        rows.append(dict(r,path='images/'+n+ext,group_id=related.find(n),source_photo_group=same_photo.find(n),
                         original_format=im['format'],original_mode=im['mode'],raw_sha256=im['raw_sha256']))
    # Reference protocol has official sample counts but may contain visual leakage.
    reference=stratified_groups([dict(r,group_id=r['name']) for r in rows])
    clean=stratified_groups([r for r in rows if r['name'] not in removed])
    write_csv(args.output/'manifest_reference.csv',reference)
    write_csv(args.output/'manifest_clean.csv',clean)
    write_csv(args.output/'manifest_test_unique_sensitivity.csv',[r for r in clean if r['split']=='test' and r['name'] not in unique_test_remove])
    write_csv(args.output/'excluded_labeled.csv',excluded)
    write_csv(args.output/'excluded_unlisted.csv',[dict(name=n,reason='absent_from_official_classification_lists') for n in summary['unlisted_jpg']])
    classes=[dict(label=i,breed=next(r['breed'] for r in rows if int(r['label'])==i),
                  species=int(next(r['species'] for r in rows if int(r['label'])==i))) for i in range(37)]
    (args.output/'classes.json').write_text(json.dumps(classes,ensure_ascii=False,indent=2),encoding='utf-8')
    stats=[]
    for label in range(37):
        c=classes[label]
        stats.append(dict(c,**{split:sum(int(r['label'])==label and r['split']==split for r in clean) for split in ['train','val','test']}))
    write_csv(args.output/'class_counts.csv',stats)
    species_counts=collections.Counter((r['split'],r['species']) for r in clean)
    write_csv(args.output/'split_species_counts.csv',[
        dict(split=s,cat=species_counts[s,'1'],dog=species_counts[s,'2'],
             total=species_counts[s,'1']+species_counts[s,'2']) for s in ['train','val','test']])
    by_split={s:[r for r in clean if r['split']==s] for s in ['train','val','test']}
    assert {r['name'] for r in by_split['test']}=={n for n,r in labels.items() if r['official_split']=='test'}
    for a,b in [('train','val'),('train','test'),('val','test')]:
        assert {r['name'] for r in by_split[a]}.isdisjoint(r['name'] for r in by_split[b])
        assert {r['group_id'] for r in by_split[a]}.isdisjoint(r['group_id'] for r in by_split[b])
    for s in by_split:
        assert set(int(r['label']) for r in by_split[s])==set(range(37))
    result=dict(seed=42,validation_fraction_per_breed=.2,
                reference_counts=dict(collections.Counter(r['split'] for r in reference)),
                clean_counts=dict(collections.Counter(r['split'] for r in clean)),
                excluded_labeled_counts=dict(collections.Counter(r['reason'] for r in excluded)),
                unique_test_sensitivity_count=len(by_split['test'])-len(unique_test_remove),
                prepared_format_conversions=[r['name'] for r in rows if r['path'].endswith('.png')],
                verification='All 37 labels in each split; official test membership unchanged; reviewed related groups disjoint across splits',
                source_archives=summary['archives'])
    if args.materialize:
        dest=args.output/'images';dest.mkdir(exist_ok=True)
        index={r['name']:r for r in rows}
        done=set()
        with tarfile.open(args.source/'images.tar.gz','r|gz') as tf:
            for m in tf:
                if not m.isfile() or not m.name.endswith('.jpg'):continue
                name=Path(m.name).stem
                if name not in index:continue
                row=index[name];raw=tf.extractfile(m).read()
                assert hashlib.sha256(raw).hexdigest()==row['raw_sha256']
                target=args.output/row['path']
                if row['path'].endswith('.png'):
                    with Image.open(io.BytesIO(raw)) as im:
                        im.load();rgb_image(im).save(target,'PNG')
                else:target.write_bytes(raw)
                with Image.open(target) as im:
                    im.load()
                    assert im.mode=='RGB' and im.format in ('JPEG','PNG')
                done.add(name)
        assert done==set(labels)
        result['materialized_rgb_images']=len(done)
    (args.output/'preparation_summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
