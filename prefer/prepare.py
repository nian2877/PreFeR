"""Prepare manifests from the public feature packages without changing raw data."""

import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import urllib.request
import zipfile

import h5py
import numpy as np
import torch

from .data import unit
from .utils import atomic_json, read, sha, file_identity

COUNTS = {'activitynet': ((9043, 33721), (4430, 15753)),
          'charades': ((5338, 12408), (1334, 3720)),
          'tvr': ((17435, 87174), (2179, 10895)),
          'qvhighlights': ((2214, 7218), (474, 1550))}
CLIP_SHA = '40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af'
CLIP_URL = f'https://openaipublic.azureedge.net/clip/models/{CLIP_SHA}/ViT-B-32.pt'
ANNOTATIONS = 'https://raw.githubusercontent.com/jayleicn/moment_detr/main/data/'


def download(url, destination, checksum=None):
    destination = Path(destination)
    if destination.exists():
        if checksum and sha(destination) != checksum:
            raise ValueError(f'Checksum mismatch: {destination}')
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + '.part')
    with urllib.request.urlopen(url, timeout=60) as response, partial.open('wb') as target:
        shutil.copyfileobj(response, target, length=4 * 1024**2)
    if checksum and sha(partial) != checksum:
        raise ValueError(f'Checksum mismatch: {partial}')
    partial.replace(destination)
    return destination


def choose(root, names, optional=False):
    for name in names:
        found = sorted(p for p in root.rglob(name) if p.is_file() and 'prepared' not in p.relative_to(root).parts)
        if len(found) == 1:
            return found[0]
        if len(found) > 1:
            raise ValueError(f'Multiple {name} files found. Set --source-dir to the intended package directory.')
    if optional:
        return None
    raise FileNotFoundError(f'Missing {names} under {root}. Download and extract the feature package first.')


def extract_packages(root):
    for archive in sorted(root.glob('*.zip')):
        destination = root / (archive.stem + '_extracted')
        if (destination / '.complete').is_file():
            continue
        print(f'Extracting {archive.name}', flush=True)
        with zipfile.ZipFile(archive) as package:
            for member in package.infolist():
                parts = PurePosixPath(member.filename.replace('\\', '/')).parts
                if '..' in parts or member.filename.startswith(('/', '\\')) or ':' in member.filename:
                    raise ValueError('Unsafe archive member.')
                target = destination.joinpath(*parts)
                if not target.resolve().is_relative_to(destination.resolve()):
                    raise ValueError('Unsafe archive member.')
                if member.is_dir():
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                if target.exists() and target.stat().st_size == member.file_size:
                    continue
                with package.open(member) as source, target.open('wb') as stream:
                    shutil.copyfileobj(source, stream, length=4 * 1024**2)
        (destination / '.complete').write_text('complete\n', encoding='utf-8')


def projection(output):
    path = output / 'text_projection.npy'
    if not path.exists():
        weights = download(CLIP_URL, output / 'downloads/ViT-B-32.pt', CLIP_SHA)
        clip = torch.jit.load(str(weights), map_location='cpu').eval()
        matrix = clip.state_dict()['text_projection'].detach().float().numpy()
        with path.open('wb') as stream:
            np.save(stream, matrix, allow_pickle=False)
    matrix = np.load(path, allow_pickle=False)
    if matrix.shape != (512, 512) or not np.isfinite(matrix).all():
        raise ValueError('Invalid frozen CLIP text projection.')
    return path


def qvh_text(source, output):
    existing = choose(source, ['text_clip512.h5'], optional=True)
    if existing:
        return existing, choose(source, ['train.caption.txt']), choose(source, ['val.caption.txt'])
    text_file = output / 'text_clip512.h5'
    caption_paths = [output / f'{split}.caption.txt' for split in ('train', 'val')]
    if text_file.exists() and all(p.exists() for p in caption_paths):
        return text_file, *caption_paths
    archives = sorted(source.rglob('*.npz'))
    text = {p.stem: p for p in archives if 'clip_text' in p.parts}
    if not text:
        raise FileNotFoundError('QVHighlights requires clip_text/*.npz from QVHighlight.zip.')
    partial = text_file.with_suffix('.h5.part')
    with h5py.File(partial, 'w') as target:
        for split, captions in zip(('train', 'val'), caption_paths):
            annotation = choose(source, [f'highlight_{split}_release.jsonl'], optional=True)
            if annotation is None:
                annotation = download(ANNOTATIONS + f'highlight_{split}_release.jsonl',
                                      output / 'annotations' / f'highlight_{split}_release.jsonl')
            rows = [json.loads(line) for line in annotation.read_text(encoding='utf-8').splitlines() if line.strip()]
            lines = []
            for row in rows:
                key = row['vid'].rsplit('_', 2)[0] + '#' + str(row['qid'])
                feature = text.get(str(row['qid']), text.get('qid' + str(row['qid'])))
                if feature is None:
                    raise FileNotFoundError(f'Missing CLIP text feature for query {row["qid"]}.')
                with np.load(feature, allow_pickle=False) as values:
                    tokens = np.asarray(values['last_hidden_state'], np.float32)
                    if tokens.ndim != 2 or tokens.shape[1] != 512 or not 0 < len(tokens) <= 77:
                        raise ValueError(f'Invalid text features: {feature}')
                    unit(tokens)
                    entry = target.create_dataset(key, data=tokens)
                    if 'pooler_output' in values:
                        entry.attrs['clip_pooler_output'] = np.asarray(values['pooler_output'], np.float32).reshape(512)
                lines.append(key + ' ' + row['query'].strip().replace('\n', ' '))
            captions.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    partial.replace(text_file)
    return text_file, *caption_paths


def caption_ids(path):
    ids = [line.split(' ', 1)[0] for line in Path(path).read_text(encoding='utf-8').splitlines() if line.strip()]
    if not ids or len(ids) != len(set(ids)) or any('#' not in q for q in ids):
        raise ValueError(f'Empty, duplicated or malformed query IDs: {path}')
    return ids


def prepare(dataset, data_root, source_dir=None):
    data_root = Path(data_root).resolve()
    source = Path(source_dir).resolve() if source_dir else data_root / dataset
    if not source.is_dir():
        raise FileNotFoundError(f'Create {source} and place the downloaded feature package there.')
    output = data_root / dataset / 'prepared'
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / 'manifest.json'
    extract_packages(source)
    if dataset == 'qvhighlights':
        video_h5 = choose(source, ['real_slowfast_clip.h5', 'qvhighlights_clip.h5'])
        text_h5, train_file, eval_file = qvh_text(source, output)
        project = projection(output)
    else:
        feature_files = sorted(source.rglob(f'{dataset}_clip_L14.h5'))
        videos = [p for p in feature_files if p.parent.name.lower() == 'featuredata']
        texts = [p for p in feature_files if p.parent.name.lower() == 'textdata']
        if len(videos) != 1 or len(texts) != 1:
            raise FileNotFoundError(f'Expected one FeatureData/{dataset}_clip_L14.h5 and one TextData/{dataset}_clip_L14.h5 under {source}.')
        video_h5, text_h5 = videos[0], texts[0]
        train_file = choose(source, [f'{dataset}train.caption.txt'])
        eval_file = choose(source, [f'{dataset}val.caption.txt', f'{dataset}test.caption.txt'])
    train_ids, eval_ids = caption_ids(train_file), caption_ids(eval_file)
    train_videos, eval_videos = (sorted({q.split('#')[0] for q in ids}) for ids in (train_ids, eval_ids))
    if dataset == 'tvr':
        eval_videos = list(dict.fromkeys(q.split('#')[0] for q in eval_ids))
    if set(train_videos) & set(eval_videos):
        raise ValueError('Training and evaluation videos overlap.')
    counts = ((len(train_videos), len(train_ids)), (len(eval_videos), len(eval_ids)))
    if counts != COUNTS[dataset]:
        raise ValueError(f'Unexpected {dataset} split counts: {counts}; expected {COUNTS[dataset]}.')
    shapes = {}
    with h5py.File(video_h5, 'r') as vf, h5py.File(text_h5, 'r') as tf:
        for video in train_videos + eval_videos:
            key = video[2:] if dataset == 'activitynet' and video.startswith('v_') else video
            if key not in vf:
                raise ValueError(f'Missing video feature: {video}')
            shape = vf[key].shape
            dimensions = (512, 2816) if dataset == 'qvhighlights' else (768,)
            if len(shape) != 2 or shape[0] == 0 or shape[1] not in dimensions:
                raise ValueError(f'Invalid video feature: {video}: {shape}')
            shapes[video] = shape
        for qid in train_ids + eval_ids:
            if qid not in tf or tf[qid].ndim != 2 or tf[qid].shape[0] == 0:
                raise ValueError(f'Missing or invalid text feature: {qid}')
            if tf[qid].shape[1] != (512 if dataset == 'qvhighlights' else 768):
                raise ValueError(f'Incorrect text dimension: {qid}')
        if dataset == 'qvhighlights':
            matrix = np.load(project, allow_pickle=False)
            for qid in train_ids[:16] + eval_ids[:16]:
                if 'clip_pooler_output' in tf[qid].attrs:
                    aligned = unit(np.asarray(tf[qid][-1], np.float32) @ matrix)
                    pooled = unit(tf[qid].attrs['clip_pooler_output'])
                    if float(aligned @ pooled) < .999:
                        raise ValueError('QVHighlights text features do not match the frozen CLIP projection.')
    roles = {role: dict(query_ids=ids, video_ids=videos) for role, ids, videos in
             [('train', train_ids, train_videos), ('validation', eval_ids, eval_videos),
              ('evaluation', eval_ids, eval_videos)]}
    paths = dict(video_h5=video_h5, text_h5=text_h5)
    if dataset == 'qvhighlights':
        paths['text_projection'] = project
    print('Fingerprinting input features (one sequential read per file)', flush=True)
    identities = {key: file_identity(path) for key, path in paths.items()}
    fingerprint = hashlib.sha256(json.dumps(dict(roles=roles, shapes=shapes,
        content={key: value['sha256'] for key, value in identities.items()}), sort_keys=True).encode()).hexdigest()
    manifest = dict(dataset=dataset, video_h5=os.path.relpath(video_h5, output),
                    text_h5=os.path.relpath(text_h5, output), roles=roles, fingerprint=fingerprint,
                    format_version=2, feature_files=identities)
    if dataset == 'qvhighlights':
        manifest['text_projection'] = os.path.relpath(project, output)
    atomic_json(manifest_path, manifest)
    print(f'Prepared {dataset}: train {counts[0]}, evaluation {counts[1]}', flush=True)
    return manifest
