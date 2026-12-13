#!/usr/bin/env python3
"""Count original/code-switch pairs using only datasets and per-sample results.

Python 3.9+; standard library only. No CSV input, GPU, or statistical tests.
Default inputs beside script: 800 datasets_CS_uniform_distribution.zip and
Results/ (or new updating tables and scores.zip). Both inputs can be ZIPs or
folders. See --help to specify other paths. Original input files are read-only.
Matching and score-validity checks follow M02_M09_analysis.py.
"""
import argparse
from collections import defaultdict, Counter
from contextlib import contextmanager
import csv
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re
import sys
import zipfile

ROOT = Path(__file__).resolve().parent
METRICS = [('rouge', 'rouge1'), ('rouge', 'rouge2'), ('rouge', 'rougeL'),
           ('rouge', 'rougeLsum'), ('bertscore', 'precision'),
           ('bertscore', 'recall'), ('bertscore', 'f1')]
PRIMARY = {'gpt5': 'O800', 'llama': 'O2000', 'gemma': 'O2000',
           'mistral': 'O2000', 'mixtral': 'O2000', 'allam': 'O800',
           'mt5': 'O2000', 'mbart': 'O2000', 'mamba': 'O800',
           'gpt6luna': 'O800', 'gpt6sol': 'O800', 'gpt6astra': 'O800'}
DATASET_SUFFIX = '_codeswitch_UD.jsonl'
RESULT_SUFFIX = '_per_sample.jsonl'


def sha(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def refhash(text):
    # Exactly the reference normalization in the original analysis.
    return sha(text.strip().replace('\n', ' '))


def norm(text):
    return re.sub(r'[^a-z0-9]', '', text.lower())


def ignored(name):
    return any(p == '__MACOSX' or p.startswith('.')
               for p in PurePosixPath(name).parts)


@contextmanager
def source(path):
    """Yield relative paths and an opener without extracting a ZIP."""
    if path.is_dir():
        names = sorted(p.relative_to(path).as_posix() for p in path.rglob('*')
                       if p.is_file())
        yield [n for n in names if not ignored(n)], lambda n: (path / n).open('rb')
    elif path.is_file() and zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as z:
            names = [i.filename for i in z.infolist()
                     if not i.is_dir() and not ignored(i.filename)]
            if len(names) != len(set(names)):
                raise ValueError(f'Duplicate archive paths: {path}')
            yield sorted(names), z.open
    else:
        raise ValueError(f'Expected a folder or ZIP archive: {path}')


def records(opener, name):
    with opener(name) as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError('JSON record must be an object')
            except (ValueError, UnicodeError) as e:
                raise ValueError(f'{name}:{line_no}: {e}') from e
            yield line_no, row


def load_datasets(path):
    indices, flags = {}, {}
    with source(path) as (names, opener):
        for name in names:
            base = PurePosixPath(name).name
            if not base.endswith(DATASET_SUFFIX):
                continue
            dataset = base[:-len(DATASET_SUFFIX)]
            if not dataset or dataset in flags or any(norm(d) == norm(dataset) for d in flags):
                raise ValueError(f'Duplicate or empty dataset name: {name}')
            idx_o, idx_cs = defaultdict(list), defaultdict(list)
            mixed = {}
            for line_no, row in records(opener, name):
                try:
                    cid = row['id']
                    if cid is None or cid in mixed:
                        raise ValueError('Duplicate or null canonical ID')
                    original, cs, summary = (row[k] for k in
                                             ('original_text', 'code_switch_text', 'summary'))
                    h = refhash(summary)
                    idx_o[sha(original), h].append(cid)
                    idx_cs[sha(cs), h].append(cid)
                    mixed[cid] = bool(re.search('[\u0600-\u06ff]', cs) and
                                      re.search('[A-Za-z]', cs) and original != cs)
                except (KeyError, TypeError, AttributeError, ValueError) as e:
                    raise ValueError(f'{name}:{line_no}: {e}') from e
            if not mixed:
                raise ValueError(f'Empty dataset: {name}')
            indices[dataset, 'O'] = idx_o
            indices[dataset, 'CS'] = idx_cs
            flags[dataset] = mixed
    if not flags:
        raise ValueError(f'No *{DATASET_SUFFIX} dataset files found in {path}')
    return indices, flags


def parse_setting(folder):
    k = norm(folder)
    if k in ('cs', 'codeswitch', 'codeswitch800', 'cs800') or (
            k.startswith('results') and k.endswith('codeswitch800')):
        return 'CS'
    for size in ('800', '2000'):
        if k in ('o' + size, 'original' + size) or (
                k.startswith('results') and k.endswith('original' + size)):
            return 'O' + size
    if k in ('o', 'original'):
        return 'Original'  # No guess about cohort size.
    return None


def parse_result(name, datasets):
    """Accept old archive paths or MODEL/{O800,O2000,CS}/[per_sample]/FILE."""
    parts = PurePosixPath(name).parts
    dirs = list(parts[:-1])
    if dirs and norm(dirs[-1]) == 'persample':
        dirs.pop()
    if len(dirs) < 2 or not parse_setting(dirs[-1]):
        raise ValueError(f'Cannot identify model/setting: {name}. '
                         'Use MODEL/O800, MODEL/O2000, MODEL/Original or MODEL/CS.')
    model, setting = dirs[-2], parse_setting(dirs[-1])
    stem = parts[-1][:-len(RESULT_SUFFIX)]
    # Existing result names may include model prefixes, language names, and size.
    stem = re.sub(r'^.*?results_', '', stem, count=1, flags=re.I)
    key = norm(stem)
    suffixes = ('', '800', '2000', 'original', 'originalud', 'codeswitch', 'codeswitchud')
    candidates = []
    for d in datasets:
        aliases = {norm(d)}
        if d.lower().endswith('-ar'):
            aliases.add(norm(d[:-3]) + 'arabic')
        if d.lower().endswith('-en'):
            aliases.add(norm(d[:-3]) + 'english')
            # Legacy English-only datasets omit the language in O2000 filenames.
            if norm(d[:-3]) in {'arxiv', 'cnn', 'gigaword', 'newsroom', 'samsum'}:
                aliases.add(norm(d[:-3]))
        if any(key == a + suffix for a in aliases for suffix in suffixes):
            candidates.append(d)
    if len(candidates) != 1:
        raise ValueError(f'Cannot uniquely identify dataset from {name}: {candidates}. '
                         'Use DATASET_per_sample.jsonl with the canonical dataset name.')
    if ('codeswitch' in key and setting != 'CS') or ('original' in key and setting == 'CS'):
        raise ValueError(f'Filename and folder disagree on setting: {name}')
    return model, setting, candidates[0]


def match_file(opener, name, index):
    matched, duplicate = set(), set()
    counts = Counter()
    for line_no, row in records(opener, name):
        counts['rows'] += 1
        try:
            if row['invalid_reference']:
                counts['invalid_reference'] += 1
                continue
            counts['valid'] += 1
            # Preserve the original validation, but never aggregate scores.
            if not all(math.isfinite(float(row[section][key]) * 100)
                       for section, key in METRICS):
                raise ValueError('Non-finite evaluation score')
            ids = index.get((row['source_text_sha256'], row['reference_sha256']), [])
            if len(ids) != 1:
                counts['ambiguous' if ids else 'unmatched'] += 1
                continue
            cid = ids[0]
            if cid in matched:
                duplicate.add(cid)
            matched.add(cid)
        except (KeyError, TypeError, ValueError, OverflowError) as e:
            raise ValueError(f'{name}:{line_no}: {e}') from e
    if not counts['rows']:
        raise ValueError(f'Empty evaluation file: {name}')
    counts['duplicate_ids'] = len(duplicate)
    return matched - duplicate, counts


def use_label(model, setting):
    key = norm(re.sub(r'^\d+\s+', '', model))
    # Also accept simplified GPT-6.2 labels.
    key = {'gpt62sol': 'gpt6sol', 'gpt62astra': 'gpt6astra'}.get(key, key)
    if key == 'roberta':
        return 'outside_original_study'
    if key not in PRIMARY or setting == 'Original':
        return 'unclassified'
    return 'primary' if setting == PRIMARY[key] else 'supplementary'


def run(dataset_path, results_path, output):
    indices, flags = load_datasets(dataset_path)
    matched, details, paths = {}, {}, {}
    with source(results_path) as (names, opener):
        for name in names:
            if not name.endswith(RESULT_SUFFIX):
                continue
            model, setting, dataset = parse_result(name, flags)
            group = (model, setting, dataset)
            if group in matched:
                raise ValueError(f'Duplicate evaluation group {group}: {paths[group]} and {name}')
            idx = indices[dataset, 'CS' if setting == 'CS' else 'O']
            matched[group], details[group] = match_file(opener, name, idx)
            paths[group] = name
    if not matched:
        raise ValueError(f'No *{RESULT_SUFFIX} files found in {results_path}')
    rows = []
    missing = []
    for (model, setting, dataset), orig in sorted(matched.items()):
        if setting == 'CS':
            if not any(m == model and d == dataset and s != 'CS' for m,s,d in matched):
                missing.append(f'{model} / {dataset}: missing Original')
            continue
        cs_key = (model, 'CS', dataset)
        if cs_key not in matched:
            missing.append(f'{model} / {setting} / {dataset}: missing CS')
            continue
        o, c = details[model, setting, dataset], details[cs_key]
        ids = orig & matched[cs_key]
        rows.append(dict(model=model, original_setting=setting, dataset=dataset,
                         use=use_label(model, setting), n_pairs=len(ids),
                         n_original_valid=o['valid'], n_cs_valid=c['valid'],
                         n_mixed_and_changed=sum(flags[dataset][i] for i in ids),
                         n_dataset_rows=len(flags[dataset]),
                         n_original_rows=o['rows'], n_cs_rows=c['rows'],
                         n_original_matched=len(orig), n_cs_matched=len(matched[cs_key]),
                         n_original_duplicate_ids=o['duplicate_ids'],
                         n_cs_duplicate_ids=c['duplicate_ids']))
    for warning in missing:
        print('WARNING:', warning, file=sys.stderr)
    if not rows:
        raise ValueError('No complete Original/CS comparison found; no CSV written.')
    # Never replace an input file or an existing result file inadvertently.
    with output.open('x', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f'Read {len(flags)} datasets and {len(matched)} evaluation files.')
    for r in rows:
        print(f"{r['model']} | {r['original_setting']} | {r['dataset']} | "
              f"pairs={r['n_pairs']} | mixed+changed={r['n_mixed_and_changed']} | {r['use']}")
    for label in sorted({r['use'] for r in rows}):
        subset = [r for r in rows if r['use'] == label]
        print(f"{label}: {len(subset)} comparisons, {sum(r['n_pairs'] for r in subset):,} pairs")
    print(f"All completed comparisons: {len(rows)}, {sum(r['n_pairs'] for r in rows):,} pairs")
    print('Totals are model/cohort-specific; not unique documents.')
    if missing:
        print(f'WARNING: {len(missing)} incomplete groups omitted.', file=sys.stderr)
    print(f'Saved: {output}')
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--datasets', type=Path, default=ROOT / '800 datasets_CS_uniform_distribution.zip')
    p.add_argument('--results', type=Path, default=None, help='Results folder or ZIP archive')
    p.add_argument('--output', type=Path, default=ROOT / 'pair_counts.csv', help='New CSV file (must not already exist)')
    args = p.parse_args()
    results = args.results
    if results is None:
        options = [p for p in (ROOT / 'Results', ROOT / 'new updating tables and scores.zip') if p.exists()]
        if len(options) != 1:
            p.error('Provide --results PATH, or keep exactly one default Results folder/ZIP beside the script.')
        results = options[0]
    try:
        run(args.datasets, results, args.output)
    except (OSError, ValueError, zipfile.BadZipFile) as e:
        p.exit(1, f'ERROR: {e}\n')


if __name__ == '__main__':
    main()
