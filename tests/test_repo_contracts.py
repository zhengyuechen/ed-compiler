#!/usr/bin/env python3
"""Documentation links, the version table and the changelog header of the repository."""
import os
import re
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def check_links(rel_path):
    """Verify every relative markdown link in rel_path resolves on disk."""
    full = os.path.join(HERE, rel_path)
    text = open(full, encoding='utf-8').read()
    base = os.path.dirname(full)
    bad = []
    for target in re.findall(r'\]\(([^)]+)\)', text):
        clean = target.split('#', 1)[0].strip()
        if not clean or '://' in clean or clean.startswith(('mailto:', 'private/')):
            continue
        if not os.path.exists(os.path.join(base, clean)):
            bad.append(f'{rel_path}: broken link {target}')
    return bad


def check_versions_aliases():
    """Every class that docs/VERSIONS.md names (`class X`) is defined in src/edc/dmrg/gpu.py, and every source file it
    names exists (paths under edc/ are inside src/)."""
    text = open(os.path.join(HERE, 'docs', 'VERSIONS.md'), encoding='utf-8').read()
    gpu = open(os.path.join(HERE, 'src', 'edc', 'dmrg', 'gpu.py'), encoding='utf-8').read()
    bad = []
    for cls in sorted(set(re.findall(r'class `([A-Za-z_][A-Za-z0-9_]*)`', text))):
        if not re.search(r'^class ' + cls + r'\b', gpu, re.M):
            bad.append(f'docs/VERSIONS.md: class {cls} not in src/edc/dmrg/gpu.py')
    for path in sorted(set(re.findall(r'`((?:edc|explore|bench|tests|gapcert)/[A-Za-z0-9_./-]+\.py)`', text))):
        full = os.path.join(HERE, 'src', path) if path.startswith('edc/') else os.path.join(HERE, path)
        if not os.path.isfile(full):
            bad.append(f'docs/VERSIONS.md: missing file {path}')
    return bad


def check_changelog():
    """CHANGELOG.md exists and starts with its title (names that must not appear anywhere are checked before every push)."""
    path = os.path.join(HERE, 'CHANGELOG.md')
    if not os.path.isfile(path):
        return ['CHANGELOG.md missing']
    if not open(path, encoding='utf-8').read().lstrip().startswith('# Changelog'):
        return ['CHANGELOG.md must start with "# Changelog"']
    return []


def main():
    issues = []
    for doc in ('AGENTS.md', 'README.md', 'docs/GUIDE.md', 'docs/VERSIONS.md'):
        issues.extend(check_links(doc))
    issues.extend(check_versions_aliases())
    issues.extend(check_changelog())
    if issues:
        for item in issues:
            print('FAIL:', item)
        return 1
    print('repo contracts: links of AGENTS.md, README.md, docs/GUIDE.md, docs/VERSIONS.md; version table; CHANGELOG.md: ok')
    return 0


if __name__ == '__main__':
    sys.exit(main())
