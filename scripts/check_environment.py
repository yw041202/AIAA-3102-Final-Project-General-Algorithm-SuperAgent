"""Check the exact environment needed by the archived prediction models."""
from importlib.metadata import PackageNotFoundError, version
import argparse
from pathlib import Path
import platform
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--vision', action='store_true', help='also check the optional CPU vision lock')
    parser.add_argument('--models', action='store_true', help='also check the December classifier extension lock')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    expected_python = (root / '.python-version').read_text().strip()
    errors = []
    if platform.python_implementation() != 'CPython' or platform.python_version() != expected_python:
        errors.append(f'Use CPython {expected_python}; found {platform.python_implementation()} {platform.python_version()}')
    lines = (root / 'requirements.lock').read_text().splitlines()
    if args.vision:
        lines += (root / 'requirements-vision.lock').read_text().splitlines()
    if args.models:
        lines += (root / 'requirements-models.lock').read_text().splitlines()
    for line in lines:
        if not line or line.startswith(('#', '-')):
            continue
        name, expected = line.split('==', 1)
        try:
            actual = version(name)
        except PackageNotFoundError:
            actual = 'not installed'
        if actual != expected:
            errors.append(f'{name}: expected {expected}, found {actual}')
    if errors:
        print('\n'.join(errors))
        return 1
    print(f'Environment matches CPython {expected_python} and all locked dependencies.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
