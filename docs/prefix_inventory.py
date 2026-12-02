"""Prepare a root-level Sphinx inventory that links to versioned pages."""

import posixpath
import re
import zlib
from argparse import ArgumentParser
from pathlib import Path


ENTRY = re.compile(r'^(.+?\s+\S+:\S+\s+-?\d+\s+)(\S*)(\s+.*)$')


def prefix_inventory(source: Path, destination: Path, series: str) -> None:
    *header, content = source.read_bytes().split(b'\n', maxsplit=4)
    if len(header) != 4 or header[0] != b'# Sphinx inventory version 2':
        raise ValueError(f'{source} is not a Sphinx version 2 inventory')

    entries = []
    for line in zlib.decompress(content).decode().splitlines():
        match = ENTRY.fullmatch(line)
        if match is None:
            raise ValueError(f'Unrecognized inventory entry in {source}: {line}')
        prefix, uri, suffix = match.groups()
        entries.append(prefix + posixpath.join(series, uri) + suffix + '\n')

    compressed = zlib.compress(''.join(entries).encode())
    destination.write_bytes(b'\n'.join(header) + b'\n' + compressed)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('destination', type=Path)
    parser.add_argument('series')
    options = parser.parse_args()
    prefix_inventory(options.source, options.destination, options.series)
