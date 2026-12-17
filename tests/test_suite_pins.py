"""The pins and the census of graphiti-core's suite — server-free.

The gate runs graphiti-core's own tests from the source tarball of the release
that the test extra installs. These checks make sure that the two are one
release, and that the gate runs, deselects and lifts exactly what
``suite/suite_census.py`` says. Run ``ci/fetch-graphiti-suite.sh`` first; a
missing suite fails here, it does not skip.
"""

from __future__ import annotations

import ast
import importlib.metadata
import importlib.util
import json
import pathlib
import tomllib

import pytest

SUITE = pathlib.Path(__file__).resolve().parent.parent / 'suite'


def _census():
    spec = importlib.util.spec_from_file_location('suite_census', SUITE / 'suite_census.py')
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


census = _census()


@pytest.fixture(scope='module')
def fetched() -> pathlib.Path:
    if not (SUITE / 'tests').is_dir():
        pytest.fail('the graphiti suite is not fetched: run ci/fetch-graphiti-suite.sh')
    return SUITE


def _test_functions(path: pathlib.Path) -> list[ast.AsyncFunctionDef | ast.FunctionDef]:
    tree = ast.parse(path.read_text())
    return [
        node
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name.startswith('test_')
    ]


def _pin(name: str) -> str:
    """One value of ci/pins.env (``NAME='value'``)."""
    for line in (SUITE.parent / 'ci' / 'pins.env').read_text().splitlines():
        if line.startswith(f'{name}='):
            return line.split('=', 1)[1].strip().strip('\'"')
    raise AssertionError(f'{name} is not in ci/pins.env')


def test_the_suite_is_the_release_that_is_installed(fetched):
    """📌 PyPI has no graphiti-core 1.0.0 wheel (upstream publish failed
    2026-12-16). The test extra installs the commit of tag v1.0.0 from git, and
    the suite comes from the tarball of the same commit. When 1.0.0 is on PyPI,
    pin ``==1.0.0`` and compare the installed version with the fetched one only.
    The homelab role truenas-graphiti must install the same release."""
    ref = _pin('GRAPHITI_REF')
    installed = importlib.metadata.distribution('graphiti-core')
    direct_url = json.loads(installed.read_text('direct_url.json') or '{}')
    source = tomllib.loads((fetched / 'graphiti-pyproject.toml').read_text())['project']['version']
    test_extra = tomllib.loads((SUITE.parent / 'pyproject.toml').read_text())['project'][
        'optional-dependencies'
    ]['test']

    assert direct_url.get('vcs_info', {}).get('commit_id') == ref
    assert [dep for dep in test_extra if dep.startswith('graphiti-core')] == [
        f'graphiti-core @ git+https://github.com/getzep/graphiti@{ref}'
    ]
    assert installed.version == source == '1.0.0rc1'


def test_the_census_names_every_test_of_the_suite_files(fetched):
    found = [
        f'{name}::{function.name}'
        for name in census.SUITE_FILES
        for function in _test_functions(fetched / name)
    ]

    assert found == list(census.SUITE_TESTS)


def test_every_suite_test_but_the_driverless_ones_takes_the_shadowed_fixture(fetched):
    driverless = [
        f'{name}::{function.name}'
        for name in census.SUITE_FILES
        for function in _test_functions(fetched / name)
        if 'graph_driver' not in [arg.arg for arg in function.args.args]
    ]

    assert driverless == list(census.DRIVERLESS_TESTS)


def test_no_other_file_takes_the_shadowed_fixture(fetched):
    """🚨 A new graphiti test file with a driver test fails here until the census
    selects it or names it in NOT_SELECTED."""
    found = sorted(
        str(path.relative_to(fetched))
        for path in (fetched / 'tests').rglob('test_*.py')
        if any(
            'graph_driver' in [arg.arg for arg in function.args.args]
            for function in _test_functions(path)
        )
    )

    assert found == sorted(census.SUITE_FILES + census.NOT_SELECTED)


def test_each_deselected_test_is_a_suite_test():
    functions = {test.split('[')[0] for test in census.DESELECTED}
    assert functions <= set(census.SUITE_TESTS)
    assert len(census.DESELECTED) == len(set(census.DESELECTED)) == 22


def test_the_fetch_lifted_exactly_the_falkordb_skips(fetched):
    text = (fetched / 'tests/test_graphiti_mock.py').read_text()

    assert (
        text.count('if False:  # AGE: lifted by ci/lift-falkordb-skips.py') == census.LIFTED_SKIPS
    )
    lines = [line.strip() for line in text.split('\n')]
    assert not [
        index
        for index, line in enumerate(lines[:-1])
        if line == 'if graph_driver.provider == GraphProvider.FALKORDB:'
        and lines[index + 1].startswith('pytest.skip(')
    ]
