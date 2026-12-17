"""graphiti's generic query path (seam 2).

What reaches ``execute_query`` or ``session().run`` outside the driver's
operation objects runs as portable Cypher. graphiti-core 1.0 sends nothing
there itself; the MCP server sends one text. Two rules guard that path:

* A FalkorDB or Neo4j function is refused before any connection: such a query
  comes from a provider branch of graphiti that leaked past the operations.
* Every other text is compared with the reviewed list. In strict mode an
  unknown text is refused, so the graphiti suite fails on any query that nobody
  reviewed.
"""

from __future__ import annotations

import ast
import logging
from datetime import UTC, datetime
from pathlib import Path

import graphiti_core
import pytest
from conftest import offline_graphiti

from graphiti_age_driver import AGEDriver, UnsupportedQueryError
from graphiti_age_driver.driver import REVIEWED_QUERIES

# Port 1 refuses every connection, so a query that got past the checks would
# raise a connection error, not UnsupportedQueryError.
OFFLINE = {'host': '127.0.0.1', 'port': 1, 'user': 'x', 'password': 'x', 'dbname': 'x'}


@pytest.mark.parametrize(
    'query',
    [
        "CALL db.idx.fulltext.queryNodes('Entity', $query) YIELD node RETURN node",
        'MATCH (n:Entity) SET n.name_embedding = vecf32($e) RETURN n.uuid AS uuid',
        'MATCH (n) RETURN (2 - vec.cosineDistance(n.e, vecf32($v))) / 2 AS score',
        'CALL db.index.fulltext.queryNodes("node_name_and_summary", $q) YIELD node RETURN node',
        'CALL db.indexes()',
    ],
)
async def test_a_falkordb_function_is_refused_before_any_connection(query):
    driver = AGEDriver(**OFFLINE)

    with pytest.raises(UnsupportedQueryError, match='bypassed the driver interfaces'):
        await driver.execute_query(query, query='x')


async def test_strict_mode_refuses_an_unreviewed_query():
    driver = AGEDriver(**OFFLINE, strict=True)

    with pytest.raises(UnsupportedQueryError, match='Unreviewed'):
        await driver.execute_query('MATCH (n:Entity {uuid: $uuid}) RETURN n.name AS name', uuid='x')


def test_no_reviewed_query_comes_from_graphiti_core():
    """graphiti-core 1.0 moved its last two generic texts into operation
    methods, which the driver overrides."""
    assert [name for name in REVIEWED_QUERIES if name.startswith('graphiti_core.')] == []


# The driver methods that run caller Cypher. graphiti code outside its driver
# package must not call them: such a call bypasses the operation objects.
_GENERIC_ENTRY_POINTS = frozenset({'execute_query', 'session', 'transaction'})


def test_graphiti_core_outside_its_driver_package_sends_no_query():
    """A graphiti bump that adds a direct query fails here, in CI, before the
    strict suite or production meets the new text."""
    package = Path(graphiti_core.__file__).parent
    calls = []
    for path in sorted(package.rglob('*.py')):
        if (package / 'driver') in path.parents:
            continue
        tree = ast.parse(path.read_text(encoding='utf-8'))
        calls += [
            f'{path.relative_to(package)}:{node.lineno} {node.func.attr}'
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in _GENERIC_ENTRY_POINTS
        ]
    assert calls == []


@pytest.mark.integration
async def test_an_unreviewed_query_runs_with_one_warning_when_not_strict(caplog, driver):
    lenient = AGEDriver(database=driver.graph, _store=driver._store)
    driver._store.strict = False
    query = 'MATCH (n:Saga) RETURN count(n) AS sagas'

    with caplog.at_level(logging.WARNING, logger='graphiti_age_driver.driver'):
        first, _, _ = await lenient.execute_query(query)
        await lenient.execute_query(query)

    assert first == [{'sagas': 0}]
    assert [r.message for r in caplog.records].count(
        'Unreviewed graphiti query on the generic AGE path: ' + query
    ) == 1


@pytest.mark.integration
async def test_the_saga_lookup_finds_the_saga_and_does_not_create_a_second(driver):
    """Graphiti._get_or_create_saga, the add_episode path for a saga. From
    graphiti-core 1.0 the lookup is saga_node_ops.get_by_name."""
    graphiti = offline_graphiti(driver)
    created_at = datetime(2026, 11, 9, 1, 0, tzinfo=UTC)

    # add_episode passes the driver of the episode's group.
    homelab, paperclip = driver.clone('homelab'), driver.clone('paperclip')
    first = await graphiti._get_or_create_saga('weekly sync', 'homelab', created_at, homelab)
    again = await graphiti._get_or_create_saga('weekly sync', 'homelab', created_at, homelab)
    other_group = await graphiti._get_or_create_saga(
        'weekly sync', 'paperclip', created_at, paperclip
    )

    assert again.uuid == first.uuid
    assert again.created_at == created_at
    assert other_group.uuid != first.uuid
    sagas = await driver.saga_node_ops.get_by_group_ids(homelab, ['homelab'])
    assert [saga.uuid for saga in sagas] == [first.uuid]


@pytest.mark.integration
async def test_get_status_runs_through_a_session_and_returns_none(driver):
    """The MCP get_status tool reads the result only when it is truthy."""
    async with driver.session() as session:
        result = await session.run('MATCH (n) RETURN count(n) as count')

    assert result is None
