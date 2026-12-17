"""One AGE graph for each graphiti group (homelab#332, stories 32 and 37).

graphiti clones the driver for a single group, and the MCP server caches one
clone for each group. The clone reads and writes only its group's graph, which
it creates with its labels and indexes on first use, once.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from conftest import axis, connect, offline_graphiti, unique_name
from graphiti_core.nodes import EntityNode, EpisodeType, EpisodicNode
from graphiti_core.utils.maintenance.graph_data_operations import clear_data

from graphiti_age_driver.schema import EDGE_LABELS, VERTEX_LABELS, index_names

pytestmark = pytest.mark.integration

NOW = datetime(2026, 11, 9, 2, 0, tzinfo=UTC)


def _episode(name: str, group: str, valid_at: datetime, content: str = 'c') -> EpisodicNode:
    return EpisodicNode(
        name=name,
        group_id=group,
        created_at=NOW,
        valid_at=valid_at,
        source=EpisodeType.message,
        source_description='conversation message',
        content=content,
        entity_edges=[],
    )


def _graph_indexes(graph: str) -> set[str]:
    with connect() as conn:
        rows = conn.execute('SELECT indexname FROM pg_indexes WHERE schemaname = %s', (graph,))
        return {row[0] for row in rows}


# The tables of a graph and, for each one, whether it has an index that AGE's
# find_usable_btree_index_for_attr(rel, 1) accepts: a valid btree, not partial,
# on the id column (column 1) only.
_ID_INDEX_BY_TABLE = """
SELECT t.tablename,
       EXISTS (
           SELECT 1
             FROM pg_index x
             JOIN pg_class i ON i.oid = x.indexrelid
             JOIN pg_am am ON am.oid = i.relam
            WHERE x.indrelid = c.oid
              AND x.indkey::text = '1'
              AND am.amname = 'btree'
              AND x.indisvalid
              AND x.indpred IS NULL
       )
  FROM pg_tables t
  JOIN pg_namespace n ON n.nspname = t.schemaname
  JOIN pg_class c ON c.relnamespace = n.oid AND c.relname = t.tablename
 WHERE t.schemaname = %s
"""


def _tables_without_id_index(graph: str) -> set[str]:
    with connect() as conn:
        rows = conn.execute(_ID_INDEX_BY_TABLE, (graph,)).fetchall()
    assert {row[0] for row in rows} >= {*VERTEX_LABELS, *EDGE_LABELS}
    return {table for table, indexed in rows if not indexed}


async def test_every_label_table_has_a_btree_index_on_id(driver):
    """AGE's SET and DELETE find the row to change through a btree index on the
    id column (cypher_set.c and cypher_delete.c of AGE 1.8.0). Without it, each
    write scans the whole label table.

    🚨 AGE 1.8.0 makes this index for a vertex label only, so the driver makes
    it for each edge label. The plan gate cannot see the scan: it occurs inside
    the executor node "Custom Scan (Cypher Set)", not in the plan.
    """
    group = unique_name('grp')
    clone = driver.clone(group)
    await clone.build_indices_and_constraints()

    assert _tables_without_id_index(group) == set()

    # The index is the driver's own: delete_all_indexes drops it, and
    # build_indices_and_constraints makes it again on the existing graph.
    await clone.delete_all_indexes()
    assert _tables_without_id_index(group) == set(EDGE_LABELS)
    await clone.build_indices_and_constraints()
    assert _tables_without_id_index(group) == set()


def test_the_default_group_maps_to_the_default_graph(driver):
    """With FALKORDB, graphiti names the default group "_", which AGE refuses
    as a graph name (3 characters at least)."""
    assert driver.clone('_') is driver
    assert driver.clone(driver.graph) is driver
    assert driver.clone('homelab').graph == 'homelab'
    assert driver.clone('homelab').clone('_').graph == driver.graph


def test_a_group_that_cannot_be_a_graph_name_is_refused(driver):
    with pytest.raises(ValueError, match='graph name'):
        driver.clone('ab-')


async def test_a_group_id_with_a_dash_gets_its_own_graph(driver):
    """graphiti accepts a dash in a group id, and so does AGE in a graph name."""
    group = unique_name('grp').replace('_', '-')
    clone = driver.clone(group)
    node = EntityNode(name='Alice', group_id=group, labels=['Person'], created_at=NOW)
    node.name_embedding = axis(0)
    await clone.entity_node_ops.save(clone, node)

    found = await clone.entity_node_ops.get_by_group_ids(clone, [group])
    assert [n.uuid for n in found] == [node.uuid]
    assert set(index_names()) <= _graph_indexes(group)


async def test_a_group_graph_gets_every_index_once_on_first_use(driver):
    group = unique_name('grp')
    created: list[str] = []
    driver._store.statement_hooks.append(
        lambda sql, args, kind: created.append(sql) if 'create_graph' in sql else None
    )

    first, second = driver.clone(group), driver.clone(group)
    await first.episode_node_ops.save(first, _episode('one', group, NOW))
    await second.episode_node_ops.save(second, _episode('two', group, NOW))

    assert len(created) == 1
    assert set(index_names()) <= _graph_indexes(group)


async def test_a_failed_graph_creation_fails_the_call_and_is_tried_again(driver):
    """A clone whose graph cannot be created must not run unindexed: the first
    statement fails, and the next call tries again."""
    clone = driver.clone('public')  # a schema that exists and is no graph

    for _ in range(2):
        with pytest.raises(Exception, match='public'):
            await clone.episode_node_ops.save(clone, _episode('one', 'public', NOW))
    assert 'public' not in driver._store.ready_graphs


async def test_a_group_clone_reads_and_writes_only_its_graph(driver):
    group = unique_name('grp')
    clone = driver.clone(group)
    node = EntityNode(name='Alice', group_id=group, labels=['Person'], created_at=NOW)
    node.name_embedding = axis(0)
    await clone.entity_node_ops.save(clone, node)

    assert [
        n.uuid for n in await clone.entity_node_ops.get_by_uuids(clone, [node.uuid], group)
    ] == [node.uuid]
    assert await driver.entity_node_ops.get_by_uuids(driver, [node.uuid], group) == []


async def test_get_by_group_ids_reads_each_group_in_its_own_graph(driver):
    """As graphiti-core 1.0 does on FalkorDB: the base driver reads a group in
    the group's graph, and more groups merge newest uuid first."""
    first, second = unique_name('grp'), unique_name('grp')
    nodes = []
    for index, group in enumerate((first, second)):
        node = EntityNode(name=f'n{index}', group_id=group, created_at=NOW)
        node.name_embedding = axis(index)
        await driver.clone(group).entity_node_ops.save(driver.clone(group), node)
        nodes.append(node)

    ops = driver.entity_node_ops
    assert [n.uuid for n in await ops.get_by_group_ids(driver, [first])] == [nodes[0].uuid]
    merged = await ops.get_by_group_ids(driver, [first, second], limit=1)
    assert [n.uuid for n in merged] == [max(node.uuid for node in nodes)]


async def test_retrieve_episodes_reads_the_group_graph(driver):
    """graphiti's test_graphiti_retrieve_episodes, with its episodes in the
    group's graph, where add_episode writes them."""
    group = unique_name('grp')
    clone = driver.clone(group)
    episodes = [
        _episode(f'test_episode_{n}', group, NOW - timedelta(days=2 * n), f'Test message {n}')
        for n in (1, 2, 3)
    ]
    for episode in episodes:
        await clone.episode_node_ops.save(clone, episode)

    found = await offline_graphiti(driver).retrieve_episodes(
        NOW - timedelta(days=3), last_n=5, source=EpisodeType.message, group_ids=[group]
    )

    assert [episode.name for episode in found] == ['test_episode_3', 'test_episode_2']


async def test_clear_data_clears_the_groups_in_the_drivers_graph_and_their_own(driver):
    """As on FalkorDB in graphiti-core 1.0: the groups' data goes from the
    driver's graph and from each group's own graph. Other groups stay."""
    group, kept = unique_name('grp'), unique_name('grp')
    clone = driver.clone(group)
    in_group_graph = _episode('in group graph', group, NOW)
    in_default_graph = _episode('in default graph', group, NOW)
    other_group = _episode('other group', kept, NOW)
    await clone.episode_node_ops.save(clone, in_group_graph)
    await driver.episode_node_ops.save(driver, in_default_graph)
    await driver.episode_node_ops.save(driver, other_group)

    await clear_data(driver, [group])

    ops = driver.episode_node_ops
    assert await ops.get_by_uuids(driver, [in_default_graph.uuid], group) == []
    assert await ops.get_by_uuids(clone, [in_group_graph.uuid], group) == []
    assert [e.uuid for e in await ops.get_by_uuids(driver, [other_group.uuid], kept)] == [
        other_group.uuid
    ]


async def test_clear_data_creates_no_graph_for_a_group(driver):
    group = unique_name('grp')

    await clear_data(driver, [group])

    assert not await driver._graph_exists(group)
    assert group not in driver._store.ready_graphs


async def test_an_embedding_of_another_dimension_is_refused(driver):
    """The HNSW index is partial on 1024 dimensions: a 384-dimension row would be
    stored, unindexed and invisible to every search."""
    node = EntityNode(name='Alice', group_id='homelab', created_at=NOW)
    node.name_embedding = [0.1] * 384

    with pytest.raises(ValueError, match='384 dimensions'):
        await driver.entity_node_ops.save(driver, node)
