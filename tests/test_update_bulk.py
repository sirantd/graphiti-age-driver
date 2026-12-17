"""graphiti-core 1.0: the update-only bulk writes, the group scope of a UUID, the
caller's transaction, and the graph form of nested values.

Concurrent ingestion writes a stored node or edge through
``graph_ops.update_entity_nodes_bulk`` and ``update_entity_edges_bulk``, in the
transaction of ``execute_write``. These change what exists and create nothing, so
a node or an edge that another writer deleted stays deleted.

Every read by uuid takes the group: a UUID of another group is not found.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any

import pytest
from conftest import axis, offline_graphiti, unique_name
from graphiti_core.edges import EntityEdge
from graphiti_core.errors import EdgeNotFoundError, NodeNotFoundError
from graphiti_core.nodes import EntityNode, EpisodeType, EpisodicNode

pytestmark = pytest.mark.integration

NOW = datetime(2026, 11, 24, 2, 0, tzinfo=UTC)


def _entity(name: str, group: str, index: int) -> EntityNode:
    return EntityNode(
        name=name,
        group_id=group,
        labels=['Entity'],
        name_embedding=axis(index),
        summary=f'{name} summary',
        created_at=NOW,
    )


def _record(node: EntityNode) -> dict[str, Any]:
    """The entity record of graphiti's bulk writes (bulk_utils._entity_node_record)."""
    return {
        'uuid': node.uuid,
        'name': node.name,
        'group_id': node.group_id,
        'summary': node.summary,
        'created_at': node.created_at,
        'name_embedding': node.name_embedding,
        'labels': list({*node.labels, 'Entity'}),
    }


def _edge(source: EntityNode, target: EntityNode, fact: str) -> EntityEdge:
    return EntityEdge(
        source_node_uuid=source.uuid,
        target_node_uuid=target.uuid,
        name='KNOWS',
        fact=fact,
        fact_embedding=axis(7),
        group_id=source.group_id,
        created_at=NOW,
        episodes=[],
    )


def _episode(group: str, **fields: Any) -> EpisodicNode:
    return EpisodicNode(
        name='e1',
        group_id=group,
        created_at=NOW,
        valid_at=NOW,
        source=EpisodeType.message,
        source_description='conversation message',
        content='c',
        entity_edges=[],
        **fields,
    )


async def test_update_entity_nodes_bulk_changes_a_stored_node_and_creates_no_absent_node(driver):
    group = driver.graph
    stored = _entity('alice', group, 0)
    await driver.entity_node_ops.save(driver, stored)
    absent = _entity('bob', group, 1)
    stored.summary = 'changed'

    async def update(tx):
        await driver.graph_ops.update_entity_nodes_bulk(
            driver, tx, [_record(stored), _record(absent)]
        )

    await driver.execute_write(update)

    ops = driver.entity_node_ops
    assert (await ops.get_by_uuid(driver, stored.uuid, group)).summary == 'changed'
    with pytest.raises(NodeNotFoundError):
        await ops.get_by_uuid(driver, absent.uuid, group)


async def test_update_entity_edges_bulk_changes_a_stored_edge_and_creates_no_absent_edge(driver):
    group = driver.graph
    alice, bob = _entity('alice', group, 0), _entity('bob', group, 1)
    await driver.entity_node_ops.save_bulk(driver, [alice, bob])
    stored = _edge(alice, bob, 'alice knows bob')
    await driver.entity_edge_ops.save(driver, stored)
    absent = _edge(bob, alice, 'bob knows alice')
    stored.fact = 'alice knows bob well'

    async def update(tx):
        await driver.graph_ops.update_entity_edges_bulk(
            driver, tx, [stored.model_dump(), absent.model_dump()]
        )

    await driver.execute_write(update)

    ops = driver.entity_edge_ops
    assert (await ops.get_by_uuid(driver, stored.uuid, group)).fact == 'alice knows bob well'
    with pytest.raises(EdgeNotFoundError):
        await ops.get_by_uuid(driver, absent.uuid, group)


async def test_an_edge_uuid_of_another_group_is_not_found(driver):
    group, other = unique_name('grp'), unique_name('oth')
    clone = driver.clone(group)
    alice, bob = _entity('alice', group, 0), _entity('bob', group, 1)
    await clone.entity_node_ops.save_bulk(clone, [alice, bob])
    edge = _edge(alice, bob, 'alice knows bob')
    await clone.entity_edge_ops.save(clone, edge)

    ops = clone.entity_edge_ops
    assert (await ops.get_by_uuid(clone, edge.uuid, group)).uuid == edge.uuid
    # The same graph with another group, and the other group's graph.
    for executor in (clone, driver.clone(other)):
        with pytest.raises(EdgeNotFoundError):
            await ops.get_by_uuid(executor, edge.uuid, other)


async def test_remove_episode_with_another_group_changes_nothing(driver):
    group, other = unique_name('grp'), unique_name('oth')
    clone = driver.clone(group)
    episode = _episode(group)
    await clone.episode_node_ops.save(clone, episode)

    with pytest.raises(NodeNotFoundError):
        await offline_graphiti(driver).remove_episode(episode.uuid, group_id=other)

    assert (await clone.episode_node_ops.get_by_uuid(clone, episode.uuid, group)).uuid == (
        episode.uuid
    )


async def test_the_operations_join_the_transaction_of_the_driver(driver):
    """graphiti's namespace API passes the ``tx`` of ``driver.transaction()``."""
    group = driver.graph
    kept, rolled_back = _entity('kept', group, 0), _entity('rolled back', group, 1)

    async with driver.transaction() as tx:
        await driver.entity_node_ops.save(driver, kept, tx=tx)
    with pytest.raises(RuntimeError, match='stop'):
        async with driver.transaction() as tx:
            await driver.entity_node_ops.save(driver, rolled_back, tx=tx)
            raise RuntimeError('stop')

    found = await driver.entity_node_ops.get_by_uuids(driver, [kept.uuid, rolled_back.uuid], group)
    assert [node.uuid for node in found] == [kept.uuid]


async def test_episode_metadata_is_a_json_string_in_the_graph(driver):
    group = driver.graph
    episode = _episode(group, episode_metadata={'channel': 'slack', 'thread': [1, 2]})
    await driver.episode_node_ops.save(driver, episode)

    rows = await driver._read(
        'MATCH (e:Episodic) WHERE e.uuid = $uuid RETURN e.episode_metadata AS metadata',
        {'uuid': episode.uuid},
    )
    assert json.loads(rows[0]['metadata']) == episode.episode_metadata
    found = await driver.episode_node_ops.get_by_uuid(driver, episode.uuid, group)
    assert found.episode_metadata == episode.episode_metadata


async def test_an_episode_of_graphiti_core_0_32_reads_without_metadata(driver):
    """Driver 4038167 with graphiti-core 0.32 stored no episode_metadata."""
    group = driver.graph
    episode = _episode(group)
    await driver.episode_node_ops.save(driver, episode)
    await driver._write(
        [
            (
                'MATCH (e:Episodic) WHERE e.uuid = $uuid REMOVE e.episode_metadata',
                {'uuid': episode.uuid},
            )
        ]
    )

    found = await driver.episode_node_ops.get_by_uuid(driver, episode.uuid, group)
    assert found.episode_metadata is None


async def test_a_nested_attribute_is_a_json_string_and_an_old_map_still_reads(driver):
    """graphiti-core 1.0 stores a dict, or a list of dicts or lists, as a JSON
    string. Driver 4038167 with graphiti-core 0.32 stored it as an agtype map:
    such a value reads back as a dict."""
    group = driver.graph
    node = _entity('alice', group, 0)
    node.attributes = {'address': {'city': 'Brisbane'}, 'tags': ['a', 'b']}
    await driver.entity_node_ops.save(driver, node)

    rows = await driver._read(
        'MATCH (n:Entity) WHERE n.uuid = $uuid RETURN n.address AS address, n.tags AS tags',
        {'uuid': node.uuid},
    )
    assert rows == [{'address': json.dumps({'city': 'Brisbane'}), 'tags': ['a', 'b']}]

    await driver._write(
        [
            (
                "MATCH (n:Entity) WHERE n.uuid = $uuid SET n.address = {city: 'Brisbane'}",
                {'uuid': node.uuid},
            )
        ]
    )
    found = await driver.entity_node_ops.get_by_uuid(driver, node.uuid, group)
    assert found.attributes['address'] == {'city': 'Brisbane'}
