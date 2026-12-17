"""The plan gate (seam 4): every statement the driver sends reads its label tables
through an index.

A test of "the index exists" is not enough, because the plan is what silently
changes. So this file runs a workload that calls EVERY public method of the 11
operation objects of graphiti-core 1.0 on a seeded graph, records every
statement at the one place the driver sends SQL (``_execute``), and asks
PostgreSQL for the plan of exactly that statement with its real parameters.

The rules for a plan, as in sirantd/cognee-age-adapter:

* ``enable_seqscan``, ``enable_hashjoin`` and ``enable_mergejoin`` are off. On
  small test data PostgreSQL can choose a sequential scan even when the index is
  correct; with the three off, it takes an index whenever one serves the query.
* ⚠ So a sequential scan is not the only sign of a missing index: the planner
  can read a whole table through an unrelated index instead. The check is
  therefore (a) no ``Disabled: true`` in the plan, and (b) every scan of a label
  table carries an ``Index Cond`` or a ``Recheck Cond``, or is an index scan for
  an ``ORDER BY`` (the HNSW ``Order By``).
* 🚨 Every plan uses the statistics of the seed. The seed turns autovacuum off
  on the label tables of the throwaway graph, then analyzes them. The plan of a
  statement is read right after its call, before the whole-graph deletes empty
  the labels. Without these two rules the test failed at random: an autovacuum
  changed the statistics, and the planner read a label through a whole index.

The workload runs on the clone of ``GROUP``: graphiti-core 1.0 reads a group in
the graph of that group, so the seed and the reads must be in one graph.

``UNPLANNED`` is the closed list of calls whose plans are not checked: the reads
and deletes of a whole label, and the index DDL. They are in the workload, so
the census sees them.

graphiti's own Cypher on the generic path gets the same check: each text of
``driver.REVIEWED_QUERIES`` runs with the parameters that graphiti sends.
"""

from __future__ import annotations

import inspect
import re
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta
from typing import Any, LiteralString, cast
from uuid import uuid4

import pytest
from conftest import EMBEDDING_DIM, axis, connect, unique_name
from graphiti_core.driver.driver import GraphDriver
from graphiti_core.edges import (
    CommunityEdge,
    EntityEdge,
    EpisodicEdge,
    HasEpisodeEdge,
    NextEpisodeEdge,
)
from graphiti_core.nodes import CommunityNode, EntityNode, EpisodeType, EpisodicNode, SagaNode
from graphiti_core.search.search_filters import ComparisonOperator, DateFilter, SearchFilters
from graphiti_core.utils.bulk_utils import _entity_edge_record, _entity_node_record
from psycopg import sql

from graphiti_age_driver import AGEDriver
from graphiti_age_driver.driver import REVIEWED_QUERIES
from graphiti_age_driver.schema import EDGE_LABELS, VERTEX_LABELS

pytestmark = pytest.mark.integration

LABEL_TABLES = (*VERTEX_LABELS, *EDGE_LABELS)
# AGE's default-label tables. An unlabeled pattern such as the HAS_MEMBER target
# (m) also reads them, and the planner may read an empty one through its whole
# index. Every statement of the driver creates a labeled row, so both stay
# empty. The test asserts that instead of their plans.
DEFAULT_LABEL_TABLES = ('_ag_label_vertex', '_ag_label_edge')

# Calls whose plans are not checked. Asserted by name; they run last.
UNPLANNED = (
    'graph_ops.clear_data[all groups]',  # MATCH (n:L) DETACH DELETE n
    'graph_ops.remove_communities[all groups]',  # MATCH (c:Community) DETACH DELETE c
    'graph_ops.get_community_clusters[all groups]',  # the group ids of all entities
    'graph_ops.delete_all_indexes',  # DROP INDEX
    'graph_ops.build_indices_and_constraints',  # CREATE INDEX
)

# The graph of the group is the graph of the workload. A new name for each run,
# as the fixture drops each graph that the driver made.
GROUP = unique_name('plans')
NOW = datetime(2026, 11, 9, 3, 0, tzinfo=UTC)
# Rows of filler on every label, so that a full read costs more than an index
# lookup. Measured in Stage A: on 4 edges the planner read the whole edge table
# through an unrelated index although the start_id index served the query.
FILLER = 1000

# (operation object, driver of the group, seed)
Call = Callable[[Any, AGEDriver, dict[str, Any]], Awaitable[Any]]

ENTITY_FILTER = SearchFilters(node_labels=['Person'])
EDGE_FILTER = SearchFilters(
    edge_types=['KNOWS'],
    node_labels=['Person'],
    valid_at=[[DateFilter(date=NOW, comparison_operator=ComparisonOperator.less_than_equal)]],
    invalid_at=[[DateFilter(comparison_operator=ComparisonOperator.is_null)]],
)


def _ends(s: dict[str, Any]) -> SearchFilters:
    return EDGE_FILTER.model_copy(
        update={
            'edge_source_node_uuids': [s['alice'].uuid],
            'edge_target_node_uuids': [s['bob'].uuid],
        }
    )


def _new_entity() -> EntityNode:
    return EntityNode(
        name='new', group_id=GROUP, labels=['Person'], created_at=NOW, name_embedding=axis(9)
    )


async def _bulk(d: AGEDriver, write: Callable[[Any], Awaitable[None]]) -> None:
    """A bulk write in the transaction of ``execute_write``, as graphiti sends it."""
    await d.execute_write(write)


def _episode_record(episode: EpisodicNode) -> dict[str, Any]:
    """bulk_utils.add_nodes_and_edges_bulk_tx: the episode as a dict."""
    record = dict(episode)
    record['source'] = str(record['source'].value)
    record.pop('labels', None)
    return record


def _vertex_calls(prop: str, new: Callable[[], Any], seeded: str) -> dict[str, Call]:
    """The calls of the methods that the four node operation classes share."""
    g = GROUP
    absent = str(uuid4())
    return {
        f'{prop}.save': lambda o, d, s: o.save(d, new()),
        f'{prop}.save_bulk': lambda o, d, s: o.save_bulk(d, [new(), new()]),
        f'{prop}.delete': lambda o, d, s: o.delete(d, new().model_copy(update={'uuid': absent})),
        f'{prop}.delete_by_group_id': lambda o, d, s: o.delete_by_group_id(d, 'absent'),
        f'{prop}.delete_by_uuids': lambda o, d, s: o.delete_by_uuids(d, [absent], g),
        f'{prop}.get_by_uuid': lambda o, d, s: o.get_by_uuid(d, s[seeded].uuid, g),
        f'{prop}.get_by_uuids': lambda o, d, s: o.get_by_uuids(d, [s[seeded].uuid, absent], g),
        f'{prop}.get_by_group_ids': _all(
            lambda o, d, s: o.get_by_group_ids(d, [g], 5),
            lambda o, d, s: o.get_by_group_ids(d, [g], 2, s[seeded].uuid),
        ),
    }


def _edge_calls(prop: str, new: Callable[[dict[str, Any]], Any], seeded: str) -> dict[str, Call]:
    """The calls of the methods that the five edge operation classes share."""
    g = GROUP
    absent = str(uuid4())
    return {
        f'{prop}.save': lambda o, d, s: o.save(d, new(s)),
        f'{prop}.save_bulk': lambda o, d, s: o.save_bulk(d, [new(s)]),
        f'{prop}.delete': lambda o, d, s: o.delete(d, new(s).model_copy(update={'uuid': absent})),
        f'{prop}.delete_by_group_id': lambda o, d, s: o.delete_by_group_id(d, 'absent'),
        f'{prop}.delete_by_uuids': lambda o, d, s: o.delete_by_uuids(d, [absent], g),
        f'{prop}.get_by_uuid': lambda o, d, s: o.get_by_uuid(d, s[seeded].uuid, g),
        f'{prop}.get_by_uuids': lambda o, d, s: o.get_by_uuids(d, [s[seeded].uuid, absent], g),
        f'{prop}.get_by_group_ids': _all(
            lambda o, d, s: o.get_by_group_ids(d, [g], 5),
            lambda o, d, s: o.get_by_group_ids(d, [g], 2, s[seeded].uuid),
        ),
    }


def _workload() -> dict[str, Call]:
    """``{'<property>.<method>[variant]': call}`` for every public method of the 11
    operation objects. The searches come first, the ``UNPLANNED`` calls last."""
    g = GROUP
    return {
        # search_ops
        'search_ops.edge_fulltext_search': _all(
            lambda o, d, s: o.edge_fulltext_search(d, 'Alice knows', SearchFilters(), [g], 5),
            lambda o, d, s: o.edge_fulltext_search(d, 'Alice knows', EDGE_FILTER, [g], 5),
        ),
        'search_ops.edge_similarity_search': _all(
            lambda o, d, s: o.edge_similarity_search(d, axis(5), SearchFilters(), [g], 5, 0.6),
            lambda o, d, s: o.edge_similarity_search(d, axis(5), _ends(s), [g], 5, 0.6),
        ),
        'search_ops.node_fulltext_search': _all(
            lambda o, d, s: o.node_fulltext_search(d, 'Alice', SearchFilters(), [g], 5),
            lambda o, d, s: o.node_fulltext_search(d, 'Alice', ENTITY_FILTER, [g], 5),
        ),
        'search_ops.node_similarity_search': _all(
            lambda o, d, s: o.node_similarity_search(d, axis(0), SearchFilters(), [g], 5, 0.6),
            lambda o, d, s: o.node_similarity_search(d, axis(0), ENTITY_FILTER, [g], 5, 0.6),
        ),
        'search_ops.episode_fulltext_search': lambda o, d, s: o.episode_fulltext_search(
            d, 'message', [g], 5
        ),
        'search_ops.edge_bfs_search': lambda o, d, s: o.edge_bfs_search(
            d, [s['alice'].uuid, s['episode_1'].uuid], 3, EDGE_FILTER, [g], 5
        ),
        'search_ops.node_bfs_search': lambda o, d, s: o.node_bfs_search(
            d, [s['alice'].uuid, s['episode_1'].uuid], ENTITY_FILTER, 3, [g], 5
        ),
        'search_ops.community_fulltext_search': lambda o, d, s: o.community_fulltext_search(
            d, 'friends', [g], 5
        ),
        'search_ops.community_similarity_search': lambda o, d, s: o.community_similarity_search(
            d, axis(7), [g], 5, 0.6
        ),
        'search_ops.get_embeddings_for_nodes': lambda o, d, s: o.get_embeddings_for_nodes(
            d, [s['alice'], s['bob']]
        ),
        'search_ops.get_embeddings_for_edges': lambda o, d, s: o.get_embeddings_for_edges(
            d, [s['knows']]
        ),
        'search_ops.get_embeddings_for_communities': lambda o, d, s: (
            o.get_embeddings_for_communities(d, [s['community']])
        ),
        'search_ops.get_node_distance_records': lambda o, d, s: o.get_node_distance_records(
            d, [s['bob'].uuid, s['carol'].uuid], s['alice'].uuid
        ),
        'search_ops.get_episode_mention_counts': lambda o, d, s: o.get_episode_mention_counts(
            d, [s['alice'].uuid, s['bob'].uuid]
        ),
        # entity_node_ops
        **_vertex_calls('entity_node_ops', _new_entity, 'alice'),
        'entity_node_ops.get_by_group_ids[with embeddings]': lambda o, d, s: o.get_by_group_ids(
            d, [g], 5, None, True
        ),
        'entity_node_ops.get_by_names': lambda o, d, s: o.get_by_names(d, ['Alice', 'Bob'], [g]),
        'entity_node_ops.get_by_attribute_values': lambda o, d, s: o.get_by_attribute_values(
            d, g, {'age': 30}, ['Person'], 5
        ),
        'entity_node_ops.load_embeddings': lambda o, d, s: o.load_embeddings(d, s['alice'], g),
        'entity_node_ops.load_embeddings_bulk': lambda o, d, s: o.load_embeddings_bulk(
            d, [s['alice'], s['bob']], g
        ),
        'entity_node_ops.get_episode_mention_count': lambda o, d, s: o.get_episode_mention_count(
            d, s['alice'].uuid, g
        ),
        # episode_node_ops
        **_vertex_calls('episode_node_ops', lambda: _episode('new', NOW), 'episode_1'),
        'episode_node_ops.get_by_entity_node_uuid': lambda o, d, s: o.get_by_entity_node_uuid(
            d, s['alice'].uuid, g
        ),
        'episode_node_ops.retrieve_episodes': _all(
            lambda o, d, s: o.retrieve_episodes(d, NOW, 3, 'message', group_ids=[g]),
            lambda o, d, s: o.retrieve_episodes(d, NOW, 3, None, 'saga', group_ids=[g]),
        ),
        # community_node_ops
        **_vertex_calls('community_node_ops', lambda: _community('new'), 'community'),
        'community_node_ops.load_name_embedding': lambda o, d, s: o.load_name_embedding(
            d, s['community'], g
        ),
        # saga_node_ops
        **_vertex_calls('saga_node_ops', lambda: _saga('new'), 'saga'),
        'saga_node_ops.get_by_name': lambda o, d, s: o.get_by_name(d, 'saga', g),
        'saga_node_ops.get_previous_episode_uuid': lambda o, d, s: o.get_previous_episode_uuid(
            d, s['saga'].uuid, s['episode_2'].uuid, g
        ),
        'saga_node_ops.get_episodes_for_summary': _all(
            lambda o, d, s: o.get_episodes_for_summary(d, s['saga'].uuid, g, None, 5),
            lambda o, d, s: o.get_episodes_for_summary(
                d, s['saga'].uuid, g, NOW - timedelta(days=9), 5
            ),
        ),
        # entity_edge_ops. 🚨 Not bob -> alice: with alice -> bob that is a pair
        # with two edges, and graphiti's label_propagation then swaps their
        # communities forever (get_community_clusters, also on FalkorDB).
        **_edge_calls('entity_edge_ops', lambda s: _relates(s['carol'], s['carol']), 'knows'),
        'entity_edge_ops.get_by_group_ids[with embeddings]': lambda o, d, s: o.get_by_group_ids(
            d, [g], 5, None, True
        ),
        'entity_edge_ops.get_between_nodes': lambda o, d, s: o.get_between_nodes(
            d, s['alice'].uuid, s['bob'].uuid, g
        ),
        'entity_edge_ops.get_by_node_uuid': lambda o, d, s: o.get_by_node_uuid(d, s['bob'].uuid, g),
        'entity_edge_ops.load_embeddings': lambda o, d, s: o.load_embeddings(d, s['knows'], g),
        'entity_edge_ops.load_embeddings_bulk': lambda o, d, s: o.load_embeddings_bulk(
            d, [s['knows']], g
        ),
        # the other four edge operation objects
        **_edge_calls(
            'episodic_edge_ops', lambda s: _mentions(s['episode_2'], s['carol']), 'mention'
        ),
        **_edge_calls('community_edge_ops', lambda s: _member(s['community'], s['bob']), 'member'),
        **_edge_calls(
            'has_episode_edge_ops', lambda s: _has_episode(s['saga'], s['episode_2']), 'has_episode'
        ),
        **_edge_calls(
            'next_episode_edge_ops', lambda s: _next(s['episode_2'], s['episode_1']), 'next'
        ),
        # graph_ops
        'graph_ops.add_nodes_and_edges_bulk': lambda o, d, s: _bulk(
            d,
            lambda tx: _add_bulk(o, d, tx, s),
        ),
        'graph_ops.update_entity_nodes_bulk': lambda o, d, s: _bulk(
            d,
            lambda tx: _update_nodes_bulk(o, d, tx, s),
        ),
        'graph_ops.update_entity_edges_bulk': lambda o, d, s: _bulk(
            d,
            lambda tx: _update_edges_bulk(o, d, tx, s),
        ),
        'graph_ops.get_group_ids_by_uuid': _all(
            lambda o, d, s: o.get_group_ids_by_uuid(d, 'Entity', s['alice'].uuid),
            lambda o, d, s: o.get_group_ids_by_uuid(d, 'Saga', s['saga'].uuid),
        ),
        'graph_ops.retrieve_episodes': _all(
            lambda o, d, s: o.retrieve_episodes(d, NOW, 3, [g], EpisodeType.message),
            lambda o, d, s: o.retrieve_episodes(d, NOW, 3, [g], None, 'saga'),
        ),
        'graph_ops.get_mentioned_nodes': lambda o, d, s: o.get_mentioned_nodes(d, [s['episode_1']]),
        'graph_ops.get_communities_by_nodes': lambda o, d, s: o.get_communities_by_nodes(
            d, [s['alice']]
        ),
        'graph_ops.clear_data': lambda o, d, s: o.clear_data(d, ['absent']),
        'graph_ops.get_community_clusters': lambda o, d, s: o.get_community_clusters(d, [g]),
        'graph_ops.remove_communities': lambda o, d, s: o.remove_communities(d, ['absent']),
        # Last, as they delete whole labels or change the indexes. The cluster
        # call after the deletes: on the filler it would read each of 2,000
        # clusters with its own query.
        'graph_ops.clear_data[all groups]': lambda o, d, s: o.clear_data(d, None),
        'graph_ops.remove_communities[all groups]': lambda o, d, s: o.remove_communities(d, None),
        'graph_ops.get_community_clusters[all groups]': lambda o, d, s: o.get_community_clusters(
            d, None
        ),
        'graph_ops.delete_all_indexes': lambda o, d, s: o.delete_all_indexes(d),
        'graph_ops.build_indices_and_constraints': lambda o, d, s: o.build_indices_and_constraints(
            d
        ),
    }


async def _add_bulk(o: Any, d: AGEDriver, tx: Any, s: dict[str, Any]) -> None:
    episode = _episode('bulk', NOW)
    node = await _entity_node_record(_new_entity(), None)  # type: ignore[arg-type]
    edge = await _entity_edge_record(_relates(s['carol'], s['carol']), None)  # type: ignore[arg-type]
    await o.add_nodes_and_edges_bulk(
        d, tx, [_episode_record(episode)], [_mentions(episode, s['carol'])], [node], [edge]
    )


async def _update_nodes_bulk(o: Any, d: AGEDriver, tx: Any, s: dict[str, Any]) -> None:
    nodes = [await _entity_node_record(n, None) for n in (s['alice'], _new_entity())]  # type: ignore[arg-type]
    await o.update_entity_nodes_bulk(d, tx, nodes)


async def _update_edges_bulk(o: Any, d: AGEDriver, tx: Any, s: dict[str, Any]) -> None:
    edge = await _entity_edge_record(s['knows'], None)  # type: ignore[arg-type]
    await o.update_entity_edges_bulk(d, tx, [edge])


# The parameters that graphiti sends with each reviewed text of the generic
# path. From graphiti-core 1.0 graphiti sends no text there: each 0.32 text is
# an operation method now.
_GENERIC_PARAMS: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {}
# The MCP get_status tool counts every vertex of the graph by design.
WHOLE_GRAPH_GENERIC = frozenset({'mcp_server.graphiti_mcp_server.get_status'})


def _all(*calls: Call) -> Call:
    async def call(o, d, s):
        for each in calls:
            await each(o, d, s)

    return call


def _episode(name: str, valid_at: datetime, uuid: str | None = None) -> EpisodicNode:
    fields: dict[str, Any] = {'uuid': uuid} if uuid else {}
    return EpisodicNode(
        name=name,
        group_id=GROUP,
        created_at=valid_at,
        valid_at=valid_at,
        source=EpisodeType.message,
        source_description='chat',
        content=f'{name} message',
        **fields,
    )


def _community(name: str, uuid: str | None = None) -> CommunityNode:
    fields: dict[str, Any] = {'uuid': uuid} if uuid else {}
    return CommunityNode(
        name=name,
        group_id=GROUP,
        created_at=NOW,
        summary='friends',
        name_embedding=axis(7),
        **fields,
    )


def _saga(name: str, uuid: str | None = None) -> SagaNode:
    fields: dict[str, Any] = {'uuid': uuid} if uuid else {}
    return SagaNode(name=name, group_id=GROUP, created_at=NOW, **fields)


def _relates(source: EntityNode, target: EntityNode, uuid: str | None = None) -> EntityEdge:
    fields: dict[str, Any] = {'uuid': uuid} if uuid else {}
    return EntityEdge(
        source_node_uuid=source.uuid,
        target_node_uuid=target.uuid,
        name='KNOWS',
        fact=f'{source.name} knows {target.name}',
        fact_embedding=axis(5),
        group_id=GROUP,
        created_at=NOW,
        valid_at=NOW - timedelta(days=1),
        episodes=[],
        **fields,
    )


def _mentions(episode: EpisodicNode, node: EntityNode, uuid: str | None = None) -> EpisodicEdge:
    fields: dict[str, Any] = {'uuid': uuid} if uuid else {}
    return EpisodicEdge(
        source_node_uuid=episode.uuid,
        target_node_uuid=node.uuid,
        group_id=GROUP,
        created_at=NOW,
        **fields,
    )


def _member(community: CommunityNode, node: EntityNode, uuid: str | None = None) -> CommunityEdge:
    fields: dict[str, Any] = {'uuid': uuid} if uuid else {}
    return CommunityEdge(
        source_node_uuid=community.uuid,
        target_node_uuid=node.uuid,
        group_id=GROUP,
        created_at=NOW,
        **fields,
    )


def _has_episode(saga: SagaNode, episode: EpisodicNode, uuid: str | None = None) -> HasEpisodeEdge:
    fields: dict[str, Any] = {'uuid': uuid} if uuid else {}
    return HasEpisodeEdge(
        source_node_uuid=saga.uuid,
        target_node_uuid=episode.uuid,
        group_id=GROUP,
        created_at=NOW,
        **fields,
    )


def _next(source: EpisodicNode, target: EpisodicNode, uuid: str | None = None) -> NextEpisodeEdge:
    fields: dict[str, Any] = {'uuid': uuid} if uuid else {}
    return NextEpisodeEdge(
        source_node_uuid=source.uuid,
        target_node_uuid=target.uuid,
        group_id=GROUP,
        created_at=NOW,
        **fields,
    )


async def _seed(driver: AGEDriver) -> dict[str, Any]:
    """A small group graph through the operation objects, and filler on every label."""
    people = {}
    for index, name in enumerate(('Alice', 'Bob', 'Carol')):
        node = EntityNode(
            name=name,
            group_id=GROUP,
            labels=['Person'],
            created_at=NOW,
            summary=f'{name} likes graphs',
            attributes={'age': 30 + index},
        )
        node.name_embedding = axis(index)
        await driver.entity_node_ops.save(driver, node)
        people[name.lower()] = node
    episode_1 = _episode('one', NOW - timedelta(days=2))
    episode_2 = _episode('two', NOW - timedelta(days=1))
    community = _community('friends')
    saga = _saga('saga')
    await driver.episode_node_ops.save_bulk(driver, [episode_1, episode_2])
    await driver.community_node_ops.save(driver, community)
    await driver.saga_node_ops.save(driver, saga)
    knows = _relates(people['alice'], people['bob'])
    likes = _relates(people['bob'], people['carol'])
    mention = _mentions(episode_1, people['alice'])
    member = _member(community, people['alice'])
    has_episode = _has_episode(saga, episode_1)
    following = _next(episode_1, episode_2)
    await driver.entity_edge_ops.save_bulk(driver, [knows, likes])
    await driver.episodic_edge_ops.save(driver, mention)
    await driver.community_edge_ops.save(driver, member)
    await driver.has_episode_edge_ops.save(driver, has_episode)
    await driver.next_episode_edge_ops.save(driver, following)

    # Each filler edge is created with its two ends, in one statement for each
    # edge label: a MATCH of the ends by a computed uuid reads the label once
    # for each row (no index serves an expression of the row).
    vector = f'[x IN range(1, {EMBEDDING_DIM}) | CASE WHEN x = 1 + i % 50 THEN 1.0 ELSE 0.0 END]'
    at = "'2020-01-01T00:00:00+00:00'"
    common = f", name: 'f' + toString(i), created_at: {at}"
    vertex = {
        'Entity': f"{common}, summary: '', labels: ['Filler'], name_embedding: {vector}",
        'Episodic': (
            f"{common}, content: 'filler', source: 'message', source_description: 'filler', "
            f'valid_at: {at}, entity_edges: []'
        ),
        'Community': f"{common}, summary: '', name_embedding: {vector}",
        'Saga': f"{common}, summary: ''",
    }
    edge_extra = {'RELATES_TO': f", name: 'FILLS', fact: 'filler', fact_embedding: {vector}"}
    for label, source, target in (
        ('RELATES_TO', 'Entity', 'Entity'),
        ('MENTIONS', 'Episodic', 'Entity'),
        ('HAS_MEMBER', 'Community', 'Entity'),
        ('HAS_EPISODE', 'Saga', 'Episodic'),
        ('NEXT_EPISODE', 'Episodic', 'Episodic'),
    ):
        end_ = "{uuid: '%s-%s-' + toString(i), group_id: $group%s}"
        edge = f"{{uuid: '{label}-' + toString(i), group_id: $group{edge_extra.get(label, '')}}}"
        await driver._write(
            [
                (
                    f"""
                    UNWIND range(1, $count) AS i
                    CREATE (:{source} {end_ % (label, 's', vertex[source])})
                           -[:{label} {edge}]->
                           (:{target} {end_ % (label, 't', vertex[target])})
                    """,
                    {'count': FILLER, 'group': 'filler'},
                )
            ]
        )
    # 🚨 The plans must use the statistics of this ANALYZE. The pool sessions
    # report their inserts after it, so autovacuum would analyze the labels again
    # during the workload, and one more row can change a plan.
    with connect() as conn:
        for label in LABEL_TABLES:
            table = sql.Identifier(driver.graph, label)
            conn.execute(sql.SQL('ALTER TABLE {} SET (autovacuum_enabled = off)').format(table))
            conn.execute(sql.SQL('ANALYZE {}').format(table))
    return {
        **people,
        'episode_1': episode_1,
        'episode_2': episode_2,
        'community': community,
        'saga': saga,
        'knows': knows,
        'mention': mention,
        'member': member,
        'has_episode': has_episode,
        'next': following,
    }


def _public_methods(base: type) -> set[str]:
    return {
        name
        for name, member in inspect.getmembers(base, inspect.isfunction)
        if not name.startswith('_')
    }


def _operation_bases() -> dict[str, type]:
    """{property: graphiti base class} for the 11 abstract properties of GraphDriver."""
    driver = AGEDriver()
    bases = {}
    for prop in GraphDriver.__abstractmethods__:
        if not isinstance(getattr(GraphDriver, prop), property):
            continue
        ops_type = type(getattr(driver, prop))
        bases[prop] = next(b for b in ops_type.__mro__ if b.__module__.startswith('graphiti_core'))
    return bases


def _plan(statement: str, args: Any) -> str:
    with connect() as conn:
        for knob in ('enable_seqscan', 'enable_hashjoin', 'enable_mergejoin'):
            conn.execute(f'SET {knob} = off')
        explain = cast(LiteralString, 'EXPLAIN ' + statement)
        return '\n'.join(row[0] for row in conn.execute(explain, args).fetchall())


_SCAN = re.compile(
    r'(?P<kind>Seq Scan|Index Scan|Index Only Scan|Bitmap Heap Scan)'
    r'(?: Backward)?(?: using \S+)? on (?:\S+\.)?"?(?P<table>[A-Za-z_]+)"?'
)


def _unindexed_label_scans(plan: str) -> list[str]:
    """Scans of a label table that no index condition drives."""
    lines = plan.splitlines()
    problems = []
    for index, line in enumerate(lines):
        match = _SCAN.search(line)
        if not match or match.group('table') not in LABEL_TABLES:
            continue
        details = []
        for follower in lines[index + 1 :]:
            if '->' in follower or _SCAN.search(follower):
                break
            details.append(follower)
        driven = any(
            marker in detail
            for detail in details
            for marker in ('Index Cond:', 'Recheck Cond:', 'Order By:')
        )
        if match.group('kind') == 'Seq Scan' or not driven:
            problems.append(line.strip())
    return problems


def _default_label_rows(graph: str) -> int:
    counts = sql.SQL(' + ').join(
        sql.SQL('(SELECT count(*) FROM ONLY {})').format(sql.Identifier(graph, table))
        for table in DEFAULT_LABEL_TABLES
    )
    with connect() as conn:
        rows = conn.execute(sql.SQL('SELECT {}').format(counts)).fetchall()
    return rows[0][0]


def test_the_workload_calls_every_operation_method():
    """🚨 A new method of graphiti's operation objects fails here until the
    workload calls it."""
    calls = {name.split('[')[0] for name in _workload()}
    expected = {
        f'{prop}.{method}'
        for prop, base in _operation_bases().items()
        for method in _public_methods(base)
    }
    assert calls == expected
    assert tuple(_workload())[-len(UNPLANNED) :] == UNPLANNED


async def test_every_statement_reads_its_labels_through_an_index(driver):
    group_driver = driver.clone(GROUP)
    seed = await _seed(group_driver)
    recorded: list[tuple[str, Any]] = []
    driver._store.statement_hooks.append(
        lambda statement, args, kind: recorded.append((statement, args)) if kind == 'own' else None
    )

    silent = []
    problems = []
    for name, call in _workload().items():
        recorded.clear()
        await call(getattr(group_driver, name.split('.')[0]), group_driver, seed)
        if not recorded:
            silent.append(name)
        if name in UNPLANNED:
            continue
        for statement, args in recorded:
            plan = _plan(statement, args)
            if 'Disabled: true' in plan or _unindexed_label_scans(plan):
                problems.append(f'[{name}]\n{statement}\n{plan}')
    assert silent == [], f'sent no statement: {silent}'
    assert _default_label_rows(group_driver.graph) == 0
    assert not problems, '\n\n'.join(problems)


def test_the_generic_workload_covers_every_reviewed_query():
    """🚨 A new reviewed text fails here until the generic workload runs it."""
    assert set(_GENERIC_PARAMS).isdisjoint(WHOLE_GRAPH_GENERIC)
    assert set(_GENERIC_PARAMS) | WHOLE_GRAPH_GENERIC == set(REVIEWED_QUERIES)


async def test_every_reviewed_graphiti_query_reads_its_labels_through_an_index(driver):
    if not _GENERIC_PARAMS:
        pytest.skip('graphiti-core sends no reviewed text that reads a label')
    group_driver = driver.clone(GROUP)
    seed = await _seed(group_driver)
    recorded: list[tuple[str, Any]] = []
    driver._store.statement_hooks.append(
        lambda statement, args, kind: (
            recorded.append((statement, args)) if kind == 'generic' else None
        )
    )

    problems = []
    for name, params in _GENERIC_PARAMS.items():
        recorded.clear()
        await group_driver.execute_query(REVIEWED_QUERIES[name], **params(seed))
        assert len(recorded) == 1, name
        statement, args = recorded[0]
        plan = _plan(statement, args)
        if 'Disabled: true' in plan or _unindexed_label_scans(plan):
            problems.append(f'[{name}]\n{statement}\n{plan}')
    assert not problems, '\n\n'.join(problems)
