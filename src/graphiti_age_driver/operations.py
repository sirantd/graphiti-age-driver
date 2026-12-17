"""graphiti's node, edge and graph-maintenance operations on AGE.

graphiti-core 1.0 reaches the store through eleven operation objects, which are
properties of the driver (``entity_node_ops`` ... ``graph_ops``). Each class here
overrides every public method of its graphiti base class, abstract or concrete,
because each concrete base method sends FalkorDB or Neo4j Cypher
(``tests/test_surface.py``). The semantics are those of graphiti-core 1.0's
FalkorDB operations: the same rows, the same group scope, the same errors. The
queries are new, for the rules of AGE 1.8.0 (homelab#332, Stage A):

* A lookup by a list of values is ``UNWIND $values AS v ... WHERE n.p = v``.
  ``WHERE n.p IN $values`` compiles to ``agtype_in_operator``, which no index
  serves. ``IN`` stays only as a filter after an index-backed step.
* A lookup uses ``WHERE``, never a pattern map: ``{uuid: $x}`` compiles to
  ``properties @> {...}``, which no btree index serves.
* A vertex write uses no ``MERGE``, for the same reason: it creates the absent
  uuids, then updates every vertex through the unique ``uuid`` index, in one
  transaction.
* ``[e:A|B]`` is a syntax error on AGE. A write or a delete over several edge
  labels is one statement for each label.
* An undirected pattern plans as an ``OR`` join over all vertices. Each
  undirected read here is two directed reads.
* A null in ``SET n = map`` is STORED as a null (measured on 2026-11-09). So
  null values never leave Python: an absent key is what FalkorDB stores for a
  null.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Awaitable, Callable, Iterable
from datetime import datetime
from typing import Any, TypeVar

from graphiti_core.driver.operations.community_edge_ops import CommunityEdgeOperations
from graphiti_core.driver.operations.community_node_ops import CommunityNodeOperations
from graphiti_core.driver.operations.entity_edge_ops import EntityEdgeOperations
from graphiti_core.driver.operations.entity_node_ops import (
    EntityNodeOperations,
    validate_attribute_lookup,
)
from graphiti_core.driver.operations.episode_node_ops import (
    EpisodeNodeOperations,
    serialize_episode_metadata,
)
from graphiti_core.driver.operations.episodic_edge_ops import EpisodicEdgeOperations
from graphiti_core.driver.operations.graph_ops import GraphMaintenanceOperations
from graphiti_core.driver.operations.graph_utils import Neighbor, label_propagation
from graphiti_core.driver.operations.has_episode_edge_ops import HasEpisodeEdgeOperations
from graphiti_core.driver.operations.next_episode_edge_ops import NextEpisodeEdgeOperations
from graphiti_core.driver.operations.saga_node_ops import SagaNodeOperations
from graphiti_core.edges import EntityEdge, entity_edge_attributes_without_endpoint_keys
from graphiti_core.errors import EdgeNotFoundError, NodeNotFoundError
from graphiti_core.helpers import graph_safe_attribute_values
from graphiti_core.nodes import (
    NODE_DEDUP_CANDIDATE_LIMIT,
    CommunityNode,
    EntityNode,
    EpisodicNode,
    SagaNode,
)

from . import records
from .driver import AGEDriver, AGEDriverSession, _DriverTransaction
from .schema import (
    COMMUNITY,
    ENTITY,
    EPISODIC,
    HAS_EPISODE,
    HAS_MEMBER,
    LABELS_PROPERTY,
    MENTIONS,
    NEXT_EPISODE,
    RELATES_TO,
    SAGA,
    VERTEX_LABELS,
)

T = TypeVar('T')

# The delete of one entity, episode or community node matches these three
# labels, as on FalkorDB. A saga has its own delete.
_NODE_LABELS = (ENTITY, EPISODIC, COMMUNITY)
# The delete of one entity, episodic or community edge, and their delete by
# uuids, match these three labels, as on FalkorDB.
_EDGE_DELETE_LABELS = (MENTIONS, RELATES_TO, HAS_MEMBER)

# The ends of each edge label: (source label, target labels).
_ENDS = {
    RELATES_TO: (ENTITY, (ENTITY,)),
    MENTIONS: (EPISODIC, (ENTITY,)),
    # A community holds entities and, in graphiti's model, other communities.
    HAS_MEMBER: (COMMUNITY, (ENTITY, COMMUNITY)),
    HAS_EPISODE: (SAGA, (EPISODIC,)),
    NEXT_EPISODE: (EPISODIC, (EPISODIC,)),
}

_EDGE_RECORD = {
    RELATES_TO: records.entity_edge,
    MENTIONS: records.episodic_edge,
    HAS_MEMBER: records.community_edge,
    HAS_EPISODE: records.has_episode_edge,
    NEXT_EPISODE: records.next_episode_edge,
}


def _age(driver: Any) -> AGEDriver:
    if not isinstance(driver, AGEDriver):
        raise TypeError(f'the AGE operations need an AGEDriver, not {type(driver).__name__}')
    return driver


def _session(tx: Any) -> AGEDriverSession | None:
    """The session of a transaction: from ``execute_write`` (the session itself)
    or from ``AGEDriver.transaction()``. A transaction of another driver fails:
    its statements would run outside it."""
    if tx is None or isinstance(tx, AGEDriverSession):
        return tx
    if isinstance(tx, _DriverTransaction):
        return tx._session
    raise TypeError(f'the AGE operations need an AGE transaction, not {type(tx).__name__}')


def _without_nulls(values: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in values.items() if value is not None}


def _unique(items: Iterable[Any], key) -> list[Any]:
    seen: dict[Any, Any] = {}
    for item in items:
        seen.setdefault(key(item), item)
    return list(seen.values())


# ----------------------------------------------------------------------
# Property maps, as graphiti's FalkorDB queries write them
# ----------------------------------------------------------------------


def _entity_props(data: dict[str, Any]) -> dict[str, Any]:
    """An entity as ``SET n = $entity_data`` stores it, with the extra labels in
    the ``labels`` property instead of as labels."""
    labels = [label for label in data.get('labels') or [] if label != ENTITY]
    props = {key: value for key, value in data.items() if key != 'labels'}
    props[LABELS_PROPERTY] = list(dict.fromkeys(labels))
    return _without_nulls(props)


def _entity_data(node: EntityNode | dict[str, Any]) -> dict[str, Any]:
    """graphiti's entity record. A nested attribute value is a JSON string
    (graphiti-core 1.0, ``graph_safe_attribute_values``)."""
    if isinstance(node, dict):
        return node
    data: dict[str, Any] = {
        'uuid': node.uuid,
        'name': node.name,
        'name_embedding': node.name_embedding,
        'group_id': node.group_id,
        'summary': node.summary,
        'created_at': node.created_at,
    }
    for key, value in graph_safe_attribute_values(node.attributes or {}).items():
        data.setdefault(key, value)
    data['labels'] = list(node.labels)
    return data


_EPISODE_FIELDS = (
    'uuid',
    'name',
    'group_id',
    'source_description',
    'source',
    'content',
    'entity_edges',
    'created_at',
    'valid_at',
    'episode_metadata',
)


def _episode_props(node: EpisodicNode | dict[str, Any]) -> dict[str, Any]:
    data = node if isinstance(node, dict) else node.model_dump()
    props = {field: data.get(field) for field in _EPISODE_FIELDS}
    source = props['source']
    props['source'] = getattr(source, 'value', source)
    # graphiti-core 1.0 stores the metadata as a JSON string. A string is
    # already serialized.
    metadata = props['episode_metadata']
    if not isinstance(metadata, str):
        props['episode_metadata'] = serialize_episode_metadata(metadata)
    return _without_nulls(props)


def _community_props(node: CommunityNode | dict[str, Any]) -> dict[str, Any]:
    data = node if isinstance(node, dict) else node.model_dump()
    fields = ('uuid', 'name', 'group_id', 'summary', 'created_at', 'name_embedding')
    return _without_nulls({field: data.get(field) for field in fields})


def _saga_props(node: SagaNode | dict[str, Any]) -> dict[str, Any]:
    data = node if isinstance(node, dict) else node.model_dump()
    fields = (
        'uuid',
        'name',
        'group_id',
        'created_at',
        'summary',
        'first_episode_uuid',
        'last_episode_uuid',
        'last_summarized_at',
        'last_summarized_episode_valid_at',
    )
    return _without_nulls({field: data.get(field) for field in fields})


_ENTITY_EDGE_FIELDS = (
    'uuid',
    'name',
    'group_id',
    'fact',
    'fact_embedding',
    'episodes',
    'created_at',
    'expired_at',
    'valid_at',
    'invalid_at',
    'reference_time',
)


def _entity_edge_row(edge: EntityEdge | dict[str, Any]) -> dict[str, Any]:
    """An entity edge as graphiti writes it. From an object, the attributes are
    graph-safe and lose the endpoint keys, as in graphiti-core 1.0. A dict is
    graphiti's bulk record, which has them so already."""
    if isinstance(edge, dict):
        data = edge
        extra = {
            key: value
            for key, value in data.items()
            if key not in _ENTITY_EDGE_FIELDS
            and key not in ('source_node_uuid', 'target_node_uuid', 'attributes')
        }
    else:
        data = edge.model_dump()
        extra = entity_edge_attributes_without_endpoint_keys(edge)
    props = {field: data.get(field) for field in _ENTITY_EDGE_FIELDS}
    for key, value in extra.items():
        props.setdefault(key, value)
    return {
        'uuid': data['uuid'],
        'source': data['source_node_uuid'],
        'target': data['target_node_uuid'],
        'props': _without_nulls(props),
    }


def _plain_edge_row(edge: Any) -> dict[str, Any]:
    data = edge if isinstance(edge, dict) else edge.model_dump()
    return {
        'uuid': data['uuid'],
        'source': data['source_node_uuid'],
        'target': data['target_node_uuid'],
        'props': _without_nulls(
            {
                'uuid': data['uuid'],
                'group_id': data.get('group_id'),
                'created_at': data.get('created_at'),
            }
        ),
    }


# ----------------------------------------------------------------------
# Vertex and edge primitives
# ----------------------------------------------------------------------


def _sorted_rows(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Deduplicate by uuid (the last row wins, as two SETs in sequence would)
    and sort. A repeated uuid in one create fails the statement, and two writers
    that take the index locks in different orders can deadlock."""
    by_uuid: dict[str, dict[str, Any]] = {}
    for row in rows:
        by_uuid[row['uuid']] = row
    return [by_uuid[uuid] for uuid in sorted(by_uuid)]


async def upsert_vertices(
    driver: AGEDriver,
    label: str,
    props_list: list[dict[str, Any]],
    tx: AGEDriverSession | None = None,
    create_absent: bool = True,
) -> None:
    """Create the absent uuids, then replace the properties of each vertex.

    With ``create_absent=False`` an absent uuid is not created, so only the
    vertices that exist change: graphiti's ``update_entity_nodes_bulk``.

    ``SET n = props`` replaces the map, as graphiti's ``SET n = $data`` does on
    FalkorDB. For an entity the extra labels accumulate, as FalkorDB labels do:
    ``SET n:Label`` never removes a label.
    """
    for props in props_list:
        driver.check_embedding(props.get('name_embedding'), f'{label} {props["uuid"]}')
    rows = _sorted_rows({'uuid': props['uuid'], 'props': props} for props in props_list)
    if not rows:
        return
    create = f"""
        UNWIND $uuids AS wanted
        OPTIONAL MATCH (n:{label}) WHERE n.uuid = wanted
        WITH wanted, n WHERE n IS NULL
        CREATE (:{label} {{uuid: wanted}})
    """
    if label == ENTITY:
        update = f"""
            UNWIND $rows AS row
            MATCH (n:{ENTITY}) WHERE n.uuid = row.uuid
            WITH n, row.props AS props,
                 [kept IN coalesce(n.{LABELS_PROPERTY}, [])
                  WHERE NOT kept IN row.props.{LABELS_PROPERTY}] AS kept_labels
            SET n = props
            SET n.{LABELS_PROPERTY} = props.{LABELS_PROPERTY} + kept_labels
        """
    else:
        update = f"""
            UNWIND $rows AS row
            MATCH (n:{label}) WHERE n.uuid = row.uuid
            WITH n, row.props AS props
            SET n = props
        """
    statements: list[tuple[str, dict[str, Any] | None]] = []
    if create_absent:
        statements.append((create, {'uuids': [row['uuid'] for row in rows]}))
    statements.append((update, {'rows': rows}))
    await driver._write(statements, tx=tx)


async def upsert_edges(
    driver: AGEDriver,
    label: str,
    rows: list[dict[str, Any]],
    tx: AGEDriverSession | None = None,
    create_absent: bool = True,
) -> None:
    """Create each absent edge between its two ends, then replace its properties.

    With ``create_absent=False`` an absent edge is not created, so only the
    edges that exist change: graphiti's ``update_entity_edges_bulk``.

    As graphiti's ``MERGE (s)-[e:L {uuid}]->(t)`` on FalkorDB: an edge whose end
    is absent is not written. The edge uuid is unique for each label, so a uuid
    that exists between two other ends fails visibly. graphiti gives such an
    edge a new uuid itself (``add_triplet``).
    """
    for row in rows:
        driver.check_embedding(row['props'].get('fact_embedding'), f'{label} {row["uuid"]}')
    rows = _sorted_rows(rows)
    if not rows:
        return
    source_label, target_labels = _ENDS[label]
    statements: list[tuple[str, dict[str, Any] | None]] = []
    for target_label in target_labels:
        if create_absent:
            statements.append(
                (
                    f"""
                    UNWIND $rows AS row
                    MATCH (s:{source_label}) WHERE s.uuid = row.source
                    MATCH (t:{target_label}) WHERE t.uuid = row.target
                    OPTIONAL MATCH (s)-[e:{label}]->(t) WHERE e.uuid = row.uuid
                    WITH s, t, row, e WHERE e IS NULL
                    CREATE (s)-[:{label} {{uuid: row.uuid}}]->(t)
                    """,
                    {'rows': rows},
                )
            )
        statements.append(
            (
                f"""
                UNWIND $rows AS row
                MATCH (s:{source_label})-[e:{label}]->(t:{target_label})
                WHERE e.uuid = row.uuid AND s.uuid = row.source AND t.uuid = row.target
                WITH e, row.props AS props
                SET e = props
                """,
                {'rows': rows},
            )
        )
    await driver._write(statements, tx=tx)


def _group_match(alias: str, group_ids: list[str]) -> tuple[str, dict[str, Any]]:
    """``MATCH {pattern} WHERE <alias>.group_id ...`` for one or more groups.

    graphiti pages one group at a time. For one group the condition is a plain
    equality, so the (group_id, uuid) index serves the condition and the uuid
    order together. More groups need an ``UNWIND``.
    """
    unique = list(dict.fromkeys(group_ids))
    if len(unique) == 1:
        return f'MATCH {{pattern}} WHERE {alias}.group_id = $group_id', {'group_id': unique[0]}
    return (
        f'UNWIND $group_ids AS wanted MATCH {{pattern}} WHERE {alias}.group_id = wanted',
        {'group_ids': unique},
    )


async def vertices_by_uuids(
    driver: AGEDriver, label: str, uuids: list[str], group_id: str
) -> list[dict[str, Any]]:
    if not uuids:
        return []
    rows = await driver._read(
        f"""
        UNWIND $uuids AS wanted
        MATCH (n:{label}) WHERE n.uuid = wanted AND n.group_id = $group_id
        RETURN properties(n) AS props
        """,
        {'uuids': list(dict.fromkeys(uuids)), 'group_id': group_id},
    )
    return [row['props'] for row in rows]


async def vertices_by_group_ids(
    driver: AGEDriver,
    label: str,
    group_ids: list[str],
    limit: int | None,
    uuid_cursor: str | None,
) -> list[dict[str, Any]]:
    """Return the vertices of the groups, newest uuid first, as graphiti pages them."""
    if not group_ids:
        return []
    cursor = 'AND n.uuid < $uuid' if uuid_cursor else ''
    limit_clause = 'LIMIT $limit' if limit is not None else ''
    match, params = _group_match('n', group_ids)
    rows = await driver._read(
        f"""
        {match.format(pattern=f'(n:{label})')} {cursor}
        RETURN properties(n) AS props
        ORDER BY n.uuid DESC
        {limit_clause}
        """,
        {**params, 'uuid': uuid_cursor, 'limit': limit},
    )
    return [row['props'] for row in rows]


async def delete_vertices(
    driver: AGEDriver,
    labels: Iterable[str],
    uuids: list[str],
    group_id: str,
    tx: AGEDriverSession | None = None,
) -> None:
    if not uuids:
        return
    await driver._write(
        [
            (
                f"""
                UNWIND $uuids AS wanted
                MATCH (n:{label}) WHERE n.uuid = wanted AND n.group_id = $group_id
                DETACH DELETE n
                """,
                {'uuids': sorted(set(uuids)), 'group_id': group_id},
            )
            for label in labels
        ],
        tx=tx,
    )


async def delete_group_vertices(
    driver: AGEDriver,
    labels: Iterable[str],
    group_id: str,
    tx: AGEDriverSession | None = None,
) -> None:
    await driver._write(
        [
            (
                f"""
                MATCH (n:{label}) WHERE n.group_id = $group_id
                DETACH DELETE n
                """,
                {'group_id': group_id},
            )
            for label in labels
        ],
        tx=tx,
    )


def _edge_match(label: str, target_label: str | None = None) -> str:
    source_label, target_labels = _ENDS[label]
    target = target_label or (target_labels[0] if len(target_labels) == 1 else '')
    return f'(n:{source_label})-[e:{label}]->(m{":" + target if target else ""})'


async def edges_by_uuids(
    driver: AGEDriver, label: str, uuids: list[str], group_id: str
) -> list[Any]:
    if not uuids:
        return []
    rows = await driver._read(
        f"""
        UNWIND $uuids AS wanted
        MATCH {_edge_match(label)} WHERE e.uuid = wanted AND e.group_id = $group_id
        RETURN properties(e) AS props, n.uuid AS source, m.uuid AS target
        """,
        {'uuids': list(dict.fromkeys(uuids)), 'group_id': group_id},
    )
    return [_EDGE_RECORD[label](row['props'], row['source'], row['target']) for row in rows]


async def edges_by_group_ids(
    driver: AGEDriver,
    label: str,
    group_ids: list[str],
    limit: int | None,
    uuid_cursor: str | None,
    with_embeddings: bool = False,
) -> list[Any]:
    if not group_ids:
        return []
    cursor = 'AND e.uuid < $uuid' if uuid_cursor else ''
    limit_clause = 'LIMIT $limit' if limit is not None else ''
    match, params = _group_match('e', group_ids)
    rows = await driver._read(
        f"""
        {match.format(pattern=_edge_match(label))} {cursor}
        RETURN properties(e) AS props, n.uuid AS source, m.uuid AS target
        ORDER BY e.uuid DESC
        {limit_clause}
        """,
        {**params, 'uuid': uuid_cursor, 'limit': limit},
    )
    if label == RELATES_TO:
        return [
            records.entity_edge(row['props'], row['source'], row['target'], with_embeddings)
            for row in rows
        ]
    return [_EDGE_RECORD[label](row['props'], row['source'], row['target']) for row in rows]


async def delete_edges(
    driver: AGEDriver,
    labels: Iterable[str],
    uuids: list[str],
    group_id: str,
    tx: AGEDriverSession | None = None,
) -> None:
    if not uuids:
        return
    await driver._write(
        [
            (
                f"""
                UNWIND $uuids AS wanted
                MATCH ()-[e:{label}]->() WHERE e.uuid = wanted AND e.group_id = $group_id
                DELETE e
                """,
                {'uuids': sorted(set(uuids)), 'group_id': group_id},
            )
            for label in labels
        ],
        tx=tx,
    )


async def delete_group_edges(
    driver: AGEDriver, label: str, group_id: str, tx: AGEDriverSession | None = None
) -> None:
    await driver._write(
        [
            (
                f"""
                MATCH ()-[e:{label}]->() WHERE e.group_id = $group_id
                DELETE e
                """,
                {'group_id': group_id},
            )
        ],
        tx=tx,
    )


async def load_embeddings(
    driver: AGEDriver,
    label: str,
    prop_name: str,
    uuids: list[str],
    group_id: str | None = None,
) -> dict[str, list[float]]:
    """``{uuid: embedding}``. A uuid without an embedding is absent."""
    if not uuids:
        return {}
    group_filter = 'AND x.group_id = $group_id' if group_id is not None else ''
    if label == RELATES_TO:
        match = f'MATCH ()-[x:{RELATES_TO}]->() WHERE x.uuid = wanted {group_filter}'
    else:
        match = f'MATCH (x:{label}) WHERE x.uuid = wanted {group_filter}'
    rows = await driver._read(
        f"""
        UNWIND $uuids AS wanted
        {match}
        RETURN x.uuid AS uuid, x.{prop_name} AS embedding
        """,
        {'uuids': list(dict.fromkeys(uuids)), 'group_id': group_id},
    )
    return {row['uuid']: row['embedding'] for row in rows if row['embedding'] is not None}


async def by_group_graphs(
    executor: Any,
    group_ids: list[str],
    limit: int | None,
    read: Callable[[AGEDriver, list[str]], Awaitable[list[T]]],
) -> list[T]:
    """Read each group in its own graph, as graphiti-core 1.0 does on FalkorDB.

    One group reads the group's clone. More groups are merged, newest uuid
    first, and cut at ``limit``.
    """
    age = _age(executor)
    groups = list(dict.fromkeys(group_ids))
    if not groups:
        return []
    if len(groups) == 1:
        return await read(age.clone(groups[0]), groups)
    items: list[T] = []
    for group_id in groups:
        items.extend(await read(age.clone(group_id), [group_id]))
    items.sort(key=lambda item: item.uuid, reverse=True)  # type: ignore[attr-defined]
    return items[:limit] if limit is not None else items


# ----------------------------------------------------------------------
# Nodes
# ----------------------------------------------------------------------


class _VertexOperations:
    """The methods that the four node operation classes share."""

    label: str
    delete_labels: tuple[str, ...]
    to_props: Callable[[Any], dict[str, Any]]
    from_props: Callable[[dict[str, Any]], Any]

    async def save(self, executor: Any, node: Any, tx: Any = None) -> None:
        await upsert_vertices(_age(executor), self.label, [self.to_props(node)], tx=_session(tx))

    async def save_bulk(self, executor: Any, nodes: list[Any], tx: Any = None) -> None:
        props = [self.to_props(node) for node in nodes]
        await upsert_vertices(_age(executor), self.label, props, tx=_session(tx))

    async def delete(self, executor: Any, node: Any, tx: Any = None) -> None:
        await delete_vertices(
            _age(executor), self.delete_labels, [node.uuid], node.group_id, _session(tx)
        )

    async def delete_by_group_id(
        self, executor: Any, group_id: str, tx: Any = None, batch_size: int = 100
    ) -> None:
        await delete_group_vertices(_age(executor), (self.label,), group_id, _session(tx))

    async def delete_by_uuids(
        self,
        executor: Any,
        uuids: list[str],
        group_id: str,
        tx: Any = None,
        batch_size: int = 100,
    ) -> None:
        await delete_vertices(_age(executor), (self.label,), uuids, group_id, _session(tx))

    async def get_by_uuid(self, executor: Any, uuid: str, group_id: str) -> Any:
        props = await vertices_by_uuids(_age(executor), self.label, [uuid], group_id)
        if not props:
            raise NodeNotFoundError(uuid)
        return self.from_props(props[0])

    async def get_by_uuids(self, executor: Any, uuids: list[str], group_id: str) -> list[Any]:
        props = await vertices_by_uuids(_age(executor), self.label, uuids, group_id)
        return [self.from_props(p) for p in props]

    async def get_by_group_ids(
        self,
        executor: Any,
        group_ids: list[str],
        limit: int | None = None,
        uuid_cursor: str | None = None,
    ) -> list[Any]:
        async def read(age: AGEDriver, groups: list[str]) -> list[Any]:
            props = await vertices_by_group_ids(age, self.label, groups, limit, uuid_cursor)
            return [self.from_props(p) for p in props]

        return await by_group_graphs(executor, group_ids, limit, read)


class AGEEntityNodeOperations(_VertexOperations, EntityNodeOperations):
    label = ENTITY
    delete_labels = _NODE_LABELS

    @staticmethod
    def to_props(node: Any) -> dict[str, Any]:
        return _entity_props(_entity_data(node))

    from_props = staticmethod(records.entity_node)

    async def get_by_group_ids(  # type: ignore[override]
        self,
        executor: Any,
        group_ids: list[str],
        limit: int | None = None,
        uuid_cursor: str | None = None,
        with_embeddings: bool = False,
    ) -> list[EntityNode]:
        async def read(age: AGEDriver, groups: list[str]) -> list[EntityNode]:
            props = await vertices_by_group_ids(age, ENTITY, groups, limit, uuid_cursor)
            return [records.entity_node(p, with_embeddings) for p in props]

        return await by_group_graphs(executor, group_ids, limit, read)

    async def get_by_names(
        self, executor: Any, names: list[str], group_ids: list[str]
    ) -> list[EntityNode]:
        unique_names = sorted({name for name in names if name})
        unique_group_ids = sorted({group_id for group_id in group_ids if group_id})
        if not unique_names or not unique_group_ids:
            return []
        rows = await _age(executor)._read(
            f"""
            UNWIND $names AS wanted
            MATCH (n:{ENTITY}) WHERE n.name = wanted AND n.group_id IN $group_ids
            RETURN properties(n) AS props
            """,
            {'names': unique_names, 'group_ids': unique_group_ids},
        )
        return [records.entity_node(row['props']) for row in rows]

    async def get_by_attribute_values(
        self,
        executor: Any,
        group_id: str,
        attributes: dict[str, Any],
        labels: list[str] | None = None,
        limit: int = NODE_DEDUP_CANDIDATE_LIMIT,
    ) -> list[EntityNode]:
        """The entities of a group whose attributes equal all of ``attributes``
        and that have all of ``labels``, at most ``limit``.

        The group lookup is the index-backed step. The attribute and label tests
        filter after it and before the limit.
        """
        if not attributes:
            return []
        validate_attribute_lookup(attributes, labels)
        wanted_labels = [label for label in labels or [] if label != ENTITY]
        rows = await _age(executor)._read(
            f"""
            MATCH (n:{ENTITY}) WHERE n.group_id = $group_id
            WITH n, properties(n) AS props
            WHERE all(key IN keys($attributes) WHERE props[key] = $attributes[key])
              AND all(label IN $labels WHERE label IN coalesce(props.{LABELS_PROPERTY}, []))
            RETURN props
            LIMIT $limit
            """,
            {
                'group_id': group_id,
                'attributes': attributes,
                'labels': wanted_labels,
                'limit': limit,
            },
        )
        return [records.entity_node(row['props']) for row in rows]

    async def load_embeddings(self, executor: Any, node: EntityNode, group_id: str) -> None:
        embeddings = await load_embeddings(
            _age(executor), ENTITY, 'name_embedding', [node.uuid], group_id
        )
        if node.uuid not in embeddings:
            raise NodeNotFoundError(node.uuid)
        node.name_embedding = embeddings[node.uuid]

    async def load_embeddings_bulk(
        self, executor: Any, nodes: list[EntityNode], group_id: str
    ) -> None:
        uuids = [node.uuid for node in nodes]
        embeddings = await load_embeddings(
            _age(executor), ENTITY, 'name_embedding', uuids, group_id
        )
        for node in nodes:
            if node.uuid in embeddings:
                node.name_embedding = embeddings[node.uuid]

    async def get_episode_mention_count(self, executor: Any, node_uuid: str, group_id: str) -> int:
        rows = await _age(executor)._read(
            f"""
            MATCH (n:{ENTITY}) WHERE n.uuid = $uuid AND n.group_id = $group_id
            MATCH (e:{EPISODIC})-[:{MENTIONS}]->(n) WHERE e.group_id = $group_id
            RETURN count(*) AS episode_count
            """,
            {'uuid': node_uuid, 'group_id': group_id},
        )
        return rows[0]['episode_count'] if rows else 0


class AGEEpisodeNodeOperations(_VertexOperations, EpisodeNodeOperations):
    label = EPISODIC
    delete_labels = _NODE_LABELS
    to_props = staticmethod(_episode_props)
    from_props = staticmethod(records.episodic_node)

    async def get_by_entity_node_uuid(
        self, executor: Any, entity_node_uuid: str, group_id: str
    ) -> list[EpisodicNode]:
        rows = await _age(executor)._read(
            f"""
            MATCH (n:{ENTITY}) WHERE n.uuid = $entity_node_uuid AND n.group_id = $group_id
            MATCH (e:{EPISODIC})-[:{MENTIONS}]->(n) WHERE e.group_id = $group_id
            RETURN properties(e) AS props
            """,
            {'entity_node_uuid': entity_node_uuid, 'group_id': group_id},
        )
        unique = _unique((row['props'] for row in rows), key=lambda props: props['uuid'])
        return [records.episodic_node(props) for props in unique]

    async def retrieve_episodes(
        self,
        executor: Any,
        reference_time: datetime,
        last_n: int = 3,
        source: str | None = None,
        saga: str | None = None,
        *,
        group_ids: list[str],
    ) -> list[EpisodicNode]:
        """The ``last_n`` newest episodes at ``reference_time``, newest first."""
        return await _episodes_before(
            _age(executor), reference_time, last_n, group_ids, source or None, saga
        )


class AGECommunityNodeOperations(_VertexOperations, CommunityNodeOperations):
    label = COMMUNITY
    delete_labels = _NODE_LABELS
    to_props = staticmethod(_community_props)
    from_props = staticmethod(records.community_node)

    async def load_name_embedding(self, executor: Any, node: CommunityNode, group_id: str) -> None:
        embeddings = await load_embeddings(
            _age(executor), COMMUNITY, 'name_embedding', [node.uuid], group_id
        )
        if node.uuid not in embeddings:
            raise NodeNotFoundError(node.uuid)
        node.name_embedding = embeddings[node.uuid]


class AGESagaNodeOperations(_VertexOperations, SagaNodeOperations):
    label = SAGA
    delete_labels = (SAGA,)
    to_props = staticmethod(_saga_props)
    from_props = staticmethod(records.saga_node)

    async def get_by_name(self, executor: Any, name: str, group_id: str) -> SagaNode | None:
        rows = await _age(executor)._read(
            f"""
            MATCH (s:{SAGA}) WHERE s.name = $name AND s.group_id = $group_id
            RETURN properties(s) AS props
            """,
            {'name': name, 'group_id': group_id},
        )
        return records.saga_node(rows[0]['props']) if rows else None

    async def get_previous_episode_uuid(
        self,
        executor: Any,
        saga_uuid: str,
        current_episode_uuid: str,
        group_id: str,
    ) -> str | None:
        rows = await _age(executor)._read(
            f"""
            MATCH (s:{SAGA}) WHERE s.uuid = $saga_uuid AND s.group_id = $group_id
            MATCH (s)-[:{HAS_EPISODE}]->(e:{EPISODIC})
            WHERE e.group_id = $group_id AND e.uuid <> $current_episode_uuid
            RETURN e.uuid AS uuid
            ORDER BY e.valid_at DESC, e.created_at DESC
            LIMIT 1
            """,
            {
                'saga_uuid': saga_uuid,
                'current_episode_uuid': current_episode_uuid,
                'group_id': group_id,
            },
        )
        return rows[0]['uuid'] if rows else None

    async def get_episodes_for_summary(
        self,
        executor: Any,
        saga_uuid: str,
        group_id: str,
        since: datetime | None,
        limit: int,
    ) -> list[dict[str, Any]]:
        """``{content, valid_at, created_at}`` of the saga's episodes after
        ``since``, oldest first."""
        since_filter = 'AND e.created_at > $since' if since is not None else ''
        return await _age(executor)._read(
            f"""
            MATCH (s:{SAGA}) WHERE s.uuid = $saga_uuid AND s.group_id = $group_id
            MATCH (s)-[:{HAS_EPISODE}]->(e:{EPISODIC})
            WHERE e.group_id = $group_id AND e.created_at IS NOT NULL {since_filter}
            RETURN e.content AS content, e.valid_at AS valid_at, e.created_at AS created_at
            ORDER BY e.created_at ASC, e.valid_at ASC
            LIMIT $limit
            """,
            {'saga_uuid': saga_uuid, 'group_id': group_id, 'since': since, 'limit': limit},
        )


async def _episodes_before(
    age: AGEDriver,
    reference_time: datetime,
    last_n: int,
    group_ids: list[str] | None,
    source: str | None,
    saga: str | None,
) -> list[EpisodicNode]:
    """The ``last_n`` newest episodes at ``reference_time``, newest first."""
    source_filter = 'AND e.source = $source' if source is not None else ''
    params: dict[str, Any] = {
        'reference_time': reference_time,
        'source': source,
        'num_episodes': last_n,
    }
    if saga is not None:
        group_id = group_ids[0] if group_ids else None
        if group_id is None:
            # FalkorDB matches {group_id: null}, which matches no saga.
            return []
        query = f"""
            MATCH (s:{SAGA}) WHERE s.name = $saga_name AND s.group_id = $group_id
            MATCH (s)-[:{HAS_EPISODE}]->(e:{EPISODIC})
            WHERE e.valid_at <= $reference_time {source_filter}
            RETURN properties(e) AS props
            ORDER BY e.valid_at DESC, e.created_at DESC
            LIMIT $num_episodes
        """
        params.update(saga_name=saga, group_id=group_id)
    else:
        group_filter = 'AND e.group_id IN $group_ids' if group_ids else ''
        query = f"""
            MATCH (e:{EPISODIC})
            WHERE e.valid_at <= $reference_time {group_filter} {source_filter}
            RETURN properties(e) AS props
            ORDER BY e.valid_at DESC, e.created_at DESC
            LIMIT $num_episodes
        """
        params['group_ids'] = group_ids
    rows = await age._read(query, params)
    return [records.episodic_node(row['props']) for row in rows]


# ----------------------------------------------------------------------
# Edges
# ----------------------------------------------------------------------


class _EdgeOperations:
    """The methods that the five edge operation classes share."""

    label: str
    delete_labels: tuple[str, ...]
    to_row: Callable[[Any], dict[str, Any]] = staticmethod(_plain_edge_row)

    async def save(self, executor: Any, edge: Any, tx: Any = None) -> None:
        await upsert_edges(_age(executor), self.label, [self.to_row(edge)], tx=_session(tx))

    async def save_bulk(self, executor: Any, edges: list[Any], tx: Any = None) -> None:
        rows = [self.to_row(edge) for edge in edges]
        await upsert_edges(_age(executor), self.label, rows, tx=_session(tx))

    async def delete(self, executor: Any, edge: Any, tx: Any = None) -> None:
        await delete_edges(
            _age(executor), self.delete_labels, [edge.uuid], edge.group_id, _session(tx)
        )

    async def delete_by_uuids(
        self, executor: Any, uuids: list[str], group_id: str, tx: Any = None
    ) -> None:
        await delete_edges(_age(executor), self.delete_labels, uuids, group_id, _session(tx))

    async def delete_by_group_id(
        self, executor: Any, group_id: str, tx: Any = None, batch_size: int = 100
    ) -> None:
        await delete_group_edges(_age(executor), self.label, group_id, _session(tx))

    async def get_by_uuid(self, executor: Any, uuid: str, group_id: str) -> Any:
        edges = await edges_by_uuids(_age(executor), self.label, [uuid], group_id)
        if not edges:
            raise EdgeNotFoundError(uuid)
        return edges[0]

    async def get_by_uuids(self, executor: Any, uuids: list[str], group_id: str) -> list[Any]:
        return await edges_by_uuids(_age(executor), self.label, uuids, group_id)

    async def get_by_group_ids(
        self,
        executor: Any,
        group_ids: list[str],
        limit: int | None = None,
        uuid_cursor: str | None = None,
    ) -> list[Any]:
        async def read(age: AGEDriver, groups: list[str]) -> list[Any]:
            return await edges_by_group_ids(age, self.label, groups, limit, uuid_cursor)

        return await by_group_graphs(executor, group_ids, limit, read)


class AGEEntityEdgeOperations(_EdgeOperations, EntityEdgeOperations):
    label = RELATES_TO
    delete_labels = _EDGE_DELETE_LABELS
    to_row = staticmethod(_entity_edge_row)

    async def get_by_group_ids(  # type: ignore[override]
        self,
        executor: Any,
        group_ids: list[str],
        limit: int | None = None,
        uuid_cursor: str | None = None,
        with_embeddings: bool = False,
    ) -> list[EntityEdge]:
        async def read(age: AGEDriver, groups: list[str]) -> list[EntityEdge]:
            return await edges_by_group_ids(
                age, RELATES_TO, groups, limit, uuid_cursor, with_embeddings
            )

        return await by_group_graphs(executor, group_ids, limit, read)

    async def get_between_nodes(
        self,
        executor: Any,
        source_node_uuid: str,
        target_node_uuid: str,
        group_id: str,
    ) -> list[EntityEdge]:
        rows = await _age(executor)._read(
            f"""
            MATCH (n:{ENTITY}) WHERE n.uuid = $source_node_uuid AND n.group_id = $group_id
            MATCH (n)-[e:{RELATES_TO}]->(m:{ENTITY})
            WHERE m.uuid = $target_node_uuid AND e.group_id = $group_id
            RETURN properties(e) AS props, n.uuid AS source, m.uuid AS target
            """,
            {
                'source_node_uuid': source_node_uuid,
                'target_node_uuid': target_node_uuid,
                'group_id': group_id,
            },
        )
        return [records.entity_edge(row['props'], row['source'], row['target']) for row in rows]

    async def get_by_node_uuid(
        self, executor: Any, node_uuid: str, group_id: str
    ) -> list[EntityEdge]:
        """The RELATES_TO edges at the node, in either direction: two directed reads."""
        age = _age(executor)
        rows = []
        for pattern in ('(x)-[e:{r}]->(y:{l})', '(y:{l})-[e:{r}]->(x)'):
            rows += await age._read(
                f"""
                MATCH (x:{ENTITY}) WHERE x.uuid = $node_uuid AND x.group_id = $group_id
                MATCH {pattern.format(r=RELATES_TO, l=ENTITY)}
                WHERE e.group_id = $group_id
                RETURN properties(e) AS props, startNode(e).uuid AS source,
                       endNode(e).uuid AS target
                """,
                {'node_uuid': node_uuid, 'group_id': group_id},
            )
        unique = _unique(rows, key=lambda row: row['props']['uuid'])
        return [records.entity_edge(row['props'], row['source'], row['target']) for row in unique]

    async def load_embeddings(self, executor: Any, edge: EntityEdge, group_id: str) -> None:
        embeddings = await load_embeddings(
            _age(executor), RELATES_TO, 'fact_embedding', [edge.uuid], group_id
        )
        if edge.uuid not in embeddings:
            raise EdgeNotFoundError(edge.uuid)
        edge.fact_embedding = embeddings[edge.uuid]

    async def load_embeddings_bulk(
        self, executor: Any, edges: list[EntityEdge], group_id: str
    ) -> None:
        uuids = [edge.uuid for edge in edges]
        embeddings = await load_embeddings(
            _age(executor), RELATES_TO, 'fact_embedding', uuids, group_id
        )
        for edge in edges:
            if edge.uuid in embeddings:
                edge.fact_embedding = embeddings[edge.uuid]


class AGEEpisodicEdgeOperations(_EdgeOperations, EpisodicEdgeOperations):
    label = MENTIONS
    delete_labels = _EDGE_DELETE_LABELS


class AGECommunityEdgeOperations(_EdgeOperations, CommunityEdgeOperations):
    label = HAS_MEMBER
    delete_labels = _EDGE_DELETE_LABELS


class AGEHasEpisodeEdgeOperations(_EdgeOperations, HasEpisodeEdgeOperations):
    label = HAS_EPISODE
    delete_labels = (HAS_EPISODE,)


class AGENextEpisodeEdgeOperations(_EdgeOperations, NextEpisodeEdgeOperations):
    label = NEXT_EPISODE
    delete_labels = (NEXT_EPISODE,)


# ----------------------------------------------------------------------
# Graph maintenance
# ----------------------------------------------------------------------


async def _delete_groups(age: AGEDriver, group_ids: list[str]) -> None:
    if not group_ids:
        return
    await age._write(
        [
            (
                f"""
                UNWIND $group_ids AS wanted
                MATCH (n:{label}) WHERE n.group_id = wanted
                DETACH DELETE n
                """,
                {'group_ids': sorted(set(group_ids))},
            )
            for label in VERTEX_LABELS
        ]
    )


class AGEGraphMaintenanceOperations(GraphMaintenanceOperations):
    """Every method of graphiti-core 1.0's graph-maintenance operations."""

    async def clear_data(self, driver: Any, group_ids: list[str] | None = None) -> None:
        """Delete the data of the groups (or all data) in the driver's graph.
        Then delete the data of each group in the group's own graph, as on
        FalkorDB. A group graph that does not exist is not created.
        """
        age = _age(driver)
        if group_ids is None:
            await age._write(
                [(f'MATCH (n:{label}) DETACH DELETE n', None) for label in VERTEX_LABELS]
            )
            return
        await _delete_groups(age, group_ids)
        for group_id in dict.fromkeys(group_ids):
            group_driver = age.clone(group_id)
            if group_driver.graph == age.graph:
                continue
            if await age._graph_exists(group_driver.graph):
                await _delete_groups(group_driver, group_ids)

    async def build_indices_and_constraints(
        self, executor: Any, delete_existing: bool = False
    ) -> None:
        await _age(executor)._build_indices(delete_existing)

    async def delete_all_indexes(self, executor: Any) -> None:
        await _age(executor)._drop_indexes()

    async def get_group_ids_by_uuid(self, executor: Any, label: str, uuid: str) -> list[str]:
        if label not in VERTEX_LABELS:
            raise ValueError(f'not a vertex label of the driver: {label!r}')
        rows = await _age(executor)._read(
            f"""
            MATCH (n:{label}) WHERE n.uuid = $uuid
            RETURN DISTINCT n.group_id AS group_id
            """,
            {'uuid': uuid},
        )
        return [row['group_id'] for row in rows]

    async def get_community_clusters(
        self, driver: Any, group_ids: list[str] | None, max_coroutines: int | None = None
    ) -> list[list[EntityNode]]:
        """Label propagation over the RELATES_TO projection of each group, in
        the driver's graph.

        One read for each group gives the edge count between each pair of
        entities in either direction. graphiti's base class reads it with one
        query for each entity.
        """
        age = _age(driver)
        if group_ids is None:
            rows = await age._read(
                f'MATCH (n:{ENTITY}) WHERE n.group_id IS NOT NULL '
                'RETURN collect(DISTINCT n.group_id) AS group_ids'
            )
            group_ids = rows[0]['group_ids'] if rows else []
        clusters: list[list[EntityNode]] = []
        for group_id in group_ids or []:
            nodes = await vertices_by_group_ids(age, ENTITY, [group_id], None, None)
            pairs = await age._read(
                f"""
                MATCH (n:{ENTITY}) WHERE n.group_id = $group_id
                MATCH (n)-[e:{RELATES_TO}]->(m:{ENTITY})
                WHERE m.group_id = $group_id
                RETURN n.uuid AS source, m.uuid AS target, count(e) AS count
                """,
                {'group_id': group_id},
            )
            counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
            for pair in pairs:
                counts[pair['source']][pair['target']] += pair['count']
                if pair['source'] != pair['target']:
                    counts[pair['target']][pair['source']] += pair['count']
            projection = {
                props['uuid']: [
                    Neighbor(node_uuid=neighbor, edge_count=count)
                    for neighbor, count in counts[props['uuid']].items()
                ]
                for props in nodes
            }
            for cluster in label_propagation(projection):
                members = await vertices_by_uuids(age, ENTITY, cluster, group_id)
                clusters.append([records.entity_node(props) for props in members])
        return clusters

    async def remove_communities(self, executor: Any, group_ids: list[str] | None = None) -> None:
        age = _age(executor)
        if group_ids is None:
            await age._write([(f'MATCH (c:{COMMUNITY}) DETACH DELETE c', None)])
            return
        if not group_ids:
            return
        await age._write(
            [
                (
                    f"""
                    UNWIND $group_ids AS wanted
                    MATCH (c:{COMMUNITY}) WHERE c.group_id = wanted
                    DETACH DELETE c
                    """,
                    {'group_ids': sorted(set(group_ids))},
                )
            ]
        )

    async def get_mentioned_nodes(
        self, driver: Any, episodes: list[EpisodicNode]
    ) -> list[EntityNode]:
        if not episodes:
            return []
        rows = await _age(driver)._read(
            f"""
            UNWIND $uuids AS wanted
            MATCH (episode:{EPISODIC}) WHERE episode.uuid = wanted
            MATCH (episode)-[:{MENTIONS}]->(n:{ENTITY})
            RETURN properties(n) AS props
            """,
            {'uuids': list(dict.fromkeys(episode.uuid for episode in episodes))},
        )
        unique = _unique((row['props'] for row in rows), key=lambda props: props['uuid'])
        return [records.entity_node(props) for props in unique]

    async def get_communities_by_nodes(
        self, driver: Any, nodes: list[EntityNode]
    ) -> list[CommunityNode]:
        if not nodes:
            return []
        rows = await _age(driver)._read(
            f"""
            UNWIND $uuids AS wanted
            MATCH (m:{ENTITY}) WHERE m.uuid = wanted
            MATCH (c:{COMMUNITY})-[:{HAS_MEMBER}]->(m)
            RETURN properties(c) AS props
            """,
            {'uuids': list(dict.fromkeys(node.uuid for node in nodes))},
        )
        unique = _unique((row['props'] for row in rows), key=lambda props: props['uuid'])
        return [records.community_node(props) for props in unique]

    async def retrieve_episodes(
        self,
        driver: Any,
        reference_time: datetime,
        last_n: int = 3,
        group_ids: list[str] | None = None,
        source: Any | None = None,
        saga: str | None = None,
    ) -> list[EpisodicNode]:
        """The ``last_n`` newest episodes at ``reference_time``, oldest first."""
        episodes = await _episodes_before(
            _age(driver),
            reference_time,
            last_n,
            group_ids,
            source.name if source is not None else None,
            saga,
        )
        return list(reversed(episodes))

    async def add_nodes_and_edges_bulk(
        self,
        driver: Any,
        tx: Any,
        episodes: list[dict],
        episodic_edges: list[Any],
        nodes: list[dict],
        edges: list[dict],
    ) -> None:
        """graphiti's bulk write, in the caller's transaction."""
        age = _age(driver)
        session = _session(tx)
        await upsert_vertices(age, EPISODIC, [_episode_props(e) for e in episodes], tx=session)
        await upsert_vertices(age, ENTITY, [_entity_props(n) for n in nodes], tx=session)
        await upsert_edges(age, MENTIONS, [_plain_edge_row(e) for e in episodic_edges], tx=session)
        await upsert_edges(age, RELATES_TO, [_entity_edge_row(e) for e in edges], tx=session)

    async def update_entity_nodes_bulk(self, driver: Any, tx: Any, nodes: list[dict]) -> None:
        """Concurrent ingestion only: a node that another writer deleted stays deleted."""
        props = [_entity_props(node) for node in nodes]
        await upsert_vertices(_age(driver), ENTITY, props, tx=_session(tx), create_absent=False)

    async def update_entity_edges_bulk(self, driver: Any, tx: Any, edges: list[dict]) -> None:
        """Concurrent ingestion only: an edge that another writer deleted stays deleted."""
        rows = [_entity_edge_row(edge) for edge in edges]
        await upsert_edges(_age(driver), RELATES_TO, rows, tx=_session(tx), create_absent=False)
