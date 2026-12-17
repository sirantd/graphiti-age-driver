"""The driver surface against graphiti-core 1.0 - server-free.

graphiti-core 1.0 reaches the store only through the driver's eleven operation
objects. Many methods of graphiti's base classes are concrete, and they send
Cypher for Neo4j or FalkorDB through ``execute_query``. On AGE that Cypher fails
(``[e:A|B]`` is a syntax error) or reads every row (``{uuid: $x}``). So each public
method of each base class, abstract or concrete, must be the driver's own, with
the parameter names, kinds and defaults that graphiti uses: graphiti passes
most arguments by position.
"""

from __future__ import annotations

import inspect

import pytest
from graphiti_core.driver.driver import GraphDriver, GraphProvider
from graphiti_core.driver.operations.community_edge_ops import CommunityEdgeOperations
from graphiti_core.driver.operations.community_node_ops import CommunityNodeOperations
from graphiti_core.driver.operations.entity_edge_ops import EntityEdgeOperations
from graphiti_core.driver.operations.entity_node_ops import EntityNodeOperations
from graphiti_core.driver.operations.episode_node_ops import EpisodeNodeOperations
from graphiti_core.driver.operations.episodic_edge_ops import EpisodicEdgeOperations
from graphiti_core.driver.operations.graph_ops import GraphMaintenanceOperations
from graphiti_core.driver.operations.has_episode_edge_ops import HasEpisodeEdgeOperations
from graphiti_core.driver.operations.next_episode_edge_ops import NextEpisodeEdgeOperations
from graphiti_core.driver.operations.saga_node_ops import SagaNodeOperations
from graphiti_core.driver.operations.search_ops import SearchOperations

from graphiti_age_driver import AGEDriver
from graphiti_age_driver.operations import (
    AGECommunityEdgeOperations,
    AGECommunityNodeOperations,
    AGEEntityEdgeOperations,
    AGEEntityNodeOperations,
    AGEEpisodeNodeOperations,
    AGEEpisodicEdgeOperations,
    AGEGraphMaintenanceOperations,
    AGEHasEpisodeEdgeOperations,
    AGENextEpisodeEdgeOperations,
    AGESagaNodeOperations,
)
from graphiti_age_driver.search import AGESearchOperations

# The driver property, graphiti's base class, and the driver's class.
OPERATIONS = {
    'entity_node_ops': (EntityNodeOperations, AGEEntityNodeOperations),
    'episode_node_ops': (EpisodeNodeOperations, AGEEpisodeNodeOperations),
    'community_node_ops': (CommunityNodeOperations, AGECommunityNodeOperations),
    'saga_node_ops': (SagaNodeOperations, AGESagaNodeOperations),
    'entity_edge_ops': (EntityEdgeOperations, AGEEntityEdgeOperations),
    'episodic_edge_ops': (EpisodicEdgeOperations, AGEEpisodicEdgeOperations),
    'community_edge_ops': (CommunityEdgeOperations, AGECommunityEdgeOperations),
    'has_episode_edge_ops': (HasEpisodeEdgeOperations, AGEHasEpisodeEdgeOperations),
    'next_episode_edge_ops': (NextEpisodeEdgeOperations, AGENextEpisodeEdgeOperations),
    'search_ops': (SearchOperations, AGESearchOperations),
    'graph_ops': (GraphMaintenanceOperations, AGEGraphMaintenanceOperations),
}

# The base methods that the driver may inherit, as "<base class>.<method>":
# reason. The only valid reason is that the inherited method calls only methods
# that the driver overrides, so it sends no Cypher of its own. Empty: the
# driver overrides every method.
INHERITED_ALLOWLIST: dict[str, str] = {}
VALID_REASON = 'calls only overridden methods'


def _public_methods(base: type) -> list[str]:
    return sorted(
        name
        for name, member in inspect.getmembers(base, inspect.isfunction)
        if not name.startswith('_')
    )


def _shape(function) -> list[tuple[str, inspect._ParameterKind, object]]:
    return [
        (parameter.name, parameter.kind, parameter.default)
        for parameter in inspect.signature(function).parameters.values()
    ]


def test_the_driver_has_one_operation_object_for_each_abstract_property():
    """A new operation property in a graphiti bump fails here."""
    abstract = {
        name
        for name in GraphDriver.__abstractmethods__
        if isinstance(inspect.getattr_static(GraphDriver, name), property)
    }
    assert abstract == set(OPERATIONS)


@pytest.mark.parametrize('prop', sorted(OPERATIONS))
def test_every_public_base_method_is_the_drivers_own(prop):
    """🚨 A new or changed base method fails here, before it sends Cypher."""
    base, implementation = OPERATIONS[prop]
    methods = _public_methods(base)
    assert methods, f'{base.__name__} has no public method'

    inherited = [
        f'{base.__name__}.{name}'
        for name in methods
        if getattr(implementation, name) is getattr(base, name)
        and f'{base.__name__}.{name}' not in INHERITED_ALLOWLIST
    ]
    assert inherited == [], f'inherits graphiti Cypher: {inherited}'

    for name in methods:
        assert _shape(getattr(implementation, name)) == _shape(getattr(base, name)), name


def test_each_allowlisted_method_exists_and_has_the_one_valid_reason():
    for qualified, reason in INHERITED_ALLOWLIST.items():
        class_name, name = qualified.split('.')
        bases = {base.__name__: base for base, _ in OPERATIONS.values()}
        assert name in _public_methods(bases[class_name]), qualified
        assert reason == VALID_REASON, qualified


def test_the_driver_reports_falkordb_and_carries_its_operation_objects():
    """graphiti-core's provider list is closed. FALKORDB selects one graph for
    each group, string timestamps and the request-scope clone (homelab#332)."""
    driver = AGEDriver(host='127.0.0.1', port=1, user='x', password='x', dbname='x')

    assert isinstance(driver, GraphDriver)
    assert driver.provider == GraphProvider.FALKORDB
    assert driver.default_group_id == '_'
    for prop, (_, implementation) in OPERATIONS.items():
        assert type(getattr(driver, prop)) is implementation, prop
        # A clone shares the objects: they hold no state.
        assert getattr(driver.clone('homelab'), prop) is getattr(driver, prop), prop


def test_construction_opens_no_connection():
    """graphiti and the MCP server construct the driver outside a running loop.
    Port 1 refuses every connection, so any connect here would raise."""
    AGEDriver(host='127.0.0.1', port=1, user='x', password='x', dbname='x')
