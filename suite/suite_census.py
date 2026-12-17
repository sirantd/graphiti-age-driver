"""The census of the suite of graphiti-core 1.0.0 (commit 7a8efd5) that the AGE gate runs.

``suite/conftest.py`` runs and deselects by these lists, and
``tests/test_suite_pins.py`` checks them against the fetched suite. A graphiti
bump that adds, removes or renames a test changes the census and fails the
server-free job first.
"""

from __future__ import annotations

# Every file of graphiti's suite with a test that takes graph_driver, the
# fixture that suite/conftest.py shadows with the AGE driver. Upstream's
# database job runs only test_edge_int, test_graphiti_mock and test_node_int.
SUITE_FILES = (
    'tests/test_add_triplet.py',
    'tests/test_crud_operations_int.py',
    'tests/test_edge_int.py',
    'tests/test_graphiti_int.py',
    'tests/test_graphiti_mock.py',
    'tests/test_group_isolation_int.py',
    'tests/test_identity_properties_int.py',
    'tests/test_namespace_group_routing_int.py',
    'tests/test_node_delete_int.py',
    'tests/test_node_int.py',
    'tests/test_saga_save_int.py',
    'tests/test_type_hierarchy_search_int.py',
)

# The one other file with such a test. It is not collected: it imports
# graphiti_core.driver.relate, which needs the optional relate-db package, and
# its one driver test is parametrized to Neo4j only. That test writes a foreign
# group's edge with Neo4j functions (randomUUID, datetime), which AGE does not have.
NOT_SELECTED = ('tests/test_episode_group_isolation.py',)

# Every test function of SUITE_FILES.
SUITE_TESTS = (
    'tests/test_add_triplet.py::test_add_triplet_merges_attributes',
    'tests/test_add_triplet.py::test_add_triplet_updates_summary',
    'tests/test_add_triplet.py::test_add_triplet_updates_labels',
    'tests/test_add_triplet.py::test_add_triplet_with_new_nodes_no_uuid',
    'tests/test_add_triplet.py::test_add_triplet_preserves_existing_attributes',
    'tests/test_add_triplet.py::test_add_triplet_empty_attributes_preserved',
    'tests/test_add_triplet.py::test_add_triplet_invalid_source_uuid',
    'tests/test_add_triplet.py::test_add_triplet_invalid_target_uuid',
    'tests/test_add_triplet.py::test_add_triplet_invalid_both_uuids',
    'tests/test_add_triplet.py::test_add_triplet_edge_uuid_with_different_nodes_creates_new_edge',
    'tests/test_add_triplet.py::test_add_triplet_edge_uuid_with_same_nodes_updates_edge',
    'tests/test_add_triplet.py::test_add_triplet_passes_caller_episode_to_edge_dedupe',
    'tests/test_add_triplet.py::test_add_triplet_builds_dedupe_episode_when_caller_omits_it',
    'tests/test_crud_operations_int.py::test_entity_node_update_round_trip',
    'tests/test_crud_operations_int.py::test_entity_node_update_saves_embedding_for_unchanged_name',
    'tests/test_crud_operations_int.py::test_entity_edge_update_round_trip',
    'tests/test_crud_operations_int.py::test_entity_edge_update_saves_embedding_for_unchanged_fact',
    'tests/test_crud_operations_int.py::test_episode_update_round_trip',
    'tests/test_crud_operations_int.py::test_bulk_episode_metadata_reingestion',
    'tests/test_crud_operations_int.py::test_community_edge_save_bulk_round_trip',
    'tests/test_crud_operations_int.py::test_falkordb_crud_methods_route_to_named_group',
    'tests/test_crud_operations_int.py::test_edge_delete_by_group_id_preserves_other_group',
    'tests/test_edge_int.py::test_episodic_edge',
    'tests/test_edge_int.py::test_entity_edge',
    'tests/test_edge_int.py::test_entity_edge_nested_attribute_values_round_trip',
    'tests/test_edge_int.py::test_community_edge',
    'tests/test_graphiti_int.py::test_graphiti_init',
    'tests/test_graphiti_mock.py::test_add_bulk',
    'tests/test_graphiti_mock.py::test_remove_episode',
    'tests/test_graphiti_mock.py::test_remove_episode_keeps_restated_fact',
    'tests/test_graphiti_mock.py::test_remove_episode_rebuilds_summary_from_remaining_episodes',
    'tests/test_graphiti_mock.py::test_remove_episode_rebuilds_summary_in_batches',
    'tests/test_graphiti_mock.py::test_remove_episode_keeps_old_summary_when_rebuild_fails',
    'tests/test_graphiti_mock.py::test_graphiti_retrieve_episodes',
    'tests/test_graphiti_mock.py::test_get_community_clusters',
    'tests/test_graphiti_mock.py::test_build_communities_rejects_empty_group_ids',
    'tests/test_graphiti_mock.py::test_get_mentioned_nodes',
    'tests/test_graphiti_mock.py::test_get_communities_by_nodes',
    'tests/test_graphiti_mock.py::test_edge_fulltext_search',
    'tests/test_graphiti_mock.py::test_edge_similarity_search',
    'tests/test_graphiti_mock.py::test_edge_bfs_search',
    'tests/test_graphiti_mock.py::test_node_fulltext_search',
    'tests/test_graphiti_mock.py::test_node_similarity_search',
    'tests/test_graphiti_mock.py::test_node_bfs_search',
    'tests/test_graphiti_mock.py::test_episode_fulltext_search',
    'tests/test_graphiti_mock.py::test_community_fulltext_search',
    'tests/test_graphiti_mock.py::test_community_similarity_search',
    'tests/test_graphiti_mock.py::test_node_distance_reranker',
    'tests/test_graphiti_mock.py::test_episode_mentions_reranker',
    'tests/test_graphiti_mock.py::test_get_embeddings_for_edges',
    'tests/test_graphiti_mock.py::test_get_embeddings_for_nodes',
    'tests/test_graphiti_mock.py::test_get_embeddings_for_communities',
    'tests/test_group_isolation_int.py::test_namespace_reads_and_deletes_are_group_scoped',
    'tests/test_identity_properties_int.py::test_get_by_attribute_values_scopes_by_group_and_label',
    'tests/test_identity_properties_int.py::test_resolve_nodes_matches_identity_property_without_llm',
    'tests/test_namespace_group_routing_int.py::test_falkor_namespace_routes_named_group_for_read_update_delete',
    'tests/test_node_delete_int.py::test_node_namespace_batch_deletes',
    'tests/test_node_delete_int.py::test_remove_episode_deletes_exclusive_node',
    'tests/test_node_int.py::test_entity_node',
    'tests/test_node_int.py::test_entity_node_nested_attribute_values_round_trip',
    'tests/test_node_int.py::test_community_node',
    'tests/test_node_int.py::test_episodic_node',
    'tests/test_saga_save_int.py::test_saga_fields_round_trip_through_episode_ingestion',
    'tests/test_type_hierarchy_search_int.py::test_person_filter_returns_employee_node',
)

# The test functions of SUITE_FILES that take no driver. They run as unit tests.
DRIVERLESS_TESTS = (
    'tests/test_add_triplet.py::test_add_triplet_passes_caller_episode_to_edge_dedupe',
    'tests/test_add_triplet.py::test_add_triplet_builds_dedupe_episode_when_caller_omits_it',
)

# Tests that save to the driver's default graph and read the graph of one group,
# or the reverse. graphiti-core 1.0 reads and writes a group in the graph of that
# group on the FalkorDB provider (namespaces, add_triplet, remove_episode), so
# these fail on FalkorDB for the same reason. The driver keeps FalkorDB's graph
# for each group on purpose (homelab#332, story 32). Upstream's database job does
# not run these files, except test_graphiti_mock.py, where it skips the test on
# FalkorDB. tests/test_group_graphs.py runs retrieve_episodes with the episodes
# in the group's graph. Measured: with the fixture on the graph of group_id,
# the 6 tests that do not save through a namespace pass.
DESELECTED_ONE_GRAPH = (
    'tests/test_graphiti_mock.py::test_graphiti_retrieve_episodes',
    'tests/test_add_triplet.py::test_add_triplet_merges_attributes',
    'tests/test_add_triplet.py::test_add_triplet_updates_summary',
    'tests/test_add_triplet.py::test_add_triplet_preserves_existing_attributes',
    'tests/test_add_triplet.py::test_add_triplet_edge_uuid_with_different_nodes_creates_new_edge',
    'tests/test_node_delete_int.py::test_remove_episode_deletes_exclusive_node',
    # The sagas are saved through graphiti.nodes.saga, which puts the saga of
    # group_id_2 in its own graph; the test counts it in the graph of group_id.
    'tests/test_node_delete_int.py::test_node_namespace_batch_deletes[False-delete_by_group_id-saga-saga-saga_node_ops]',
    'tests/test_node_delete_int.py::test_node_namespace_batch_deletes[True-delete_by_group_id-saga-saga-saga_node_ops]',
)

# Tests that fail on every store in graphiti-core 1.0.0, for a reason in the
# test. Upstream's database job does not run them.
DESELECTED_UPSTREAM_BROKEN = (
    # The three expect ValueError('Node with UUID ... not found'). No code of
    # graphiti-core 1.0.0 or of its MCP server raises that message: since
    # graphiti #1964 add_triplet resolves a node with an unknown UUID.
    'tests/test_add_triplet.py::test_add_triplet_invalid_source_uuid',
    'tests/test_add_triplet.py::test_add_triplet_invalid_target_uuid',
    'tests/test_add_triplet.py::test_add_triplet_invalid_both_uuids',
    # The test calls the namespace delete_by_uuids without its required group_id:
    # TypeError before a store call.
    'tests/test_node_delete_int.py::test_node_namespace_batch_deletes[False-delete_by_uuids-entity-entity-entity_node_ops]',
    'tests/test_node_delete_int.py::test_node_namespace_batch_deletes[False-delete_by_uuids-episode-episode-episode_node_ops]',
    'tests/test_node_delete_int.py::test_node_namespace_batch_deletes[False-delete_by_uuids-community-community-community_node_ops]',
    'tests/test_node_delete_int.py::test_node_namespace_batch_deletes[False-delete_by_uuids-saga-saga-saga_node_ops]',
    'tests/test_node_delete_int.py::test_node_namespace_batch_deletes[True-delete_by_uuids-entity-entity-entity_node_ops]',
    'tests/test_node_delete_int.py::test_node_namespace_batch_deletes[True-delete_by_uuids-episode-episode-episode_node_ops]',
    'tests/test_node_delete_int.py::test_node_namespace_batch_deletes[True-delete_by_uuids-community-community-community_node_ops]',
    'tests/test_node_delete_int.py::test_node_namespace_batch_deletes[True-delete_by_uuids-saga-saga-saga_node_ops]',
    # The test's stub of _semantic_candidate_search does not take the
    # reuse_name_embeddings keyword that graphiti-core 1.0 passes: TypeError.
    'tests/test_identity_properties_int.py::test_resolve_nodes_matches_identity_property_without_llm',
)

# A test that expects get_by_uuid to give no Entity label. The driver gives
# Entity and the extra labels, as labels(n) gives them on FalkorDB. Upstream
# marks the test xfail on Relate for the same reason.
DESELECTED_ENTITY_LABEL = ('tests/test_add_triplet.py::test_add_triplet_updates_labels',)

# A test that needs a real LLM and embedder: Graphiti with its default OpenAI
# clients. Upstream skips it on FalkorDB.
DESELECTED_REAL_LLM = ('tests/test_graphiti_int.py::test_graphiti_init',)

DESELECTED = (
    DESELECTED_ONE_GRAPH
    + DESELECTED_UPSTREAM_BROKEN
    + DESELECTED_ENTITY_LABEL
    + DESELECTED_REAL_LLM
)

# The skips for the FalkorDB server that ci/lift-falkordb-skips.py lifts.
LIFTED_SKIPS = 9

# 91 collected tests of SUITE_FILES (the parametrized ones counted once for each
# case), minus the 22 deselected.
EXPECTED_PASSED = 69
