# graphiti-age-driver

An [Apache AGE](https://age.apache.org/) graph driver for
[graphiti-core](https://github.com/getzep/graphiti) 1.0.0 (tag `v1.0.0`, commit `7a8efd5`).

It replaces graphiti's FalkorDB driver in a homelab deployment
([homelab#332](https://github.com/sirantd/homelab/issues/332)). The graphs move
into AGE, a PostgreSQL extension, in a shared PostgreSQL 18 server. The graphs
get WAL, MVCC, `statement_timeout`, `pg_dump` and disk-resident storage.

## Status

**Stage B of homelab#332: not deployed.** The CI gate runs against the
production store:

* graphiti-core's own suite must pass all 69 selected tests, with graphiti's
  driver fixture shadowed by this driver. The 12 suite files have 91 test runs,
  and 22 of them are deselected by node id (see
  [The graphiti suite](#the-graphiti-suite)).
* Every statement that the driver emits must read its label tables through an
  index (see [The plan gate](#the-plan-gate)).

The graphiti MCP server needs one more patch for an `age` provider. That patch
is a later stage of homelab#332, in the homelab image build.

## Use

graphiti-core is a peer dependency: install the driver into an environment
that already has graphiti-core 1.0.0. Pin the driver by commit SHA.

📌 PyPI has no `graphiti-core` 1.0.0 wheel: the upstream publish failed on
2026-12-16. The test extra installs the commit of the `v1.0.0` tag (`7a8efd5`)
from git. The pyproject of that commit says `1.0.0rc1`, so that is the
installed version. Do not use the `1.0.0rc1` wheel of PyPI. When 1.0.0 is on
PyPI, pin `==1.0.0`.

```python
from graphiti_core import Graphiti
from graphiti_age_driver import AGEDriver

driver = AGEDriver(host='localhost', user='graphiti', password='...', dbname='graphiti')
await driver.build_indices_and_constraints()
graphiti = Graphiti(graph_driver=driver, llm_runtime=..., embedder=..., cross_encoder=...)
```

| argument | default | meaning |
|---|---|---|
| `host`, `port` | `localhost`, `5432` | the PostgreSQL server |
| `user`, `password` | none | the graph role |
| `dbname` | `graphiti` | the PostgreSQL database that holds every group graph |
| `database` | `default_db` | the graph of graphiti's default group |
| `embedding_dim` | `1024` | the dimension of the HNSW indexes |
| `embedding_dims_strict` | `True` | refuse a write of an embedding of another dimension |
| `strict` | `False` | refuse an unreviewed query on the generic path |
| `extra_generic_queries` | `()` | more reviewed texts for the generic path |

`build_indices_and_constraints()` creates the default graph, its labels and its
indexes, and raises an error if it cannot. A group graph is created in the same
way on its first statement. If that creation fails, the statement fails, and
the next statement tries again. So the driver never runs on an unindexed graph.

If the server is down when the driver opens its pool, the call fails, and the
next call opens a new pool. After `close()`, the next call also opens a new
pool.

### What the server must have

1. AGE 1.8.0 available to the cluster. In production the files come from a
   read-only mount (`ci/pins.env`, `ci/fetch-age.sh`) and two settings
   (`ci/init-cluster.sql`).
2. A graph database with the `age` and `vector` extensions, and a graph role
   that is **not** a superuser. The role's own settings hold the AGE preload,
   the search path, a `statement_timeout` and an
   `idle_in_transaction_session_timeout` (`ci/init-graph-db.sql`). The
   search path is load-bearing: AGE's own label DDL fails without `ag_catalog`
   in it.

🚨 The driver never sends `LOAD 'age'`. For a non-superuser it fails with
`access to library "age" is not allowed`. AGE comes from the role's
`session_preload_libraries`, for the graph database only.

## Store layout

* One AGE graph holds one graphiti group, as one FalkorDB graph does now. The
  driver reports `GraphProvider.FALKORDB`, so graphiti clones the driver for a
  single group (`clone()`), and each clone works on its group's graph. All
  clones share one connection pool.
* graphiti's default group id is `_`. AGE refuses a graph name shorter than 3
  characters, so `_` and the empty group map to the graph `default_db`.
* The vertex labels are `Entity`, `Episodic`, `Community` and `Saga`. The edge
  labels are `RELATES_TO`, `MENTIONS`, `HAS_MEMBER`, `HAS_EPISODE` and
  `NEXT_EPISODE`.
* AGE gives a vertex one label. The extra labels of an entity go in the list
  property `labels`, without `Entity`. The label filters of a search read that
  property.
* graphiti-core 1.0 stores a nested attribute value (a map, or a list that
  holds a map or a list) as a JSON string, and a read gives the JSON string
  back, on every store. graphiti decodes it only when it extracts the
  attributes of an entity type. A graph that graphiti-core 0.32 wrote holds
  such a value as an agtype map, and a read gives it back as a map. ⚠ So
  after the upgrade, one attribute reads as a map until a write of its node
  changes it to a JSON string.
* An episode has the property `episode_metadata` (a JSON string) from
  graphiti-core 1.0. An episode that graphiti-core 0.32 wrote has no such
  property, and it reads as `None`.
* Timestamps are UTC ISO strings, as in the FalkorDB driver. A null value is an
  absent property, as on FalkorDB.

🚨 A group id must be a valid AGE graph name: 3 to 63 letters, digits, `_`,
`.` or `-`, with a letter or `_` first and no `.` or `-` last. `clone('ab-')`
raises `ValueError`. graphiti accepts more: check every live group id before a
migration.

### Indexes

Each graph gets these indexes when it is created:

| label | index |
|---|---|
| every label | btree on `uuid` (unique), btree on `(group_id, uuid)` |
| every edge label | btree on the `id` column |
| `Entity` | btree on `name`; GIN on `labels`; GIN full text on `name`, `summary`; HNSW on `name_embedding` |
| `Episodic` | btree on `valid_at`; GIN full text on `content`, `source`, `source_description` |
| `Community` | GIN full text on `name`; HNSW on `name_embedding` |
| `Saga` | btree on `name` |
| `RELATES_TO` | btree on `name`; GIN full text on `name`, `fact`; HNSW on `fact_embedding` |

AGE 1.8.0 makes the `id` index of a vertex label, and the `start_id` and
`end_id` indexes of an edge label. It makes no `id` index for an edge label.

* 🚨 The `id` index of an edge label is the driver's. AGE's `SET` and `DELETE`
  find the row to change through a btree index on `id`, else they scan the
  whole label table (`src/backend/executor/cypher_set.c`). The plan gate cannot
  see that scan, so `tests/test_group_graphs.py` checks the catalog.
* The `(group_id, uuid)` index serves graphiti's pages of a group, newest uuid
  first. It also serves every lookup by `group_id`.
* An HNSW index is partial on its dimension: `vector(N)` where
  `vector_dims(...) = N`. A row of another dimension is not in the index, and
  no search finds it. For this reason `embedding_dims_strict` refuses that
  write with `ValueError`.
* The full-text indexes use the `english` configuration. graphiti's FalkorDB
  query words (the same separators and stop words) are joined with OR.
  `ts_rank` replaces the RediSearch score, so the order of hits changes.

## Query rules

graphiti-core 1.0 sends every store access through 11 operation objects of
the driver (`entity_node_ops` ... `next_episode_edge_ops`, `search_ops`,
`graph_ops`). The driver overrides every public method of the 11 base
classes, so graphiti's FalkorDB Cypher never runs. `tests/test_surface.py`
fails when a method is not overridden. Each method keeps the rows, the order,
the group scope and the errors of graphiti's FalkorDB operations:

* A read by uuid takes the group id. A uuid of another group is not found.
* `get_by_group_ids` reads each group in the graph of that group, as on
  FalkorDB. Several groups are merged, newest uuid first.
* `graph_ops.clear_data` with group ids also clears the graph of each group.
* An operation joins the caller's transaction (`driver.transaction()`,
  `execute_write`).

Each rule is a measurement on AGE 1.8.0, and each has a test:

* A lookup by a list of values is `UNWIND $values AS v ... WHERE n.p = v`.
  `WHERE n.p IN $values` compiles to `agtype_in_operator`, which no index
  serves.
* A lookup uses `WHERE`, not a pattern map. `{uuid: $x}` compiles to
  `properties @> {...}`, which no btree index serves.
* A vertex write uses no `MERGE`. It creates the absent uuids, then sets every
  vertex through the unique `uuid` index, in one transaction.
* `[e:A|B]` is a syntax error. A statement over several edge labels is one
  statement for each label.
* An undirected pattern plans as an `OR` join over all vertices. Each
  undirected read is two directed reads.
* `SET n = map` stores a null as a null. So null values never leave Python.
* A label is created in a statement of its own.
* Full-text, vector and breadth-first search run in SQL on the label tables,
  because their indexes are PostgreSQL expression indexes. Breadth-first
  search is a recursive CTE over the `start_id` indexes of `RELATES_TO` and
  `MENTIONS`.

### Concurrent writers

The unique `uuid` indexes turn a race of two writers into a unique violation.
The driver runs the losing transaction again, up to five times. A deadlock, a
serialization failure, and AGE's `XX000 Entity failed to be updated` are run
again in the same way. The batches are sorted, so that two writers take the
index locks in the same order.

## The generic query path

graphiti-core 1.0 sends no query of its own to `execute_query()` or
`session().run()`: `tests/test_generic_path.py` checks its source for such a
call. The graphiti MCP server and the test helpers still use this path. The
driver runs such a query as portable Cypher, with one result column for each
item of the last `RETURN`.

* 🚨 A query with a FalkorDB or Neo4j function (`db.idx.fulltext`, `vecf32`,
  `vec.cosineDistance`, `db.index`, `CALL db.`) is refused with
  `UnsupportedQueryError`, before any connection. Such a query comes from a
  FalkorDB branch of graphiti that leaked past the operation objects.
* Every other text is compared with `GENERIC_QUERIES`: the node count of the
  MCP server's `get_status`. If `strict` is set, an unknown text is refused.
  Otherwise it runs, with one warning for each distinct text.

## The graphiti suite

`suite/conftest.py` takes the place of graphiti's root conftest. It shadows
only the `graph_driver` fixture with this driver, in strict mode.

* The suite is every file of graphiti's tests with a test that takes
  `graph_driver`, integration tests included: 12 files. Upstream's database
  job runs 3 of them. `test_episode_group_isolation.py` is not collected: it
  needs the optional `relate-db` package, and its one driver test is for
  Neo4j only.
* `ci/fetch-graphiti-suite.sh` fetches graphiti's tests from the pinned source
  tarball and lifts the 9 skips for the FalkorDB server
  (`ci/lift-falkordb-skips.py`). The driver only borrows the provider value.
* 8 deselected tests save to the default graph and read a group graph, or
  the reverse. They fail on FalkorDB for the same reason. With the fixture on
  the group graph, 6 of them pass; the 2 others save through a namespace that
  puts one node in another group's graph.
  `tests/test_group_graphs.py` runs the assertions of
  `test_graphiti_retrieve_episodes` in the group graph.
* 12 deselected tests fail on every store in graphiti-core 1.0.0, for a
  reason in the test. 1 deselected test expects no `Entity` label, which
  FalkorDB also gives. 1 deselected test needs a real LLM.
* `suite/suite_census.py` lists every suite test and each deselection with
  its reason. `tests/test_suite_pins.py` checks the lists against the fetched
  suite, and fails when a new graphiti file takes `graph_driver`.
* 🚨 With `AGE_REQUIRED` set, the run fails unless all 69 tests pass and none
  skips. Run the whole suite when you set it.

## The plan gate

`tests/test_plans.py` calls every public method of the 11 operation objects on
a seeded group graph with 1,000
filler rows on each label. It records each statement at the one place the
driver sends SQL. Then it asks PostgreSQL for the plan of exactly that
statement with its parameters. With sequential scans, hash joins and merge
joins disabled, the plan must have no disabled node. Every scan of a label
table must carry an `Index Cond`, a `Recheck Cond` or an `Order By`.

* A census fails when a method of an operation object is missing from the
  workload.
* Three calls delete or read a whole graph by design, and two calls drop and
  create the indexes. They are listed by name, and their plans are not
  checked.
* graphiti's reviewed texts on the generic path get the same check, with the
  parameters that graphiti sends. The `get_status` count reads the whole graph
  by design.
* An unlabeled pattern also reads AGE's default-label tables. Every statement
  of the driver writes a labeled row, so the test asserts that these tables
  stay empty.

## Testing

### Local

Make a virtual environment, fetch the graphiti suite, and run the server-free
tests:

```sh
uv venv --python 3.13 .venv
uv pip install --python .venv/bin/python -e '.[test]'
ci/fetch-graphiti-suite.sh
.venv/bin/pytest -m "not integration"
```

Start the production image with AGE mounted, as CI does. The image digest is
amd64 only. On an arm64 laptop, keep the amd64 AGE package and run the image
in emulation with `DOCKER_PLATFORM=linux/amd64`:

```sh
ci/fetch-age.sh .ci-age
DOCKER_PLATFORM=linux/amd64 AGE_CONTAINER=graphiti-age AGE_PORT=55435 \
  ci/start-postgres.sh .ci-age
AGE_PORT=55435 AGE_REQUIRED=1 .venv/bin/pytest -m integration
AGE_PORT=55435 AGE_REQUIRED=1 .venv/bin/pytest -v suite/test_shadow.py \
  $(sed -n "s|^    'tests/\(.*\.py\)',$|suite/tests/\1|p" suite/suite_census.py | sort -u)
```

### CI

* The `surface` job runs the server-free tests: the census of the operation
  objects, the generic-path guard and the suite census.
* The `contract` job runs graphiti's suite and the integration tests on the
  production image digest, as uid 999 with its `PGDATA` and command. AGE is
  mounted read-only, and the tests connect as a non-superuser graph role.
  `AGE_REQUIRED=1` turns an absent server into a failure, not a skip.
* The `age-source` workflow proves that the pinned PGDG package is the ASF
  1.8.0 release (`ci/verify-age-source.sh`). It runs when a pin changes.

### Pins

The pins are in `pyproject.toml` (graphiti-core for the tests) and
`ci/pins.env` (the PostgreSQL image, the AGE package, and graphiti's source
tarball). `tests/test_suite_pins.py` fails when the installed graphiti-core is
not the commit `GRAPHITI_REF` of `ci/pins.env`, or when the test extra names
another commit.

⚠ PGDG moves superseded packages from `apt.postgresql.org` to
`apt-archive.postgresql.org`. If `ci/fetch-age.sh` fails with a 404, point
`AGE_DEB_URL` at the archive; the sha256 pin stays.
