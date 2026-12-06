"""Docker files (no Docker needed): compose parses and holds no key, .dockerignore keeps .env and data out of the
image, the Dockerfile bakes the models in. And src.migrate on small in-memory collections: vectors, payloads and
alias copied, re-runs safe, stale points removed."""
import re

import numpy as np
import pytest
import yaml
from qdrant_client import QdrantClient, models

from src import config, migrate
from src.store import StoreError, point_id
from tests.test_secrets import key_shaped

ROOT = config.ROOT
COMPOSE = ROOT / "docker-compose.yml"


# --- files ---


def test_compose_parses_and_wires_the_api_to_the_compose_qdrant():
    doc = yaml.safe_load(COMPOSE.read_text())
    qdrant, api = doc["services"]["qdrant"], doc["services"]["api"]
    assert re.fullmatch(r"qdrant/qdrant:v\d+\.\d+\.\d+", qdrant["image"])  # pinned, not latest
    assert any(str(v).endswith(":/qdrant/storage") for v in qdrant["volumes"]) and "qdrant_storage" in doc["volumes"]
    assert api["environment"]["QDRANT_URL"] == "http://qdrant:6333" and api["environment"]["QDRANT_API_KEY"] == ""
    assert api["depends_on"]["qdrant"]["condition"] == "service_healthy"
    assert [e["path"] for e in api["env_file"]] == [".env"]


def test_compose_qdrant_tag_matches_the_client_pin():
    client = re.search(r"^qdrant-client==(\d+\.\d+)\.", (ROOT / "requirements.txt").read_text(), re.M).group(1)
    image = yaml.safe_load(COMPOSE.read_text())["services"]["qdrant"]["image"]
    assert image.split(":v")[1].startswith(client + ".")


def test_compose_and_dockerfile_hold_no_key_shaped_strings():
    for path in (COMPOSE, ROOT / "Dockerfile"):
        lines = path.read_text().splitlines()
        assert [n for n, line in enumerate(lines, 1) if key_shaped(line)] == [], path.name
        assert not re.search(r"(API_KEY|SECRET|TOKEN|PASSWORD)\s*[:=]\s*\S*[A-Za-z0-9]{8,}", path.read_text()
                             .replace('QDRANT_API_KEY: ""', "")), path.name


def test_dockerignore_keeps_env_data_and_models_out():
    lines = {line.strip() for line in (ROOT / ".dockerignore").read_text().splitlines()}
    assert {".env", ".env.*", "!.env.example", "data/", ".cache/", "evals/runs/", "handoff/", ".git/", ".venv/"} <= lines


def test_dockerfile_matches_ci_python_bakes_models_and_runs_as_non_root():
    text = (ROOT / "Dockerfile").read_text()
    ci = yaml.safe_load((ROOT / ".github" / "workflows" / "tests.yml").read_text())
    ci_python = next(s["with"]["python-version"] for s in ci["jobs"]["pytest"]["steps"]
                     if s.get("uses", "").startswith("actions/setup-python"))
    assert re.search(rf"^FROM python:{re.escape(ci_python)}\.\d+-slim$", text, re.M)
    assert "TextEmbedding(config.EMBED_MODEL" in text and "TextCrossEncoder(config.RERANK_MODEL" in text
    assert "SparseTextEmbedding(config.SPARSE_MODEL" in text
    assert "HF_HUB_OFFLINE=1" in text and re.search(r"^USER app$", text, re.M) and "HEALTHCHECK" in text
    assert ".env" not in re.sub(r"#.*", "", text)  # never copied in


def pins(path):
    """Package names pinned in a requirements file (comments and -r lines skipped)."""
    lines = [re.sub(r"#.*", "", line).strip() for line in (ROOT / path).read_text().splitlines()]
    return {line.split("==")[0].lower() for line in lines if "==" in line}


def test_runtime_requirements_hold_only_what_the_api_needs():
    assert pins("requirements.txt") == {"qdrant-client", "fastembed", "numpy", "fastapi", "uvicorn", "pydantic",
                                        "requests", "python-dotenv"}


def test_dev_requirements_include_runtime_and_the_rest_with_no_overlap():
    dev = (ROOT / "requirements-dev.txt").read_text()
    assert re.search(r"^-r requirements\.txt$", dev, re.M)
    assert {"pypdf", "streamlit", "pytest", "httpx", "pyyaml"} <= pins("requirements-dev.txt")
    assert not pins("requirements.txt") & pins("requirements-dev.txt")


def test_dockerfile_installs_runtime_only_and_ci_installs_dev_and_checks():
    text = (ROOT / "Dockerfile").read_text()
    assert "pip install -r requirements.txt" in text and "requirements-dev" not in re.sub(r"#.*", "", text)
    steps = yaml.safe_load((ROOT / ".github" / "workflows" / "tests.yml").read_text())["jobs"]["pytest"]["steps"]
    setup = next(s for s in steps if s.get("uses", "").startswith("actions/setup-python"))
    assert set(setup["with"]["cache-dependency-path"].split()) == {"requirements.txt", "requirements-dev.txt"}
    install = next(s["run"] for s in steps if s.get("name") == "Install dependencies")
    assert "pip install -r requirements-dev.txt" in install and "pip check" in install


def test_healthcheck_start_period_covers_startup_model_loading():
    period = re.search(r"HEALTHCHECK .*--start-period=(\d+)s", (ROOT / "Dockerfile").read_text())
    assert period and int(period.group(1)) >= 60


# --- migration ---


DIM = 4


def collection(client, name, n, offset=0.0):
    client.create_collection(name, vectors_config=models.VectorParams(size=DIM, distance=models.Distance.COSINE))
    client.upsert(name, points=[models.PointStruct(id=point_id("p", i), vector=[i + 1.0 + offset, 2.0, 3.0, 4.0],
                                                   payload={"paper": "p", "chunk_index": i, "text": f"chunk {i}"})
                                for i in range(n)])


def alias(client, name, target):
    client.update_collection_aliases(change_aliases_operations=[models.CreateAliasOperation(
        create_alias=models.CreateAlias(collection_name=target, alias_name=name))])


@pytest.fixture
def source():
    client = QdrantClient(location=":memory:")
    collection(client, "c_v1__built", 7)
    alias(client, "c_v1", "c_v1__built")
    return client


def test_migration_copies_vectors_payloads_config_and_alias(source):
    target = QdrantClient(location=":memory:")
    report = migrate.migrate(source, target, alias="c_v1")
    assert report["ok"] and report["collection"] == "c_v1__built" and report["copied"] == 7
    assert (report["source_points"], report["target_points"], report["sampled"]) == (7, 7, 7)
    assert target.get_collection("c_v1__built").config.params.vectors.size == DIM
    assert [(a.alias_name, a.collection_name) for a in target.get_aliases().aliases] == [("c_v1", "c_v1__built")]
    pid = point_id("p", 3)
    a, b = source.retrieve("c_v1__built", [pid], with_vectors=True)[0], target.retrieve("c_v1", [pid], with_vectors=True)[0]
    assert a.payload == b.payload == {"paper": "p", "chunk_index": 3, "text": "chunk 3"}
    assert np.allclose(migrate._unit(a.vector), migrate._unit(b.vector))
    assert target.query_points("c_v1", query=[1.0, 2.0, 3.0, 4.0], limit=1).points[0].id == point_id("p", 0)


def test_migration_is_idempotent_and_removes_points_the_source_dropped(source):
    target = QdrantClient(location=":memory:")
    collection(target, "c_v1__built", 10, offset=5.0)  # an older, longer copy with different vectors
    alias(target, "c_v1", "c_v1__built")
    report = migrate.migrate(source, target, alias="c_v1")
    assert report["ok"] and report["deleted_stale"] == 3 and report["target_points"] == 7
    again = migrate.migrate(source, target, alias="c_v1")
    assert again["ok"] and again["deleted_stale"] == 0 and len(target.get_aliases().aliases) == 1


def test_migration_moves_the_alias_to_the_source_collection(source):
    target = QdrantClient(location=":memory:")
    collection(target, "c_v1__old", 2)
    alias(target, "c_v1", "c_v1__old")
    assert migrate.migrate(source, target, alias="c_v1")["ok"]
    assert [(a.alias_name, a.collection_name) for a in target.get_aliases().aliases] == [("c_v1", "c_v1__built")]


def test_verify_catches_a_changed_payload_or_vector(source):
    target = QdrantClient(location=":memory:")
    migrate.migrate(source, target, alias="c_v1")
    target.overwrite_payload("c_v1__built", payload={"paper": "p", "chunk_index": 0, "text": "edited"},
                             points=[point_id("p", 0)])
    report = migrate.verify(source, target, "c_v1__built", "c_v1")
    assert not report["ok"] and report["payload_mismatches"] == 1
    migrate.migrate(source, target, alias="c_v1")
    target.upsert("c_v1__built", points=[models.PointStruct(id=point_id("p", 1), vector=[9.0, 0.0, 0.0, 1.0],
                                                            payload={"paper": "p", "chunk_index": 1, "text": "chunk 1"})])
    report = migrate.verify(source, target, "c_v1__built", "c_v1")
    assert not report["ok"] and report["max_vector_diff"] > migrate.TOLERANCE


def test_migration_refuses_a_target_with_another_vector_size(source):
    target = QdrantClient(location=":memory:")
    target.create_collection("c_v1__built", vectors_config=models.VectorParams(size=8, distance=models.Distance.COSINE))
    with pytest.raises(StoreError, match="different vector config"):
        migrate.migrate(source, target, alias="c_v1")


def test_migration_of_a_missing_alias_names_it():
    with pytest.raises(StoreError, match="no collection or alias named nope"):
        migrate.migrate(QdrantClient(location=":memory:"), QdrantClient(location=":memory:"), alias="nope")
