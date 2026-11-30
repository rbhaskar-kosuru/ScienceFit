"""Every GitHub Actions workflow must be valid YAML with the basics GitHub needs, so a broken file fails here
before it fails on GitHub (PR #15: an unquoted ': ' in a step name stopped CI from running at all)."""
from pathlib import Path

import pytest
import yaml

WORKFLOWS = sorted((Path(__file__).resolve().parents[1] / ".github" / "workflows").glob("*.y*ml"))


def test_there_is_a_workflow():
    assert WORKFLOWS


@pytest.mark.parametrize("path", WORKFLOWS, ids=lambda p: p.name)
def test_workflow_parses_and_has_jobs_with_runner_and_steps(path):
    doc = yaml.safe_load(path.read_text())  # raises on e.g. an unquoted ": " inside a value
    assert isinstance(doc, dict), f"{path.name}: top level is not a mapping"
    jobs = doc.get("jobs")
    assert isinstance(jobs, dict) and jobs, f"{path.name}: no jobs"
    for name, job in jobs.items():
        assert isinstance(job, dict), f"{path.name}: job {name} is not a mapping"
        assert job.get("runs-on"), f"{path.name}: job {name} has no runs-on"
        steps = job.get("steps")
        assert isinstance(steps, list) and steps, f"{path.name}: job {name} has no steps"
        for i, step in enumerate(steps):
            assert isinstance(step, dict) and ("uses" in step or "run" in step), \
                f"{path.name}: job {name} step {i + 1} has neither uses nor run"
