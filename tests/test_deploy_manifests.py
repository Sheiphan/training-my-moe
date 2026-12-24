"""The deployment spec (inference spec task 23, Requirement 13.4; journal 064).

`deploy/verify_minikube.py` runs these files on a laptop cluster (slow, needs Docker and minikube, so it is not part of the suite).
What can be checked offline, on every run, is checked here: that they parse, that every
flag in the container args is one `scripts/serve.py` accepts and parses to the `ServeConfig` the manifest's comments describe,
that every metric an alert or the autoscaler names is one the server's `/metrics` page really exposes, and that the numbers
that must agree with each other (the drain grace and the termination grace; the startup window and a model load) do.
A test that only said "valid YAML" would pass for a manifest that kills every pod during a rolling update.
"""
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

from qwenmoe.infer.metrics import ServerMetrics  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
K8S = ROOT / "deploy" / "k8s"


def load(name):
    docs = list(yaml.safe_load_all((K8S / name).read_text()))
    assert len(docs) == 1
    return docs[0]


@pytest.fixture(scope="module")
def deployment():
    return load("deployment.yaml")


@pytest.fixture(scope="module")
def container(deployment):
    cs = deployment["spec"]["template"]["spec"]["containers"]
    assert len(cs) == 1
    return cs[0]


def serve_args(container):
    from scripts.serve import build_parser, serve_config

    args = build_parser().parse_args(container["args"])
    return args, serve_config(args)


def exposed_series():
    """Every series name the real /metrics page can emit, including the histogram suffixes."""
    names = set()
    for line in ServerMetrics().render().splitlines():
        if line.startswith("# TYPE "):
            _, _, name, kind = line.split()
            names.add(name)
            if kind == "histogram":
                names |= {name + s for s in ("_bucket", "_sum", "_count")}
    return names


def test_every_manifest_parses_and_has_the_right_kind():
    kinds = {f.name: load(f.name)["kind"] for f in K8S.glob("*.yaml")}
    assert kinds == {"deployment.yaml": "Deployment", "service.yaml": "Service", "pdb.yaml": "PodDisruptionBudget",
                     "hpa.yaml": "HorizontalPodAutoscaler", "prometheus-rules.yaml": "PrometheusRule"}


def test_the_container_args_are_flags_serve_py_accepts_and_mean_what_the_comments_say(container):
    args, sc = serve_args(container)
    assert str(args.checkpoint) == "/models/model.pt" and args.device == "cuda"
    assert sc.host == "0.0.0.0" and sc.port == container["ports"][0]["containerPort"]     # reachable from outside the pod, on the port the probes use
    assert sc.stall_timeout_s is not None                                                  # the watchdog is on: a wedged step is otherwise invisible
    assert sc.drain_grace_s > 0 and sc.socket_timeout_s > 0 and sc.request_timeout_s > 0


def test_the_three_probes_ask_three_different_questions(container):
    start, live, ready = (container[k]["httpGet"]["path"] for k in ("startupProbe", "livenessProbe", "readinessProbe"))
    assert (start, live, ready) == ("/readyz", "/healthz", "/readyz")
    assert live != ready                                    # liveness restarts the pod, readiness only removes it from traffic: they must differ
    for k in ("startupProbe", "livenessProbe", "readinessProbe"):
        assert container[k]["httpGet"]["port"] == container["ports"][0]["name"]


def test_the_startup_window_covers_a_slow_model_load_and_liveness_does_not_run_inside_it(container):
    sp = container["startupProbe"]
    window = sp["periodSeconds"] * sp["failureThreshold"]
    assert window >= 600                                    # minutes, not seconds: a large checkpoint over a network volume
    lp = container["livenessProbe"]
    assert lp["periodSeconds"] * lp["failureThreshold"] < window     # once started, a dead engine is noticed far faster than a load is allowed


def test_the_watchdog_fires_before_liveness_gives_up_and_the_probe_can_see_it(container):
    _, sc = serve_args(container)
    lp = container["livenessProbe"]
    assert sc.stall_timeout_s <= lp["periodSeconds"] * lp["failureThreshold"] * 2     # a stall is reported within the order of the liveness window
    assert lp["timeoutSeconds"] < lp["periodSeconds"]


def test_a_container_killed_by_a_probe_does_not_get_the_drain_grace(deployment, container):
    """Observed on minikube (journal 064): a frozen process was restarted only after 124 s, because a liveness kill uses the pod's
    termination grace, which is sized for draining healthy streams. A probe-level grace overrides it; a pod failing liveness or
    startup has nothing to drain."""
    pod_grace = deployment["spec"]["template"]["spec"]["terminationGracePeriodSeconds"]
    pre_stop = int(container["lifecycle"]["preStop"]["exec"]["command"][1])
    for probe in ("livenessProbe", "startupProbe"):
        g = container[probe]["terminationGracePeriodSeconds"]
        assert pre_stop < g <= 15 < pod_grace, (probe, g)                # long enough for the preStop pause, far short of the drain
    assert "terminationGracePeriodSeconds" not in container["readinessProbe"]   # readiness never kills, and the API rejects the field there


def test_readiness_leaves_the_endpoints_at_the_first_failure(container):
    rp = container["readinessProbe"]
    assert rp["failureThreshold"] == 1 and rp["periodSeconds"] <= 5    # draining and stalls must stop traffic quickly


def test_a_rolling_update_never_drops_below_the_serving_capacity_and_lets_streams_finish(deployment, container):
    ro = deployment["spec"]["strategy"]["rollingUpdate"]
    assert deployment["spec"]["strategy"]["type"] == "RollingUpdate" and ro["maxUnavailable"] == 0 and ro["maxSurge"] >= 1
    _, sc = serve_args(container)
    pod = deployment["spec"]["template"]["spec"]
    pre_stop = int(container["lifecycle"]["preStop"]["exec"]["command"][1])
    # SIGTERM arrives after the preStop pause; the drain then needs its grace; the pod must be allowed to live through both
    assert pod["terminationGracePeriodSeconds"] >= pre_stop + sc.drain_grace_s + 10


def test_the_pod_disruption_budget_allows_one_replica_at_a_time():
    pdb = load("pdb.yaml")
    assert pdb["spec"]["maxUnavailable"] == 1 and pdb["spec"]["selector"] == load("deployment.yaml")["spec"]["selector"]


def test_the_service_selects_the_deployments_pods_and_targets_the_named_port(deployment):
    svc = load("service.yaml")
    assert svc["spec"]["selector"] == deployment["spec"]["selector"]["matchLabels"]
    assert svc["spec"]["ports"][0]["targetPort"] == deployment["spec"]["template"]["spec"]["containers"][0]["ports"][0]["name"]


def test_autoscaling_is_on_queue_depth_not_cpu():
    hpa = load("hpa.yaml")
    metrics = hpa["spec"]["metrics"]
    assert not any(m["type"] == "Resource" for m in metrics)                              # no cpu / memory utilisation target
    names = {m["pods"]["metric"]["name"] for m in metrics if m["type"] == "Pods"}
    assert names == {"qwenmoe_queue_depth"} and names <= exposed_series()
    assert hpa["spec"]["scaleTargetRef"]["name"] == load("deployment.yaml")["metadata"]["name"]
    assert hpa["spec"]["minReplicas"] <= load("deployment.yaml")["spec"]["replicas"] <= hpa["spec"]["maxReplicas"]
    b = hpa["spec"]["behavior"]
    assert b["scaleDown"]["stabilizationWindowSeconds"] > b["scaleUp"]["stabilizationWindowSeconds"]     # slow to remove: a new replica takes minutes to load


def test_every_metric_an_alert_names_exists_on_the_metrics_page():
    import re

    rules = load("prometheus-rules.yaml")["spec"]["groups"][0]["rules"]
    assert len(rules) >= 6
    exposed = exposed_series()
    for r in rules:
        used = set(re.findall(r"\bqwenmoe_[a-z_]+", r["expr"]))
        assert used and used <= exposed, (r["alert"], sorted(used - exposed))
        assert r["annotations"]["runbook"].startswith("docs/runbook-inference-serving.md#")


def test_every_runbook_anchor_an_alert_points_at_exists():
    import re

    text = (ROOT / "docs" / "runbook-inference-serving.md").read_text()
    anchors = {re.sub(r"[^a-z0-9 -]", "", h.lower()).strip().replace(" ", "-") for h in re.findall(r"^#+\s+(.*)$", text, re.M)}
    for r in load("prometheus-rules.yaml")["spec"]["groups"][0]["rules"]:
        assert r["annotations"]["runbook"].split("#")[1] in anchors, r["alert"]


def test_the_dockerfile_runs_serve_py_as_pid_one_so_sigterm_reaches_the_drain():
    text = (ROOT / "deploy" / "Dockerfile").read_text()
    assert 'ENTRYPOINT ["python", "scripts/serve.py"]' in text         # exec form: no shell between the signal and the process
    assert "USER serve" in text and "--no-dev" in text
    assert "checkpoint" in text.lower()                                 # and says why the weights are mounted, not baked in


def test_the_dockerfile_copies_every_file_the_project_install_reads():
    """Found by building the image: `uv sync` installs the project, hatchling reads the readme named in pyproject.toml, and the
    first Dockerfile never copied it. `docker build --check` lints; it does not run the install."""
    import re
    import tomllib

    text = (ROOT / "deploy" / "Dockerfile").read_text()
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())
    readme = project["project"]["readme"]
    copied = {tok for m in re.findall(r"^COPY\s+(?!--from)(.+)$", text, re.M) for tok in m.split()[:-1]}
    assert readme in copied, (readme, copied)
    for pkg in project["tool"]["hatch"]["build"]["targets"]["wheel"]["packages"]:
        assert any(c.rstrip("/") == pkg for c in copied), (pkg, copied)             # the packages the wheel includes are in the image
