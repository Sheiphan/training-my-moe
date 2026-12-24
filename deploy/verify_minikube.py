#!/usr/bin/env python
"""Run `deploy/k8s/` on a local minikube and observe what Kubernetes does with it (inference spec task 23, Requirement 13.4; journal 064).

    docker build -f <a Dockerfile> -t qwenmoe-serve:cputest .          # see "the image" below
    minikube start --keep-context && minikube image load qwenmoe-serve:cputest
    uv run python deploy/verify_minikube.py --model-dir <dir with model.pt and tokenizer.json> --out runs/infer_bench/capacity/k8s.json

**It only ever talks to a cluster whose API server is on this machine.** The named context (default `minikube`) is resolved and
refused unless its server is 127.0.0.1 or localhost; every `kubectl` call passes `--context`; the current context is never read
or changed. Everything is created in one namespace (`qwenmoe-verify`), which is deleted at the end unless `--keep`.

**What is patched, and why it still tests the manifests.** Only what a laptop cannot provide: the image (a CPU build, no GPU), `--device=cpu`,
the resource requests (no `nvidia.com/gpu`), `OMP_NUM_THREADS=1` (CPU pods sharing one VM) and the volume (a hostPath with a tiny
checkpoint instead of the PVC). The replica
count is the committed 3 (an earlier version patched it to 2, and the autoscaler's `minReplicas: 3` rightly scaled it back). Probes, lifecycle hook, termination grace, rollout strategy, every other serving flag, the Service and the
PodDisruptionBudget are the committed files. A scenario that changes one of those on purpose (the short-drain control) says so.

**The image.** Not necessarily `deploy/Dockerfile`'s 8.57 GB CUDA image. Journal 064 used the same code, user, workdir and
exec-form entrypoint over the CPU build of torch; the runtime behaviour observed here does not depend on CUDA, and says nothing
about it.

Scenarios: (1) first rollout through the startup probe; (2) rolling update with streams in flight and short requests arriving;
(3) the same with a 1 s drain grace, a control that must cut streams (if it does not, scenario 2 proves nothing); (4) deleting
a pod with streams in flight; (5) a whole process frozen (SIGSTOP from the node): readiness, liveness and how long replacement
takes; (6) evictions against the PodDisruptionBudget; (7) the autoscaler, which has no metrics adapter here.
"""
from __future__ import annotations

import argparse
import copy
import json
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import urlparse

import yaml

ROOT = Path(__file__).resolve().parents[1]
K8S = ROOT / "deploy" / "k8s"
NS = "qwenmoe-verify"
NAME = "qwenmoe-serve"
PROBE_EVERY = 1.0                                       # seconds between short requests during a scenario
SCENARIOS = ["rolling_update", "rolling_update_drain_grace_1s", "pod_delete", "frozen_process", "evictions", "autoscaler"]

# runs inside the client pod: N long streams started together, and (optionally) a short request every `probe_every` seconds meanwhile
CLIENT = r'''
import http.client, json, sys, threading, time
a = json.loads(sys.argv[1])
out = {"long": [], "probe": []}
t0 = time.time()
def req(max_tokens, kind):
    r = {"start_s": round(time.time() - t0, 2), "status": 0, "finish_reason": None, "events": 0, "error": None}
    try:
        c = http.client.HTTPConnection("qwenmoe-serve", 80, timeout=a["timeout"])
        c.request("POST", "/v1/completions", body=json.dumps({"prompt": "the quick brown fox", "max_tokens": max_tokens, "stream": True}),
                  headers={"Content-Type": "application/json"})
        resp = c.getresponse()
        r["status"] = resp.status
        if resp.status == 200:
            for line in resp:
                if line.startswith(b"data: ") and not line.startswith(b"data: [DONE]"):
                    o = json.loads(line[6:])
                    if "error" in o:
                        r["error"] = o["error"]["message"]; continue
                    r["events"] += 1
                    r["finish_reason"] = o["choices"][0]["finish_reason"] or r["finish_reason"]
        c.close()
    except Exception as exc:
        r["error"] = repr(exc)
    r["seconds"] = round(time.time() - t0 - r["start_s"], 2)
    out[kind].append(r)
longs = [threading.Thread(target=req, args=(a["max_tokens"], "long")) for _ in range(a["n_long"])]
[t.start() for t in longs]
shorts = []
end = time.time() + a["probe_s"]
while time.time() < end:
    t = threading.Thread(target=req, args=(4, "probe")); t.start(); shorts.append(t)
    time.sleep(a["probe_every"])
[t.join() for t in longs + shorts]
print(json.dumps(out))
'''


class Kube:
    def __init__(self, context: str):
        cfg = json.loads(subprocess.run(["kubectl", "config", "view", "-o", "json"], capture_output=True, text=True, check=True).stdout)
        ctx = next((c["context"] for c in cfg.get("contexts") or [] if c["name"] == context), None)
        if ctx is None:
            raise SystemExit(f"no kube context named {context!r}")
        server = next(c["cluster"]["server"] for c in cfg["clusters"] if c["name"] == ctx["cluster"])
        if urlparse(server).hostname not in ("127.0.0.1", "localhost"):
            raise SystemExit(f"refusing: context {context!r} points at {server}, which is not on this machine")
        self.context = context

    def __call__(self, *args: str, stdin: str | None = None, check: bool = True, timeout: float = 600, namespaced: bool = True) -> str:
        cmd = ["kubectl", "--context", self.context] + (["-n", NS] if namespaced else []) + list(args)
        r = subprocess.run(cmd, input=stdin, capture_output=True, text=True, timeout=timeout)
        if check and r.returncode:
            raise RuntimeError(f"{' '.join(cmd)}\n{r.stderr}")
        return r.stdout if r.returncode == 0 else r.stdout + r.stderr

    def popen(self, *args: str, **kw) -> subprocess.Popen:
        return subprocess.Popen(["kubectl", "--context", self.context, "-n", NS, *args], text=True, **kw)

    def pods(self) -> list[dict]:
        items = json.loads(self("get", "pods", "-l", f"app={NAME}", "-o", "json"))["items"]
        out = []
        for p in items:
            st = (p["status"].get("containerStatuses") or [{}])[0]
            out.append({"name": p["metadata"]["name"], "ready": bool(st.get("ready")), "restarts": st.get("restartCount", 0),
                        "container_id": st.get("containerID", ""), "terminating": "deletionTimestamp" in p["metadata"]})
        return out

    def ready_endpoints(self) -> int:
        slices = json.loads(self("get", "endpointslices", "-l", f"kubernetes.io/service-name={NAME}", "-o", "json"))["items"]
        return sum(1 for s in slices for e in (s.get("endpoints") or []) if e.get("conditions", {}).get("ready"))


def deployment_variant(image: str, extra_args: dict[str, str] | None = None) -> str:
    d = yaml.safe_load((K8S / "deployment.yaml").read_text())
    pod = d["spec"]["template"]["spec"]
    c = pod["containers"][0]
    args = {a.split("=", 1)[0]: a.split("=", 1)[1] for a in c["args"]}
    args.update({"--device": "cpu", **(extra_args or {})})
    c["args"] = [f"{k}={v}" for k, v in args.items()]
    c["image"], c["imagePullPolicy"] = image, "Never"
    c["env"] = [{"name": "OMP_NUM_THREADS", "value": "1"}]     # several CPU pods on one VM: torch's default (all cores each) thrashes
    c["resources"] = {"requests": {"cpu": "250m", "memory": "512Mi"}, "limits": {"memory": "2Gi"}}
    pod["volumes"] = [{"name": "model", "hostPath": {"path": "/models", "type": "Directory"}}]
    return yaml.safe_dump(d, sort_keys=False)


def rollout(k: Kube, timeout: str = "400s") -> float:
    t = time.time()
    k("rollout", "status", f"deployment/{NAME}", f"--timeout={timeout}")
    return round(time.time() - t, 1)


REPLICAS = yaml.safe_load((K8S / "deployment.yaml").read_text())["spec"]["replicas"]


def settle(k: Kube, replicas: int = REPLICAS, timeout: float = 400) -> None:
    """Wait until exactly `replicas` pods exist, all ready and none terminating: a scenario must not start on the last one's leftovers."""
    end = time.time() + timeout
    while time.time() < end:
        pods = k.pods()
        if len(pods) == replicas and all(p["ready"] and not p["terminating"] for p in pods) and k.ready_endpoints() == replicas:
            return
        time.sleep(2)
    raise RuntimeError(f"the deployment did not settle: {k.pods()}")


def client(k: Kube, **a) -> subprocess.Popen:
    spec = {"n_long": 4, "max_tokens": 1000, "probe_s": 0, "probe_every": 0.5, "timeout": 200, **a}
    return k.popen("exec", "qwenmoe-client", "--", "python", "-c", CLIENT, json.dumps(spec), stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def result(proc: subprocess.Popen, timeout: float = 500) -> dict:
    out, err = proc.communicate(timeout=timeout)
    if proc.returncode:
        raise RuntimeError(f"client failed: {err[-1500:]}")
    return json.loads(out.strip().splitlines()[-1])


def digest(r: dict) -> dict:
    def count(rows, f):
        c: dict = {}
        for row in rows:
            key = str(f(row))
            c[key] = c.get(key, 0) + 1
        return c
    longs, probes = r["long"], r["probe"]
    return {"long_n": len(longs), "long_finish": count(longs, lambda x: x["finish_reason"] if x["status"] == 200 else x["status"]),
            "long_errors": [x["error"] for x in longs if x["error"]][:4],
            "long_seconds": [x["seconds"] for x in longs], "long_events": [x["events"] for x in longs],
            "probe_n": len(probes), "probe_status": count(probes, lambda x: x["status"]),
            "probe_ok": sum(1 for x in probes if x["status"] == 200 and x["finish_reason"] == "length" and not x["error"]),
            "probe_errors": sorted({x["error"][:120] for x in probes if x["error"]})[:4]}


def follow_logs(k: Kube, pods: list[dict], tmp: Path) -> list[tuple[str, subprocess.Popen, Path]]:
    out = []
    for p in pods:
        path = tmp / f"{p['name']}.log"
        out.append((p["name"], k.popen("logs", "-f", p["name"], stdout=path.open("w"), stderr=subprocess.STDOUT), path))
    return out


def drain_lines(followers) -> dict:
    out = {}
    for name, proc, path in followers:
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
        out[name] = [ln for ln in path.read_text().splitlines() if ln.startswith(("draining", "stopped"))]
    return out


def restart_with_traffic(k: Kube, tmp: Path, max_tokens: int, probe_s: float) -> dict:
    old = k.pods()
    logs = follow_logs(k, old, tmp)
    proc = client(k, n_long=4, max_tokens=max_tokens, probe_s=probe_s, probe_every=PROBE_EVERY)
    time.sleep(4)                                                    # let the long streams be admitted and running
    t = time.time()
    k("rollout", "restart", f"deployment/{NAME}")
    status = k.popen("rollout", "status", f"deployment/{NAME}", "--timeout=400s", stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    fewest = k.ready_endpoints()
    while status.poll() is None:                                     # the fewest pods the Service could route to while rolling
        fewest = min(fewest, k.ready_endpoints())
        time.sleep(0.5)
    if status.returncode:
        raise RuntimeError(status.stderr.read())
    rolled = round(time.time() - t, 1)
    r = result(proc)
    settle(k)
    return {**digest(r), "rollout_s": rolled, "fewest_ready_endpoints": fewest, "old_pod_logs": drain_lines(logs)}


def events(k: Kube) -> list[str]:
    items = json.loads(k("get", "events", "-o", "json"))["items"]
    return [f"{e.get('reason')}: {e.get('message', '')[:140]} (x{e.get('count', 1)})" for e in items]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--context", default="minikube")
    p.add_argument("--image", default="qwenmoe-serve:cputest")
    p.add_argument("--model-dir", type=Path, required=True, help="model.pt and tokenizer.json (the checkpoint's tokenizer path must be /models/tokenizer.json)")
    p.add_argument("--stream-seconds", type=float, default=25.0, help="how long a long stream should run, so that it is in flight at SIGTERM")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--keep", action="store_true")
    p.add_argument("--only", nargs="+", choices=SCENARIOS, default=None, help="run just these (the first rollout always runs)")
    args = p.parse_args(argv)
    k = Kube(args.context)
    tmp = Path(__import__("tempfile").mkdtemp(prefix="qwenmoe-k8s-"))
    res: dict = {"context": args.context, "image": args.image, "kubernetes": json.loads(k("version", "-o", "json", namespaced=False))["serverVersion"]["gitVersion"]}

    def want(name: str) -> bool:
        return args.only is None or name in args.only

    def say(name: str) -> None:
        print(f"{name}: {json.dumps(res[name])[:900]}", flush=True)
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(res, indent=2) + "\n")

    subprocess.run(["minikube", "-p", args.context, "ssh", "--", "sudo mkdir -p /models && sudo chmod 755 /models"], check=True, capture_output=True)
    for f in ("model.pt", "tokenizer.json"):
        subprocess.run(["minikube", "-p", args.context, "cp", str(args.model_dir / f), f"{args.context}:/models/{f}"], check=True, capture_output=True)
    subprocess.run(["minikube", "-p", args.context, "ssh", "--", "sudo chmod -R a+rX /models"], check=True, capture_output=True)

    k("create", "namespace", NS, namespaced=False)
    try:
        # 1. first rollout, through the startup probe
        t = time.time()
        k("apply", "-f", "-", stdin=deployment_variant(args.image))
        for f in ("service.yaml", "pdb.yaml", "hpa.yaml"):
            k("apply", "-f", str(K8S / f))
        k("run", "qwenmoe-client", f"--image={args.image}", "--image-pull-policy=Never", "--restart=Never", "--command", "--", "sleep", "7200")
        rollout(k)
        k("wait", "--for=condition=Ready", "pod/qwenmoe-client", "--timeout=120s")
        settle(k)
        res["first_rollout"] = {"seconds_to_ready": round(time.time() - t, 1), "pods": [{k_: v for k_, v in q.items() if k_ != "container_id"} for q in k.pods()],
                                "ready_endpoints": k.ready_endpoints(), "events": [e for e in events(k) if "probe" in e.lower()][:6]}
        say("first_rollout")

        if any(map(want, ("rolling_update", "rolling_update_drain_grace_1s", "pod_delete"))):
            # how long is a token under the scenarios' own load (4 long streams plus short requests)?  Sizes the long streams: a
            # calibration on an idle pod made "30 s" streams that ran for minutes once the rollout and the probes competed for the CPU.
            cal = result(client(k, n_long=4, max_tokens=150, probe_s=15, probe_every=PROBE_EVERY))["long"]
            per = max(c["seconds"] / max(c["events"], 1) for c in cal)
            max_tokens = max(20, min(1900, int(args.stream_seconds / per)))
            res["calibration"] = {"events": [c["events"] for c in cal], "seconds": [c["seconds"] for c in cal], "worst_ms_per_token": round(per * 1000, 2),
                                  "long_max_tokens": max_tokens, "finish_reasons": [c["finish_reason"] for c in cal]}
            say("calibration")

        if want("rolling_update"):
            # 2. rolling update under load
            res["rolling_update"] = restart_with_traffic(k, tmp, max_tokens, probe_s=args.stream_seconds + 30)
            say("rolling_update")

        if want("rolling_update_drain_grace_1s"):
            # 3. control: the same with a drain grace too short for the streams
            k("apply", "-f", "-", stdin=deployment_variant(args.image, {"--drain-grace-s": "1"}))
            rollout(k)
            settle(k)
            res["rolling_update_drain_grace_1s"] = restart_with_traffic(k, tmp, max_tokens, probe_s=args.stream_seconds + 30)
            say("rolling_update_drain_grace_1s")
            k("apply", "-f", "-", stdin=deployment_variant(args.image))
            rollout(k)
            settle(k)

        if want("pod_delete"):
            # 4. delete a pod with streams in flight
            pods = k.pods()
            logs = follow_logs(k, pods, tmp)
            proc = client(k, n_long=6, max_tokens=max_tokens)
            time.sleep(4)
            t = time.time()
            k("delete", "pod", pods[0]["name"], "--wait=true")
            gone = round(time.time() - t, 1)
            r = digest(result(proc))
            settle(k)
            res["pod_delete"] = {**r, "deleted": pods[0]["name"], "delete_took_s": gone, "logs": drain_lines(logs)}
            say("pod_delete")

        if want("frozen_process"):
            # 5. a frozen process: SIGSTOP from the node (a process cannot be stopped from inside its own pid namespace)
            victim = k.pods()[0]
            cid = victim["container_id"].split("//")[-1]
            pid = subprocess.run(["minikube", "-p", args.context, "ssh", "--", f"sudo crictl inspect -o go-template --template '{{{{.info.pid}}}}' {cid}"],
                                 capture_output=True, text=True, check=True).stdout.strip()
            subprocess.run(["minikube", "-p", args.context, "ssh", "--", f"sudo kill -STOP {pid}"], check=True, capture_output=True)
            t = time.time()
            timeline: dict = {}
            while time.time() - t < 300:
                now = round(time.time() - t, 1)
                cur = next((q for q in k.pods() if q["name"] == victim["name"]), None)
                eps = k.ready_endpoints()
                if eps < REPLICAS and "left_endpoints_s" not in timeline:
                    timeline["left_endpoints_s"] = now
                if cur and cur["restarts"] > victim["restarts"] and "restarted_s" not in timeline:
                    timeline["restarted_s"] = now
                if cur and cur["restarts"] > victim["restarts"] and cur["ready"] and eps == REPLICAS:
                    timeline["ready_again_s"] = now
                    break
                time.sleep(1)
            res["frozen_process"] = {**timeline, "pid": pid,
                                     "events": [e for e in events(k) if e.startswith(("Unhealthy: Liveness", "Unhealthy: Readiness", "Killing"))][-6:]}
            say("frozen_process")
            settle(k)

        if want("evictions"):
            # 6. two evictions in a row against a PodDisruptionBudget of maxUnavailable 1
            evictions = []
            for q in k.pods():
                body = json.dumps({"apiVersion": "policy/v1", "kind": "Eviction", "metadata": {"name": q["name"], "namespace": NS}})
                out = k("create", "--raw", f"/api/v1/namespaces/{NS}/pods/{q['name']}/eviction", "-f", "-", stdin=body, check=False, namespaced=False)
                evictions.append({"pod": q["name"], "refused": "disruption budget" in out, "reply": out.strip()[:160]})
            res["evictions"] = evictions
            say("evictions")
            settle(k)

        if want("autoscaler"):
            # 7. the autoscaler has no custom-metrics adapter here
            time.sleep(30)
            h = json.loads(k("get", "hpa", NAME, "-o", "json"))
            res["autoscaler"] = {"conditions": [f"{c['type']}={c['status']}: {c.get('message', '')[:140]}" for c in h["status"].get("conditions", [])],
                                 "current_replicas": h["status"].get("currentReplicas")}
            say("autoscaler")
        res["restarts_at_end"] = {q["name"]: q["restarts"] for q in k.pods()}
        say("restarts_at_end")
    finally:
        if not args.keep:
            k("delete", "namespace", NS, "--wait=true", namespaced=False, check=False)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
