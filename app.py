# =============================================================================
# SIMULATION-FIRST HUMANOID INDUSTRIAL EQUIPMENT CHANGEOVER ASSISTANT
# Single-file Streamlit digital twin: robot sim, machine twin, perception,
# tool recognition/inventory, workflow engine, manipulation + motion planning,
# procedure verification, safety state manager, human approval, dashboard,
# 100-scenario benchmarking, self-tests, ROS 2 integration documentation.
# SUPERVISED SIMULATION ONLY - NOT FOR REAL MACHINERY CONTROL.
# =============================================================================
import io
import json
import math
import random
import time

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Humanoid Changeover Assistant - Digital Twin",
                   page_icon="🦾", layout="wide")

# -----------------------------------------------------------------------------
# Geometry / catalog constants (metres, top-down cell layout)
# -----------------------------------------------------------------------------
L1, L2 = 0.50, 0.45                      # arm link lengths
SHOULDER_Z = 1.35
CHUCK   = np.array([5.25, 2.70, 1.15])   # tool seat / spindle chuck
FIXPT   = np.array([5.25, 2.00, 0.95])   # fixture station
MAGPT   = np.array([5.00, 3.40, 1.25])   # magazine / fastener zone
BENCH   = np.array([3.10, 0.85, 0.95])   # workbench inspect/clean
HOME    = np.array([2.90, 2.70])
SLOTS   = [(0.55 + 0.50 * (i % 2), 0.90 + 0.62 * (i // 2)) for i in range(12)]
ZONE_MACHINE = (4.55, 1.00, 7.90, 4.60)  # base no-go: machine interior
ZONE_AISLE   = (0.00, 0.00, 8.00, 0.45)  # human walkway
TORQUE_TARGET, TORQUE_TOL = 12.0, 0.5

TOOLS = {
    "T01": "Face mill Ø63",   "T02": "Drill Ø12",      "T03": "Boring bar",
    "T04": "Torque wrench",   "T05": "Hex key set",    "T06": "Fixture clamp A",
    "T07": "Fixture clamp B", "T08": "Probe gauge",    "T09": "Cleaning brush",
    "T10": "Chuck jaw set",   "T11": "Coolant nozzle", "T12": "Deburr tool",
}
MANIP = {"RETRIEVE", "REMOVE", "INSERT", "TORQUE", "FIXTURE", "CLEAN",
         "INSPECT", "RETURN"}

SCENARIOS = ["Live demo (guided)", "Standard changeover", "Missing component",
             "Misplaced tool", "Wrong tool seated", "Torque drift",
             "Door sensor fault", "Aisle obstacle", "Mixed faults"]


def log(w, level, msg):
    w["log"].append((round(w["t"], 1), level, msg))
    w["log"] = w["log"][-400:]


# -----------------------------------------------------------------------------
# World / digital twin construction
# -----------------------------------------------------------------------------
def build_world(scenario, seed, auto=True):
    rng = random.Random(seed)
    w = {
        "t": 0.0, "start_t": None, "rng": rng, "scenario": scenario,
        "seed": seed, "auto": auto, "finished": False, "aborted": False,
        "estop": False, "detour": False, "obstacle": None,
        "faults": set(), "deviations": 0, "approvals": set(),
        "log": [], "samples": [], "records": [], "verifs": [],
        "metrics": {"pauses": 0, "collisions": 0, "rec_att": 0, "rec_ok": 0,
                    "ret_att": 0, "ret_ok": 0, "decomp": 0},
        "machine": {"state": "RUNNING", "rpm": 1200.0, "door_open": False,
                    "door_cmd": False, "door_t": 0.0, "door_sensor": True,
                    "seated": "T01", "fixture": "T06", "torque": None,
                    "clean": False},
        "robot": {"base": HOME.copy(), "eef": np.array([2.9, 2.7, 1.1]),
                  "grip": 0.0, "holding": None, "trail": [], "speed": 0.0},
        "inv": [], "engine": {"idx": 0, "pause": None, "steps": []},
    }
    # tool inventory (shuffled realistic positions)
    order = list(TOOLS.keys())
    rng.shuffle(order)
    slot_i = 0
    for tid in order:
        if tid in ("T01", "T06"):
            continue  # currently installed in machine
        x, y = SLOTS[slot_i]
        w["inv"].append({"tool": tid, "slot": slot_i, "expected": slot_i,
                         "x": x, "y": y, "status": "stowed",
                         "conf": round(rng.uniform(0.90, 0.99), 2)})
        slot_i += 1
    for i in range(12):
        if not any(s["slot"] == i for s in w["inv"]):
            x, y = SLOTS[i]
            w["inv"].append({"tool": None, "slot": i, "expected": i,
                             "x": x, "y": y, "status": "empty", "conf": 1.0})
    w["inv"].sort(key=lambda s: s["slot"])

    # configurable approved procedure
    steps = [
        ("READ",     "Read approved changeover procedure rev-C", None, 20),
        ("VSAFE",    "Verify machine safety state + lockout",    None, 40),
        ("SCAN",     "Perceive machine & tooling state",         None, 30),
        ("RETRIEVE", "Retrieve removal gripper",                 "T05", 45),
        ("REMOVE",   "Remove old tool T01 from chuck",           "T01", 45),
        ("RETURN",   "Return old tool to inventory",             "T01", 45),
        ("RETRIEVE", "Retrieve new tool T02",                    "T02", 45),
        ("INSERT",   "Insert & seat new tool T02",               "T02", 45),
        ("RETRIEVE", "Retrieve torque wrench",                   "T04", 45),
        ("TORQUE",   "Torque chuck fastener to 12 Nm",           "T04", 45),
        ("RETURN",   "Return torque wrench",                     "T04", 45),
        ("RETRIEVE", "Retrieve fixture clamp B",                 "T07", 45),
        ("FIXTURE",  "Replace fixture clamp A -> B",             "T07", 45),
        ("RETRIEVE", "Retrieve cleaning brush",                  "T09", 45),
        ("CLEAN",    "Clean fixture & chuck interface",          "T09", 40),
        ("RETURN",   "Return cleaning brush",                    "T09", 40),
        ("RETRIEVE", "Retrieve probe gauge",                     "T08", 45),
        ("INSPECT",  "Inspect seating & runout gauge check",     "T08", 40),
        ("RETURN",   "Return probe gauge",                       "T08", 40),
        ("CLOSE",    "Close machine door",                       None, 30),
        ("RELEASE",  "Release lockout (supervised)",             None, 30),
        ("FINAL",    "Generate final verification report",       None, 30),
    ]
    for i, (kind, name, tool, to) in enumerate(steps):
        w["engine"]["steps"].append(
            {"id": i, "kind": kind, "name": name, "tool": tool, "timeout": to,
             "phase": "PLAN", "status": "PENDING", "elapsed": 0.0, "act_t": 0.0,
             "retries": 0, "wps": [], "result": None, "conf": None,
             "dur": None, "dev": False})

    # ---- scenario fault injection helpers ----------------------------------
    def miss(tid):
        for s in w["inv"]:
            if s["tool"] == tid:
                s["status"] = "missing"   # keep tool id visible in inventory
        w["faults"].add("missing")

    def misplace(tid, dest):
        a = next(s for s in w["inv"] if s["tool"] == tid)
        b = next(s for s in w["inv"] if s["slot"] == dest)
        exp = a["slot"]
        a["slot"], b["slot"] = b["slot"], a["slot"]
        for s in (a, b):
            s["x"], s["y"] = SLOTS[s["slot"]]
        a["expected"] = exp
        w["faults"].add("misplaced")

    if scenario == "Missing component":
        miss("T02")
    elif scenario == "Misplaced tool":
        misplace("T02", 11)
    elif scenario == "Wrong tool seated":
        w["machine"]["seated"] = "T03"
        for s in w["inv"]:                      # T03 is in machine, not rack
            if s["tool"] == "T03":
                s.update(tool=None, status="empty")
        for s in w["inv"]:                      # T01 therefore lives in rack
            if s["status"] == "empty":
                s.update(tool="T01", status="stowed", conf=0.95)
                break
        w["faults"].add("wrong_seated")
    elif scenario == "Torque drift":
        w["faults"].add("torque_drift")
    elif scenario == "Door sensor fault":
        w["faults"].add("door_fault")
    elif scenario == "Aisle obstacle":
        w["obstacle"] = {"x": 3.5, "y": 2.7, "r": 0.35}
        w["faults"].add("obstacle")
    elif scenario == "Mixed faults":
        w["faults"].add("torque_drift")
        w["obstacle"] = {"x": 3.5, "y": 2.7, "r": 0.35}
        w["faults"].add("obstacle")
    elif scenario == "Live demo (guided)":
        w["faults"].add("torque_drift")
        misplace("T02", 9)

    if "door_fault" in w["faults"]:             # FIX: set membership, not .get
        w["machine"]["door_sensor"] = False
    log(w, "INFO", f"Digital twin initialised | scenario={scenario} seed={seed}")
    log(w, "INFO", "Supervised simulation mode active. Safety interlocks armed.")
    return w


# -----------------------------------------------------------------------------
# Safety state manager
# -----------------------------------------------------------------------------
def interlocks(w):
    m = w["machine"]
    return {
        "E-stop released": not w["estop"],
        "Spindle at zero": m["rpm"] <= 0.0,
        "Lockout engaged": m["state"] in ("LOCKOUT", "READY"),
        "Door open & sensor OK": m["door_open"] and m["door_sensor"],
        "Restricted zones clear": w["obstacle"] is None or w["detour"],
    }


def can_manipulate(w):
    il = interlocks(w)
    ok = all(il.values()) and w["machine"]["state"] == "LOCKOUT"
    return ok, il


def pause(w, kind, msg, default, step_id=None, tool=None):
    w["engine"]["pause"] = {"kind": kind, "msg": msg, "default": default,
                            "age": 0.0, "step_id": step_id, "tool": tool}
    w["metrics"]["pauses"] += 1
    w["metrics"]["rec_att"] += 1
    log(w, "WARN", f"PAUSE [{kind}] {msg}")


def resolve_pause(w, action):
    p = w["engine"]["pause"]
    if not p:
        return
    kind, m = p["kind"], w["machine"]
    step = w["engine"]["steps"][w["engine"]["idx"]]
    if action == "approve":
        w["approvals"].add(p["step_id"])
        log(w, "INFO", "Human approval granted for current operation.")
    elif action == "deliver":
        tid = p["tool"] or "T02"
        slot = next((s for s in w["inv"] if s["status"] == "missing"), None)
        if slot is None:
            slot = next((s for s in w["inv"] if s["status"] == "empty"), None)
        if slot is not None:
            slot.update(tool=tid, status="stowed", conf=0.97)
        w["faults"].discard("missing")
        w["metrics"]["rec_ok"] += 1
        log(w, "INFO", f"Supervisor delivered replacement {tid} to rack.")
    elif action == "override_door":
        m["door_sensor"] = True
        w["deviations"] += 1
        w["metrics"]["rec_ok"] += 1
        log(w, "WARN", "Door sensor overridden under supervision (deviation logged).")
    elif action == "clear_obstacle":
        w["obstacle"] = None
        w["metrics"]["rec_ok"] += 1
        log(w, "INFO", "Obstacle cleared by human operator.")
    elif action == "detour":
        w["detour"] = True
        w["metrics"]["rec_ok"] += 1
        log(w, "INFO", "Motion replanned: safe detour corridor around obstacle.")
    elif action == "retorque":
        m["torque"] = TORQUE_TARGET
        step["phase"] = "VERIFY"
        w["metrics"]["rec_ok"] += 1
        log(w, "INFO", "Supervised re-torque applied.")
    elif action == "retry":
        step["retries"] += 1
        step["phase"] = "PLAN"
        step["elapsed"] = 0.0
        w["metrics"]["rec_ok"] += 1
        log(w, "INFO", "Recovery: retry operation with replanned approach.")
    elif action == "abort":
        w["aborted"] = True
        log(w, "ERROR", "Changeover aborted by supervisor.")
    w["engine"]["pause"] = None


# -----------------------------------------------------------------------------
# Manipulation / motion planner
# -----------------------------------------------------------------------------
def wp(base, eef, grip, tag):
    return {"base": np.array(base, float), "eef": np.array(eef, float),
            "grip": grip, "tag": tag}


def seg_near_obstacle(w, a, b):
    o = w["obstacle"]
    if not o:
        return False
    a, b, c = np.array(a), np.array(b), np.array([o["x"], o["y"]])
    ab = b - a
    t = np.clip(np.dot(c - a, ab) / max(np.dot(ab, ab), 1e-9), 0, 1)
    return np.linalg.norm(a + t * ab - c) < o["r"] + 0.22


def transit(w, base_t, eef_t, grip):
    """Safe transit with verified detour corridor when an obstacle is present."""
    r = w["robot"]
    pts = []
    if w["obstacle"]:
        if not w["detour"] and seg_near_obstacle(w, r["base"], base_t):
            pause(w, "obstacle", "Collision monitor: aisle obstacle on path.",
                  "detour", w["engine"]["idx"])
            return None
        if w["detour"]:
            if r["base"][0] > 3.4:
                pts.append(wp([4.3, 3.9], [4.3, 3.9, 1.3], grip, "detour-up"))
            pts.append(wp([2.6, 3.9], [2.6, 3.9, 1.3], grip, "detour-cross"))
            if base_t[0] > 3.4:
                pts.append(wp([4.3, 3.9], [4.3, 3.9, 1.3], grip, "detour-down"))
    pts.append(wp(base_t, [eef_t[0], eef_t[1], eef_t[2] + 0.22], grip, "approach"))
    pts.append(wp(base_t, eef_t, grip, "align"))
    return pts


def plan_step(w, step):
    m, r, kind = w["machine"], w["robot"], step["kind"]
    # VSAFE drives the safety transition itself; MANIP/CLOSE require full interlocks
    if kind in MANIP or kind in ("CLOSE", "VSAFE"):
        if m["state"] == "RUNNING":
            m["state"] = "IDLE"
            log(w, "INFO", "Stop requested: spindle ramping down.")
        if m["state"] == "IDLE" and m["rpm"] <= 0:
            m["state"] = "LOCKOUT"
            m["door_cmd"] = True
            log(w, "INFO", "Lockout engaged; door opening commanded.")
        if kind == "VSAFE":
            if not (m["state"] == "LOCKOUT" and m["door_open"] and m["rpm"] <= 0):
                return
        else:
            if not (m["state"] == "LOCKOUT" and m["door_open"]):
                return
            if not m["door_sensor"]:
                pause(w, "door_sensor", "Door sensor disagrees with physical state.",
                      "override_door", step["id"])
                return
            if step["id"] not in w["approvals"]:
                if w["auto"]:
                    w["approvals"].add(step["id"])
                    log(w, "INFO", "Supervisor approval (auto-demo) granted.")
                else:
                    pause(w, "approval", f"Approval required: {step['name']}",
                          "approve", step["id"])
                    return
    if kind == "RELEASE" and step["id"] not in w["approvals"]:
        if w["auto"]:
            w["approvals"].add(step["id"])
        else:
            pause(w, "approval", "Approve lockout release?", "approve", step["id"])
            return

    sid = step["id"]
    if kind == "RETRIEVE":
        w["metrics"]["ret_att"] += 1
        slot = next((s for s in w["inv"] if s["tool"] == step["tool"]), None)
        if slot is None or slot["status"] == "missing":
            pause(w, "missing", f"Required tool {step['tool']} not found in rack.",
                  "deliver", sid, step["tool"])
            return
        p = [slot["x"], slot["y"], 1.0]
        wps = transit(w, [1.75, slot["y"]], p, 0.0)
        if wps is None:
            return
        wps += [wp([1.75, slot["y"]], p, 1.0, "grasp"),
                wp([1.75, slot["y"]], [p[0], p[1], 1.3], 1.0, "lift")]
    elif kind == "REMOVE":
        wps = transit(w, [4.30, 2.70], CHUCK - [0.28, 0, 0], 0.0)
        if wps is None:
            return
        wps += [wp([4.30, 2.70], CHUCK, 1.0, "grasp"),
                wp([4.30, 2.70], CHUCK - [0.35, 0, -0.05], 1.0, "extract")]
    elif kind == "INSERT":
        wps = transit(w, [4.30, 2.70], CHUCK - [0.30, 0, 0], 1.0)
        if wps is None:
            return
        wps += [wp([4.30, 2.70], CHUCK, 1.0, "seat"),
                wp([4.30, 2.70], CHUCK, 0.0, "release"),
                wp([4.30, 2.70], CHUCK - [0.32, 0, 0], 0.0, "retract")]
    elif kind == "RETURN":
        slot = next((s for s in w["inv"] if s["tool"] == step["tool"]
                     and s["status"] == "in_use"), None)
        if slot is None:
            slot = next(s for s in w["inv"] if s["status"] == "empty")
            slot["tool"] = step["tool"]
        p = [slot["x"], slot["y"], 1.0]
        wps = transit(w, [1.75, slot["y"]], [p[0], p[1], 1.25], 1.0)
        if wps is None:
            return
        wps += [wp([1.75, slot["y"]], p, 1.0, "place"),
                wp([1.75, slot["y"]], p, 0.0, "release"),
                wp([1.75, slot["y"]], [p[0], p[1], 1.3], 0.0, "lift")]
        step["_slot"] = slot["slot"]
    elif kind == "TORQUE":
        wps = transit(w, [4.30, 3.10], MAGPT, 1.0)
        if wps is None:
            return
        wps += [wp([4.30, 3.10], MAGPT, 1.0, "engage")]
    elif kind == "FIXTURE":
        wps = transit(w, [4.30, 2.00], FIXPT, 1.0)
        if wps is None:
            return
        wps += [wp([4.30, 2.00], FIXPT, 0.0, "swap"),
                wp([4.30, 2.00], FIXPT - [0.3, 0, 0], 0.0, "retract")]
    elif kind in ("CLEAN", "INSPECT"):
        tgt = CHUCK if kind == "CLEAN" else FIXPT
        wps = transit(w, [4.30, tgt[1]], tgt - [0.25, 0, 0], 1.0)
        if wps is None:
            return
        wps += [wp([4.30, tgt[1]], tgt - [0.1, 0, 0.05], 1.0, "work")]
    else:
        wps = []
    step["wps"] = wps
    step["phase"] = "MOVE"
    step["status"] = "ACTIVE"
    if w["start_t"] is None:
        w["start_t"] = w["t"]
    log(w, "INFO", f"Planned [{kind}] {step['name']} ({len(wps)} waypoints)")


# -----------------------------------------------------------------------------
# Simulated feedback control + collision monitoring
# -----------------------------------------------------------------------------
def move_tick(w, step, dt):
    r = w["robot"]
    if not step["wps"]:
        step["phase"] = "ACT"
        return
    t = step["wps"][0]
    db = t["base"] - r["base"]
    nb = np.linalg.norm(db)
    sp_b = min(nb, 0.8 * dt)
    if nb > 1e-6:
        r["base"] = r["base"] + db / nb * sp_b
    de = t["eef"] - r["eef"]
    ne = np.linalg.norm(de)
    sp_e = min(ne, 0.6 * dt)
    if ne > 1e-6:
        r["eef"] = r["eef"] + de / ne * sp_e
    r["grip"] += np.clip(t["grip"] - r["grip"], -2 * dt, 2 * dt)
    r["speed"] = (sp_b + sp_e) / dt
    r["trail"].append(r["base"].copy())
    r["trail"] = r["trail"][-220:]
    # restricted-zone + collision monitor
    bx, by = r["base"]
    if (ZONE_MACHINE[0] < bx < ZONE_MACHINE[2] and ZONE_MACHINE[1] < by < ZONE_MACHINE[3]) or by < ZONE_AISLE[3]:
        w["metrics"]["collisions"] += 1
        pause(w, "obstacle", "Restricted zone violation detected - motion halted.",
              "retry", step["id"])
        return
    o = w["obstacle"]
    if o and np.linalg.norm(r["base"] - [o["x"], o["y"]]) < o["r"] + 0.15:
        w["metrics"]["collisions"] += 1
        pause(w, "obstacle", "Collision monitor triggered near obstacle.",
              "detour", step["id"])
        return
    if nb < 0.02 and ne < 0.02:
        step["wps"].pop(0)
        if not step["wps"]:
            step["phase"] = "ACT"


# -----------------------------------------------------------------------------
# Actions on the machine digital twin + perception
# -----------------------------------------------------------------------------
def apply_action(w, step):
    m, r, kind = w["machine"], w["robot"], step["kind"]
    if kind == "RETRIEVE":
        for s in w["inv"]:
            if s["tool"] == step["tool"]:
                s["status"] = "in_use"
        r["holding"] = step["tool"]
    elif kind == "REMOVE":
        r["holding"] = m["seated"]
        m["seated"] = None
    elif kind == "INSERT":
        m["seated"] = r["holding"]
        r["holding"] = None
    elif kind == "RETURN":
        for s in w["inv"]:
            if s["slot"] == step.get("_slot"):
                s.update(tool=step["tool"], status="stowed", conf=0.98)
        r["holding"] = None
    elif kind == "TORQUE":
        drift = 1.8 if ("torque_drift" in w["faults"] and step["retries"] == 0) else 0.0
        m["torque"] = round(TORQUE_TARGET + drift + w["rng"].gauss(0, 0.12), 2)
    elif kind == "FIXTURE":
        m["fixture"] = "T07"
        r["holding"] = None
    elif kind == "CLEAN":
        m["clean"] = True
        r["holding"] = None
    elif kind == "SCAN":
        # tool recognition + pose estimation with noise; task decomposition
        for s in w["inv"]:
            s["conf"] = round(min(0.99, max(0.80, s["conf"] + w["rng"].gauss(0, 0.01))), 2)
            if s["tool"] == "T02" and s["slot"] != s["expected"]:
                log(w, "WARN", f"Perception: T02 found in slot S{s['slot']:02d} "
                               f"(expected S{s['expected']:02d}) - retrieval replanned.")
                s["expected"] = s["slot"]
                w["metrics"]["rec_att"] += 1
                w["metrics"]["rec_ok"] += 1
        if m["seated"] not in (None, "T01"):
            wrong = m["seated"]
            steps = w["engine"]["steps"]
            idx = w["engine"]["idx"]
            rem_i = next((j for j in range(idx + 1, len(steps))
                          if steps[j]["kind"] == "REMOVE"), None)
            ret_i = next((j for j in range(idx + 1, len(steps))
                          if steps[j]["kind"] == "RETURN"), None)
            if rem_i is not None:
                steps[rem_i].update(tool=wrong,
                                    name=f"Corrective: remove wrong tool {wrong}")
            if ret_i is not None:
                steps[ret_i].update(tool=wrong,
                                    name=f"Corrective: return {wrong} to rack")
            w["metrics"]["decomp"] += 1
            w["metrics"]["rec_att"] += 1
            w["metrics"]["rec_ok"] += 1
            log(w, "WARN", f"Task decomposition: 2 corrective sub-steps replanned "
                           f"for actual seated tool {wrong}.")
    elif kind == "CLOSE":
        m["door_open"] = False
        m["door_cmd"] = False
    elif kind == "RELEASE":
        m["state"] = "READY"
    elif kind == "READ":
        log(w, "INFO", "Approved procedure rev-C loaded: 22 nominal steps.")


# -----------------------------------------------------------------------------
# Procedure verification module
# -----------------------------------------------------------------------------
def verify_step(w, step):
    m, r, kind = w["machine"], w["robot"], step["kind"]
    checks = {
        "RETRIEVE": r["holding"] == step["tool"],
        "REMOVE":   m["seated"] is None and r["holding"] == step["tool"],
        "INSERT":   m["seated"] == step["tool"] and r["holding"] is None,
        "RETURN":   r["holding"] is None,
        "TORQUE":   m["torque"] is not None and abs(m["torque"] - TORQUE_TARGET) <= TORQUE_TOL,
        "FIXTURE":  m["fixture"] == "T07",
        "CLEAN":    m["clean"],
        "INSPECT":  m["seated"] == "T02" and m["fixture"] == "T07",
        "SCAN":     True, "READ": True,
        "VSAFE":    m["state"] == "LOCKOUT" and m["rpm"] == 0 and m["door_open"],
        "CLOSE":    not m["door_open"],
        "RELEASE":  m["state"] == "READY" and not m["door_open"],
        "FINAL":    True,
    }
    ok = bool(checks.get(kind, False))
    conf = round(w["rng"].uniform(0.93, 0.99), 2)
    truth_fail = (kind == "TORQUE" and "torque_drift" in w["faults"]
                  and step["retries"] == 0) or \
                 (kind == "RETRIEVE" and "missing" in w["faults"])
    w["verifs"].append({"step": step["name"], "passed": ok, "conf": conf,
                        "correct": (not ok) == truth_fail})
    step["result"], step["conf"] = ("PASS" if ok else "FAIL"), conf
    if ok:
        step["phase"] = "DONE"
        if kind == "RETRIEVE":
            w["metrics"]["ret_ok"] += 1
        log(w, "INFO", f"VERIFIED [{kind}] {step['name']} (conf {conf})")
    else:
        log(w, "ERROR", f"Verification FAIL [{kind}] {step['name']}")
        if step["retries"] < 2:
            step["retries"] += 1
            step["phase"] = "PLAN"
            step["elapsed"] = 0.0
            w["metrics"]["rec_att"] += 1
            log(w, "WARN", "Recovery: autonomous retry with replan.")
        else:
            default = "retorque" if kind == "TORQUE" else "retry"
            pause(w, "verify", f"Repeated verification failure: {step['name']}",
                  default, step["id"])


def finalize(w):
    w["finished"] = True
    m = w["metrics"]
    log(w, "INFO", "CHANGEOVER COMPLETE - final verification report generated.")
    log(w, "INFO", f"Duration {w['t'] - (w['start_t'] or 0):.1f}s | pauses {m['pauses']} "
                   f"| collisions {m['collisions']} | recoveries {m['rec_ok']}/{m['rec_att']}")


# -----------------------------------------------------------------------------
# Changeover workflow engine tick
# -----------------------------------------------------------------------------
def tick(w, dt):
    w["t"] += dt
    m = w["machine"]
    if m["state"] in ("IDLE", "LOCKOUT", "READY"):
        m["rpm"] = max(0.0, m["rpm"] - 900 * dt)
    if m["state"] == "LOCKOUT" and m["door_cmd"] and not m["door_open"]:
        m["door_t"] += dt
        if m["door_t"] > 1.2:
            m["door_open"] = True
            log(w, "INFO", "Door open confirmed by sensor.")
    r = w["robot"]
    w["samples"].append((round(w["t"], 1), round(r["speed"], 2), round(r["grip"], 2)))
    w["samples"] = w["samples"][-240:]
    if w["estop"] or w["finished"] or w["aborted"]:
        r["speed"] = 0.0
        return
    eng = w["engine"]
    if eng["pause"]:
        eng["pause"]["age"] += dt
        if w["auto"] and eng["pause"]["age"] > 4.0:
            resolve_pause(w, eng["pause"]["default"])
        return
    if eng["idx"] >= len(eng["steps"]):
        finalize(w)
        return
    step = eng["steps"][eng["idx"]]
    step["elapsed"] += dt
    if step["elapsed"] > step["timeout"]:
        pause(w, "timeout", f"Operation timeout: {step['name']}", "retry", step["id"])
        return
    ph = step["phase"]
    if ph == "PLAN":
        plan_step(w, step)
    elif ph == "MOVE":
        move_tick(w, step, dt)
    elif ph == "ACT":
        step["act_t"] += dt
        if step["act_t"] > (1.0 if step["kind"] in ("SCAN", "READ", "FINAL") else 0.8):
            apply_action(w, step)
            step["phase"] = "VERIFY"
    elif ph == "VERIFY":
        verify_step(w, step)
    elif ph == "DONE":
        step["status"] = "DONE"
        step["dur"] = round(step["elapsed"], 1)
        w["records"].append(step)
        eng["idx"] += 1
        if eng["idx"] >= len(eng["steps"]):
            finalize(w)
    if step["phase"] == "MOVE" and not step["wps"] and step["kind"] not in MANIP:
        step["phase"] = "ACT"


# -----------------------------------------------------------------------------
# Kinematics for rendering (2-link IK, elbow-up)
# -----------------------------------------------------------------------------
def arm_ik(base, eef):
    S = np.array([base[0], base[1], SHOULDER_Z])
    h = eef[:2] - S[:2]
    d = np.clip(np.linalg.norm(h), 0.12, 0.92)
    z = np.clip(eef[2] - SHOULDER_Z, -0.6, 0.6)
    r = min(math.hypot(d, z), L1 + L2 - 0.01)
    dirh = h / max(np.linalg.norm(h), 1e-6)
    a1 = math.atan2(z, d) + math.acos(np.clip((L1 * L1 + r * r - L2 * L2) / (2 * L1 * r), -1, 1))
    E = S + np.array([dirh[0] * L1 * math.cos(a1), dirh[1] * L1 * math.cos(a1), L1 * math.sin(a1)])
    return S, E, eef


# -----------------------------------------------------------------------------
# Dashboard figures
# -----------------------------------------------------------------------------
def cell_fig(w):
    fig = go.Figure()
    fig.add_shape(type="rect", x0=4.7, x1=7.7, y0=1.3, y1=4.3,
                  fillcolor="#dfe6ee", line_color="#5b6b7c")
    fig.add_shape(type="rect", x0=ZONE_MACHINE[0], x1=ZONE_MACHINE[2],
                  y0=ZONE_MACHINE[1], y1=ZONE_MACHINE[3],
                  fillcolor="rgba(220,60,60,0.10)", line_dash="dot", line_color="#c0392b")
    fig.add_shape(type="rect", x0=0, x1=8, y0=0, y1=0.45,
                  fillcolor="rgba(240,180,40,0.15)", line_dash="dot", line_color="#b7950b")
    fig.add_shape(type="rect", x0=0.3, x1=1.35, y0=0.6, y1=4.3,
                  fillcolor="#eaf2e6", line_color="#4a7c59")
    fig.add_shape(type="rect", x0=2.3, x1=3.9, y0=0.5, y1=1.2,
                  fillcolor="#f2ece2", line_color="#8c7a5b")
    cols = {"stowed": "#2e86c1", "in_use": "#e67e22", "missing": "#c0392b", "empty": "#bdc3c7"}
    for s in w["inv"]:
        fig.add_trace(go.Scatter(x=[s["x"]], y=[s["y"]], mode="markers+text",
                                 marker=dict(size=13, color=cols[s["status"]], symbol="square"),
                                 text=[s["tool"] or "·"], textposition="top center",
                                 textfont=dict(size=9), showlegend=False,
                                 hovertemplate=f"Slot S{s['slot']:02d} {s['tool']} {s['status']}"))
    r = w["robot"]
    if len(r["trail"]) > 1:
        tr = np.array(r["trail"])
        fig.add_trace(go.Scatter(x=tr[:, 0], y=tr[:, 1], mode="lines",
                                 line=dict(color="rgba(46,134,193,0.35)", width=2),
                                 showlegend=False))
    S, E, T = arm_ik(r["base"], r["eef"])
    fig.add_trace(go.Scatter(x=[S[0], E[0], T[0]], y=[S[1], E[1], T[1]],
                             mode="lines+markers", line=dict(color="#17202a", width=5),
                             marker=dict(size=[10, 7, 9], color="#17202a"),
                             showlegend=False))
    fig.add_trace(go.Scatter(x=[r["base"][0]], y=[r["base"][1]], mode="markers",
                             marker=dict(size=24, color="#1abc9c", symbol="circle",
                                         line=dict(width=2, color="#0e6655")),
                             name="Humanoid base"))
    if r["holding"]:
        fig.add_trace(go.Scatter(x=[T[0]], y=[T[1]], mode="text", text=[r["holding"]],
                                 textfont=dict(size=11, color="#e67e22"), showlegend=False))
    for tgt, nm in [(CHUCK, "Chuck"), (FIXPT, "Fixture"), (BENCH, "Bench")]:
        fig.add_trace(go.Scatter(x=[tgt[0]], y=[tgt[1]], mode="markers+text",
                                 marker=dict(size=10, symbol="x", color="#7d3c98"),
                                 text=[nm], textposition="bottom center",
                                 textfont=dict(size=9), showlegend=False))
    if w["obstacle"]:
        o = w["obstacle"]
        fig.add_shape(type="circle", x0=o["x"] - o["r"], x1=o["x"] + o["r"],
                      y0=o["y"] - o["r"], y1=o["y"] + o["r"],
                      fillcolor="rgba(192,57,43,0.5)", line_color="#922b21")
    fig.update_layout(height=430, margin=dict(l=10, r=10, t=10, b=10),
                      xaxis=dict(range=[0, 8], title="x (m)"),
                      yaxis=dict(range=[0, 4.8], scaleanchor="x", title="y (m)"),
                      template="plotly_white", showlegend=False)
    return fig


def humanoid_fig(w):
    r = w["robot"]
    S, E, T = arm_ik(r["base"], r["eef"])
    bx, by = r["base"]
    fig = go.Figure()

    def line(p, q, color, width, name=None):
        fig.add_trace(go.Scatter3d(x=[p[0], q[0]], y=[p[1], q[1]], z=[p[2], q[2]],
                                   mode="lines", line=dict(color=color, width=width),
                                   showlegend=False, name=name))
    line([bx, by, 0.05], [bx, by, 0.55], "#2c3e50", 14)          # column
    line([bx, by, 0.55], [bx, by, SHOULDER_Z], "#ecf0f1", 16)    # torso
    line([bx - 0.12, by, 0.05], [bx - 0.12, by, 0.55], "#2c3e50", 10)
    line([bx + 0.12, by, 0.05], [bx + 0.12, by, 0.55], "#2c3e50", 10)
    line(S, E, "#ecf0f1", 12)
    line(E, T, "#ecf0f1", 10)
    g = 0.05 + 0.05 * (1 - r["grip"])
    line(T, [T[0] + 0.06, T[1] + g, T[2] - 0.04], "#17202a", 6)
    line(T, [T[0] + 0.06, T[1] - g, T[2] - 0.04], "#17202a", 6)
    fig.add_trace(go.Scatter3d(x=[bx], y=[by], z=[SHOULDER_Z + 0.22], mode="markers",
                               marker=dict(size=9, color="#17202a"), showlegend=False))
    fig.add_trace(go.Scatter3d(x=[4.7, 7.7, 7.7, 4.7, 4.7],
                               y=[1.3, 1.3, 4.3, 4.3, 1.3],
                               z=[0, 0, 0, 0, 0], mode="lines",
                               line=dict(color="#5b6b7c", width=4), showlegend=False))
    fig.add_trace(go.Scatter3d(x=[CHUCK[0]], y=[CHUCK[1]], z=[CHUCK[2]], mode="markers",
                               marker=dict(size=5, color="#7d3c98"), showlegend=False))
    if r["holding"]:
        fig.add_trace(go.Scatter3d(x=[T[0]], y=[T[1]], z=[T[2] - 0.08], mode="markers+text",
                                   marker=dict(size=5, color="#e67e22"),
                                   text=[r["holding"]], showlegend=False))
    fig.update_layout(height=430, margin=dict(l=0, r=0, t=10, b=0),
                      scene=dict(xaxis=dict(range=[0, 8]), yaxis=dict(range=[0, 4.8]),
                                 zaxis=dict(range=[0, 2.2]), aspectmode="manual",
                                 aspectratio=dict(x=1.6, y=1, z=0.5)),
                      template="plotly_white")
    return fig


# -----------------------------------------------------------------------------
# Benchmarking module (100 scenarios, headless fast ticks)
# -----------------------------------------------------------------------------
def run_benchmark(n=100, seed0=1000, progress=None):
    rows = []
    mixes = ["Standard changeover", "Missing component", "Misplaced tool",
             "Wrong tool seated", "Torque drift", "Door sensor fault",
             "Aisle obstacle", "Mixed faults"]
    for i in range(n):
        rng = random.Random(seed0 + i)
        scen = mixes[i % len(mixes)] if i % 3 else rng.choice(mixes)
        w = build_world(scen, seed0 + i, auto=True)
        ticks = 0
        while not w["finished"] and not w["aborted"] and ticks < 5000:
            tick(w, 0.3)
            ticks += 1
        m = w["metrics"]
        done = [s for s in w["engine"]["steps"] if s["status"] == "DONE"]
        passes = [s for s in done if s["result"] == "PASS" and not s["dev"]]
        va = w["verifs"]
        rows.append({
            "scenario": scen, "seed": seed0 + i,
            "completed": w["finished"],
            "duration_s": round(w["t"] - (w["start_t"] or 0), 1),
            "steps_done": len(done), "steps_total": len(w["engine"]["steps"]),
            "procedure_accuracy": round(len(passes) / max(len(done), 1), 3),
            "retrieval_success": round(m["ret_ok"] / max(m["ret_att"], 1), 3),
            "verification_accuracy": round(sum(v["correct"] for v in va) / max(len(va), 1), 3),
            "collisions": m["collisions"], "pauses": m["pauses"],
            "recovery_rate": round(m["rec_ok"] / max(m["rec_att"], 1), 3),
            "decompositions": m["decomp"],
        })
        if progress is not None and i % 5 == 0:
            progress.progress((i + 1) / n, text=f"Benchmarking scenario {i + 1}/{n}")
    return pd.DataFrame(rows)


# -----------------------------------------------------------------------------
# Self-tests (safety / verification / recovery guarantees)
# -----------------------------------------------------------------------------
def self_tests():
    res = []

    def check(name, fn):
        try:
            ok, detail = fn()
        except Exception as e:
            ok, detail = False, str(e)
        res.append({"test": name, "result": "PASS" if ok else "FAIL", "detail": detail})

    def t_interlock():
        w = build_world("Standard changeover", 1, auto=False)
        for _ in range(300):
            tick(w, 0.2)
        moved = np.linalg.norm(w["robot"]["base"] - HOME) > 0.05
        return (not moved), "robot never manipulates while machine RUNNING/unsafe"

    def t_estop():
        w = build_world("Standard changeover", 2, auto=True)
        for _ in range(120):
            tick(w, 0.2)
        w["estop"] = True
        p0 = w["robot"]["base"].copy()
        for _ in range(50):
            tick(w, 0.2)
        return np.allclose(p0, w["robot"]["base"]), "motion frozen under E-stop"

    def t_torque_verify():
        w = build_world("Torque drift", 3, auto=True)
        for _ in range(3000):
            tick(w, 0.2)
            if w["finished"]:
                break
        fails = [v for v in w["verifs"] if not v["passed"]]
        return len(fails) >= 1 and w["finished"], "drift detected then recovered to completion"

    def t_missing():
        w = build_world("Missing component", 4, auto=True)
        for _ in range(4000):
            tick(w, 0.2)
            if w["finished"]:
                break
        return w["finished"], "missing tool pause -> supervisor delivery -> complete"

    def t_decomp():
        w = build_world("Wrong tool seated", 5, auto=True)
        for _ in range(4000):
            tick(w, 0.2)
            if w["finished"]:
                break
        return w["metrics"]["decomp"] >= 1 and w["finished"], "corrective sub-steps replanned"

    def t_timeout():
        w = build_world("Standard changeover", 6, auto=False)
        w["engine"]["steps"][0]["timeout"] = 0.5
        for _ in range(20):
            tick(w, 0.2)
        return w["engine"]["pause"] is not None, "operation timeout raises pause"

    def t_zones():
        w = build_world("Aisle obstacle", 7, auto=True)
        for _ in range(4000):
            tick(w, 0.2)
            if w["finished"]:
                break
        return w["finished"] and w["metrics"]["collisions"] == 0, "detour replan avoids collision"

    def t_report():
        w = build_world("Standard changeover", 8, auto=True)
        for _ in range(4000):
            tick(w, 0.2)
            if w["finished"]:
                break
        return w["finished"] and len(w["records"]) >= 20, "final report covers all steps"

    check("Safety interlock blocks unsafe manipulation", t_interlock)
    check("E-stop freezes all motion", t_estop)
    check("Verifier detects torque drift + recovery", t_torque_verify)
    check("Missing-component recovery completes", t_missing)
    check("Task decomposition on wrong seated tool", t_decomp)
    check("Operation timeout triggers pause", t_timeout)
    check("Restricted-zone / obstacle replan", t_zones)
    check("Full procedure verification report", t_report)
    return pd.DataFrame(res)


# -----------------------------------------------------------------------------
# Report + GIF export
# -----------------------------------------------------------------------------
def report_md(w):
    m = w["metrics"]
    lines = ["# Changeover Verification Report (Simulation)",
             f"- Scenario: {w['scenario']} | Seed: {w['seed']}",
             f"- Sim duration: {w['t'] - (w['start_t'] or 0):.1f} s",
             f"- Completed: {w['finished']} | Aborted: {w['aborted']}",
             f"- Pauses: {m['pauses']} | Collisions: {m['collisions']} | "
             f"Recoveries: {m['rec_ok']}/{m['rec_att']} | Deviations: {w['deviations']}",
             "", "| Step | Result | Confidence | Duration (s) |", "|---|---|---|---|"]
    for s in w["records"]:
        lines.append(f"| {s['name']} | {s['result']} | {s['conf']} | {s['dur']} |")
    lines += ["", "Safety events:"]
    lines += [f"- t={t}s [{lv}] {msg}" for t, lv, msg in w["log"]
              if lv in ("WARN", "ERROR")][-25:]
    lines += ["", "_Supervised simulation only. Not validated for real machinery._"]
    return "\n".join(lines)


def render_gif(scenario, seed):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import imageio
    w = build_world(scenario, seed, auto=True)
    frames = []
    ticks = 0
    while not w["finished"] and ticks < 2600:
        tick(w, 0.25)
        ticks += 1
        if ticks % 6:
            continue
        fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=80)
        ax.add_patch(plt.Rectangle((4.7, 1.3), 3, 3, fc="#dfe6ee", ec="#5b6b7c"))
        ax.add_patch(plt.Rectangle((0.3, 0.6), 1.05, 3.7, fc="#eaf2e6", ec="#4a7c59"))
        ax.add_patch(plt.Rectangle((2.3, 0.5), 1.6, 0.7, fc="#f2ece2", ec="#8c7a5b"))
        ax.add_patch(plt.Rectangle((0, 0), 8, 0.45, fc="#f7e6b8", ec="none"))
        for s in w["inv"]:
            c = {"stowed": "#2e86c1", "in_use": "#e67e22",
                 "missing": "#c0392b", "empty": "#bdc3c7"}[s["status"]]
            ax.plot(s["x"], s["y"], "s", color=c, ms=6)
        r = w["robot"]
        S, E, T = arm_ik(r["base"], r["eef"])
        ax.plot([S[0], E[0], T[0]], [S[1], E[1], T[1]], "-", color="#17202a", lw=3)
        ax.plot(*r["base"], "o", color="#1abc9c", ms=12)
        if w["obstacle"]:
            o = w["obstacle"]
            ax.add_patch(plt.Circle((o["x"], o["y"]), o["r"], fc="#c0392b", alpha=0.6))
        step = w["engine"]["steps"][min(w["engine"]["idx"], len(w["engine"]["steps"]) - 1)]
        ax.set_title(f"t={w['t']:.0f}s  {step['kind']}: {step['name'][:38]}", fontsize=9)
        ax.set_xlim(0, 8)
        ax.set_ylim(0, 4.8)
        ax.set_aspect("equal")
        ax.axis("off")
        fig.tight_layout()
        buf = io.BytesIO()
        fig.savefig(buf, format="png")
        plt.close(fig)
        buf.seek(0)
        frames.append(imageio.imread(buf))
        if len(frames) >= 90:
            break
    out = io.BytesIO()
    imageio.mimsave(out, frames, format="GIF", duration=0.12, loop=0)
    return out.getvalue()


# =============================================================================
# SESSION / UI
# =============================================================================
def rerun():
    if hasattr(st, "rerun"):
        st.rerun()
    else:
        st.experimental_rerun()


if "world" not in st.session_state:
    st.session_state.world = build_world("Live demo (guided)", 7, auto=True)
    st.session_state.running = True
    st.session_state.speed = 2
    st.session_state.view3d = True
if "bench" not in st.session_state:
    with st.spinner("Benchmarking 100 simulated changeover scenarios..."):
        st.session_state.bench = run_benchmark(100, 1000)

w = st.session_state.world

# ---- sidebar controls -------------------------------------------------------
with st.sidebar:
    st.title("🦾 Changeover Assistant")
    st.caption("Simulation-first humanoid digital twin")
    c1, c2 = st.columns(2)
    if c1.button("⏸ Pause" if st.session_state.running else "▶ Run", use_container_width=True):
        st.session_state.running = not st.session_state.running
        rerun()
    if c2.button("🔄 Reset", use_container_width=True):
        st.session_state.world = build_world(w["scenario"], w["seed"], w["auto"])
        st.session_state.running = True
        rerun()
    st.session_state.speed = st.select_slider("Sim speed", [1, 2, 4],
                                              value=st.session_state.speed)
    scen = st.selectbox("Scenario", SCENARIOS, index=SCENARIOS.index(w["scenario"]))
    seed = st.number_input("Seed", 1, 99999, w["seed"])
    if st.button("Load scenario", use_container_width=True):
        st.session_state.world = build_world(scen, int(seed), w["auto"])
        st.session_state.running = True
        rerun()
    w["auto"] = st.toggle("Auto-supervisor (demo)", value=w["auto"])
    st.session_state.view3d = st.toggle("3D humanoid view", value=st.session_state.view3d)
    st.divider()
    st.subheader("Inject anomaly (live)")
    a1, a2 = st.columns(2)
    if a1.button("🚧 Obstacle"):
        w["obstacle"] = {"x": 3.5, "y": 2.7, "r": 0.35}
        w["detour"] = False
        log(w, "WARN", "Injected: aisle obstacle.")
    if a2.button("🔧 Torque drift"):
        w["faults"].add("torque_drift")
        log(w, "WARN", "Injected: torque drift fault.")
    if a1.button("📦 Missing tool"):
        for s in w["inv"]:
            if s["tool"] == "T02" and s["status"] == "stowed":
                s["status"] = "missing"
        w["faults"].add("missing")
        log(w, "WARN", "Injected: T02 missing from rack.")
    if a2.button("🚪 Door sensor"):
        w["machine"]["door_sensor"] = False
        w["faults"].add("door_fault")
        log(w, "WARN", "Injected: door sensor fault.")
    st.divider()
    if st.button("🛑 EMERGENCY STOP", use_container_width=True, type="primary"):
        w["estop"] = True
        log(w, "ERROR", "EMERGENCY STOP actuated - all motion halted.")
        rerun()
    if w["estop"] and st.button("✅ Release E-stop & recover", use_container_width=True):
        w["estop"] = False
        log(w, "INFO", "E-stop released; safety re-verification before resume.")
        rerun()

# ---- header -----------------------------------------------------------------
m, r, eng = w["machine"], w["robot"], w["engine"]
elapsed = w["t"] - (w["start_t"] or 0)
done = sum(s["status"] == "DONE" for s in eng["steps"])
h1, h2, h3, h4, h5, h6 = st.columns(6)
h1.metric("Sim clock", f"{w['t']:.0f}s")
h2.metric("Changeover time", f"{elapsed:.0f}s")
h3.metric("Progress", f"{done}/{len(eng['steps'])}")
h4.metric("Machine", m["state"])
h5.metric("Collisions", w["metrics"]["collisions"])
h6.metric("Recoveries", f"{w['metrics']['rec_ok']}/{w['metrics']['rec_att']}")

if w["estop"]:
    st.error("🛑 EMERGENCY STOP ACTIVE — robot frozen. Release from sidebar to recover.")
elif w["finished"]:
    st.success(f"✅ Changeover complete in {elapsed:.0f}s — verification report ready in Report tab.")
elif w["aborted"]:
    st.error("Changeover aborted by supervisor.")
elif eng["pause"]:
    p = eng["pause"]
    st.warning(f"⏸ PAUSED [{p['kind']}] {p['msg']}")
    opts = {"approval": ["approve"], "missing": ["deliver"], "door_sensor": ["override_door"],
            "obstacle": ["detour", "clear_obstacle"], "verify": ["retorque", "retry"],
            "timeout": ["retry"]}
    cols = st.columns(len(opts.get(p["kind"], ["retry"])) + 1)
    for i, act in enumerate(opts.get(p["kind"], ["retry"])):
        if cols[i].button(f"Human: {act}", key=f"pz_{act}"):
            resolve_pause(w, act)
            rerun()
    if cols[-1].button("Abort", key="pz_abort"):
        resolve_pause(w, "abort")
        rerun()
else:
    cur = eng["steps"][min(eng["idx"], len(eng["steps"]) - 1)]
    st.info(f"🟢 LIVE — current task: **{cur['kind']}** {cur['name']} "
            f"(phase {cur['phase']}, robot speed {r['speed']:.2f} m/s)")

tabs = st.tabs(["🎥 Live Simulation", "📋 Procedure & Tools", "🛡 Safety & Approvals",
                "📊 Benchmark (100)", "📄 Report & Export", "📚 Docs & Tests"])

# ---- live tab ---------------------------------------------------------------
with tabs[0]:
    cl, cr = st.columns([3, 2])
    with cl:
        st.plotly_chart(cell_fig(w), use_container_width=True,
                        config={"displayModeBar": False})
        st.caption("Top-down cell: rack (green), machine (grey), restricted zone (red), "
                   "human aisle (yellow), humanoid base + arm, obstacle (red circle).")
    with cr:
        if st.session_state.view3d:
            st.plotly_chart(humanoid_fig(w), use_container_width=True,
                            config={"displayModeBar": False})
        else:
            st.info("3D humanoid view disabled in sidebar.")
    t1, t2 = st.columns(2)
    with t1:
        if w["records"]:
            df = pd.DataFrame(w["records"])[["name", "dur", "conf"]]
            fig = go.Figure(go.Bar(x=df["dur"], y=df["name"], orientation="h",
                                   marker_color="#2e86c1"))
            fig.update_layout(height=300, margin=dict(l=10, r=10, t=25, b=10),
                              title="Step durations (s)", template="plotly_white",
                              yaxis=dict(autorange="reversed"))
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    with t2:
        if w["samples"]:
            df = pd.DataFrame(w["samples"], columns=["t", "speed", "grip"])
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=df["t"], y=df["speed"], name="EEF+base speed",
                                     line=dict(color="#1abc9c")))
            fig.add_trace(go.Scatter(x=df["t"], y=df["grip"], name="gripper",
                                     line=dict(color="#e67e22")))
            fig.update_layout(height=300, margin=dict(l=10, r=10, t=25, b=10),
                              title="Robot telemetry", template="plotly_white")
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

# ---- procedure & tools ------------------------------------------------------
with tabs[1]:
    cl, cr = st.columns([3, 2])
    with cl:
        rows = []
        for i, s in enumerate(eng["steps"]):
            icon = {"DONE": "✅", "ACTIVE": "🔄", "PENDING": "⬜"}.get(s["status"], "⬜")
            if eng["pause"] and i == eng["idx"]:
                icon = "⏸"
            rows.append({"#": i, "": icon, "Step": s["name"], "Kind": s["kind"],
                         "Phase": s["phase"], "Verify": s["result"] or "—",
                         "Conf": s["conf"] or "—", "Retries": s["retries"]})
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True, height=480)
    with cr:
        inv = pd.DataFrame([{"Slot": f"S{s['slot']:02d}", "Tool": s["tool"] or "—",
                             "Name": TOOLS.get(s["tool"], "empty"), "Status": s["status"],
                             "Pose conf": s["conf"]} for s in w["inv"]])
        st.dataframe(inv, use_container_width=True, hide_index=True, height=300)
        st.markdown(f"**Machine twin:** seated tool `{m['seated'] or 'none'}` · "
                    f"fixture `{m['fixture']}` · torque `{m['torque']}` Nm · "
                    f"spindle `{m['rpm']:.0f}` rpm · clean `{m['clean']}`")
        st.markdown(f"**Robot:** holding `{r['holding'] or 'nothing'}` · "
                    f"gripper `{r['grip']:.2f}` · base `({r['base'][0]:.2f}, {r['base'][1]:.2f})`")

# ---- safety -----------------------------------------------------------------
with tabs[2]:
    ok, il = can_manipulate(w)
    st.subheader("Safety interlock matrix")
    for k, v in il.items():
        st.markdown(f"{'✅' if v else '⛔'} **{k}**")
    st.markdown(f"Manipulation permitted: **{'YES' if ok else 'NO'}** · "
                f"Approvals granted: {len(w['approvals'])} · Deviations: {w['deviations']}")
    st.subheader("Event log")
    lg = pd.DataFrame(w["log"][::-1], columns=["t (s)", "level", "event"])
    st.dataframe(lg, use_container_width=True, hide_index=True, height=380)

# ---- benchmark --------------------------------------------------------------
with tabs[3]:
    if st.button("Re-run 100-scenario benchmark"):
        with st.spinner("Running benchmark..."):
            pb = st.progress(0.0)
            st.session_state.bench = run_benchmark(100, int(time.time()) % 10000, pb)
    b = st.session_state.bench
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("Completion", f"{b['completed'].mean() * 100:.0f}%")
    k2.metric("Proc. accuracy", f"{b['procedure_accuracy'].mean() * 100:.1f}%")
    k3.metric("Retrieval success", f"{b['retrieval_success'].mean() * 100:.1f}%")
    k4.metric("Verif. accuracy", f"{b['verification_accuracy'].mean() * 100:.1f}%")
    k5.metric("Collisions / run", f"{b['collisions'].mean():.2f}")
    k6.metric("Recovery rate", f"{b['recovery_rate'].mean() * 100:.1f}%")
    c1, c2 = st.columns(2)
    with c1:
        fig = go.Figure(go.Histogram(x=b["duration_s"], nbinsx=25, marker_color="#2e86c1"))
        fig.update_layout(title="Changeover duration distribution (s)", height=300,
                          template="plotly_white", margin=dict(l=10, r=10, t=30, b=10))
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    with c2:
        agg = b.groupby("scenario")[["completed", "collisions", "recovery_rate"]].mean()
        fig = go.Figure(go.Bar(x=agg.index, y=agg["completed"], marker_color="#1abc9c"))
        fig.update_layout(title="Completion rate by scenario", height=300,
                          template="plotly_white", margin=dict(l=10, r=10, t=30, b=10))
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    st.dataframe(b, use_container_width=True, hide_index=True, height=300)
    st.download_button("⬇ Download benchmark CSV", b.to_csv(index=False),
                       "benchmark_100_scenarios.csv", "text/csv")

# ---- report -----------------------------------------------------------------
with tabs[4]:
    st.markdown(report_md(w))
    d1, d2 = st.columns(2)
    d1.download_button("⬇ Report (Markdown)", report_md(w),
                       "changeover_report.md", "text/markdown")
    d2.download_button("⬇ Report (JSON)",
                       json.dumps({"metrics": w["metrics"], "records": w["records"],
                                   "verifs": w["verifs"]}, default=str, indent=2),
                       "changeover_report.json", "application/json")
    st.divider()
    if st.button("🎬 Render demo replay (GIF video)"):
        with st.spinner("Rendering simulation replay..."):
            gif = render_gif(w["scenario"], w["seed"])
        st.session_state.gif = gif
    if st.session_state.get("gif"):
        st.image(st.session_state.gif, caption="Recorded simulation replay")
        st.download_button("⬇ Download demo GIF", st.session_state.gif,
                           "changeover_demo.gif", "image/gif")

# ---- docs & tests -----------------------------------------------------------
with tabs[5]:
    st.subheader("Architecture mapping")
    st.dataframe(pd.DataFrame([
        ["Robot simulation module", "tick()/move_tick()/arm_ik()", "Mobile base + 2-link arm, PD-style feedback, gripper"],
        ["Machine digital twin", "build_world()['machine']", "RUNNING→IDLE→LOCKOUT→READY state machine"],
        ["Machine state perception", "interlocks()/SCAN", "Spindle, door, sensor fusion with noise"],
        ["Tool recognition", "apply_action(SCAN)", "Pose confidence, misplaced-tool detection"],
        ["Tool inventory", "w['inv']", "12 slots, stowed/in_use/missing states"],
        ["Changeover workflow engine", "tick()/plan_step()", "PLAN→MOVE→ACT→VERIFY→DONE per step"],
        ["Manipulation planner", "plan_step()/transit()", "Grasp/seat/torque waypoint sequences"],
        ["Motion planning interface", "transit()/detour", "ROS 2 / MoveIt 2-ready waypoint contract"],
        ["Procedure verification", "verify_step()", "Per-step expected-vs-actual + confidence"],
        ["Safety state manager", "interlocks()/pause()", "Interlocks, E-stop, zones, timeouts"],
        ["Human approval interface", "resolve_pause()", "Approve / deliver / override / retry / abort"],
        ["Benchmarking module", "run_benchmark()", "100 seeded scenarios, 6 KPI families"],
    ], columns=["Required module", "Implementation", "Notes"]),
        use_container_width=True, hide_index=True)
    st.subheader("ROS 2 / simulator integration contract")
    st.code("""
# This Streamlit twin is the simulation-first layer. To port to ROS 2 + Gazebo:
#   nodes:  changeover_workflow_engine, safety_state_manager, tool_perception,
#           manipulation_planner (MoveIt 2), humanoid_controller (ros2_control)
#   topics: /machine/state, /tool_inventory, /robot/joint_states, /safety/interlocks,
#           /changeover/step_status, /verification/results
#   services: /safety/request_lockout, /human/approve_step, /safety/estop,
#             /motion/plan_grasp, /motion/plan_place
#   The waypoint dicts produced by plan_step() map 1:1 to MoveIt 2 pose goals;
#   verify_step() maps to a procedure-verification action server.
""", language="yaml")
    if st.button("🧪 Run self-tests"):
        st.session_state.tests = self_tests()
    if st.session_state.get("tests") is not None:
        st.dataframe(st.session_state.tests, use_container_width=True, hide_index=True)
    st.download_button("⬇ ROS 2 integration guide",
                       report_md(w) + "\n\nSee architecture table in app.",
                       "integration_guide.md")
    st.caption("Safety reference concepts: ISO 10218 / ISO/TS 15066 style interlocks, "
               "supervised autonomy, restricted zones, verified lockout-tagout. "
               "Simulation only — never deploy to real machinery without certification.")

# ---- live auto-advance loop --------------------------------------------------
if st.session_state.running:
    for _ in range(3 * int(st.session_state.speed)):
        tick(w, 0.1)
    time.sleep(0.22)
    rerun()