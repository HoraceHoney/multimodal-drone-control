"""Generates an Eclipse SUMO grid network, multi-pedestrian/vehicle traffic, random obstacles, and config."""

from __future__ import annotations

import math
from pathlib import Path
import random
import subprocess
import sys
import xml.etree.ElementTree as ET

from core.obstacle_avoidance import ObstacleCircle


def find_sumo_binary(gui: bool = True) -> str:
    """Locate sumo / sumo-gui from the installed eclipse-sumo Python package or PATH."""
    exe_name = "sumo-gui" if gui else "sumo"
    try:
        import sumo  # type: ignore

        candidate = Path(sumo.SUMO_HOME) / "bin" / (exe_name + (".exe" if sys.platform == "win32" else ""))
        if candidate.exists():
            return str(candidate)
    except Exception:
        pass
    return exe_name


def find_netgenerate_binary() -> str:
    try:
        import sumo  # type: ignore

        candidate = Path(sumo.SUMO_HOME) / "bin" / ("netgenerate.exe" if sys.platform == "win32" else "netgenerate")
        if candidate.exists():
            return str(candidate)
    except Exception:
        pass
    return "netgenerate"


def _build_vehicle_route(
    veh_next: dict[str, list[str]],
    start_edge_id: str,
    length: int = 16,
    rng: random.Random | None = None,
) -> list[str]:
    route = [start_edge_id]
    cur = start_edge_id
    for _ in range(length - 1):
        cands = veh_next.get(cur, [])
        if not cands:
            break
        cur = rng.choice(cands) if rng is not None else cands[0]
        route.append(cur)
    return route


def _build_connected_walk(
    edges: list[tuple[str, str, str, list[tuple[float, float]]]],
    by_from: dict[str, list[tuple[str, str, str, list[tuple[float, float]]]]],
    start_edge: tuple[str, str, str, list[tuple[float, float]]],
    cx: float,
    cy: float,
    length: int = 8,
    rng: random.Random | None = None,
) -> list[str]:
    chain = [start_edge]
    cur_node = start_edge[2]
    for _ in range(length - 1):
        cands = [e for e in by_from.get(cur_node, []) if e[0] != chain[-1][0]]
        if not cands:
            cands = by_from.get(cur_node, [])
        if not cands:
            break
        if rng is not None and len(cands) > 1 and rng.random() < 0.45:
            nxt = rng.choice(cands)
        else:
            nxt = min(cands, key=lambda item: math.hypot(item[3][-1][0] - cx, item[3][-1][1] - cy))
        chain.append(nxt)
        cur_node = nxt[2]
    return [e[0] for e in chain]


def generate_sumo_scenario(
    out_dir: str | Path = "sumo_sim/generated",
    num_obstacles: int = 16,
    seed: int | None = 42,
) -> tuple[Path, list[ObstacleCircle], tuple[float, float]]:
    """Create SUMO city network, multi-pedestrian/vehicle routes, buildings/obstacles, and sumocfg."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    net_path = out / "city.net.xml"
    routes_path = out / "routes.rou.xml"
    add_path = out / "obstacles.add.xml"
    gui_cfg_path = out / "gui-settings.xml"
    sumocfg_path = out / "city.sumocfg"

    netgen = find_netgenerate_binary()
    subprocess.run(
        [
            netgen,
            "--grid",
            "--grid.number=4",
            "--grid.length=35",
            "--sidewalks.guess=true",
            "--crossings.guess=true",
            "--default.lanenumber=1",
            "--no-turnarounds=true",
            "-o",
            str(net_path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    tree = ET.parse(net_path)
    root = tree.getroot()
    edges: list[tuple[str, str, str, list[tuple[float, float]]]] = []
    min_x, min_y, max_x, max_y = 1e9, 1e9, -1e9, -1e9

    for edge in root.findall("edge"):
        eid = edge.get("id", "")
        if eid.startswith(":"):
            continue
        from_node = edge.get("from", "")
        to_node = edge.get("to", "")
        lane = edge.find("lane")
        if lane is None:
            continue
        shape_str = lane.get("shape", "")
        pts = []
        for token in shape_str.split():
            xs, ys = token.split(",")
            px, py = float(xs), float(ys)
            pts.append((px, py))
            min_x, min_y = min(min_x, px), min(min_y, py)
            max_x, max_y = max(max_x, px), max(max_y, py)
        if pts:
            edges.append((eid, from_node, to_node, pts))

    cx = 0.5 * (min_x + max_x)
    cy = 0.5 * (min_y + max_y)
    drone_spawn = (cx - 8.0, cy - 8.0)

    by_from: dict[str, list[tuple[str, str, str, list[tuple[float, float]]]]] = {}
    for item in edges:
        by_from.setdefault(item[1], []).append(item)

    # Parse actual vehicle connections from SUMO network so every vehicle route is guaranteed valid
    valid_edge_ids = {item[0] for item in edges}
    veh_next: dict[str, list[str]] = {}
    for conn in root.findall("connection"):
        f_e = conn.get("from", "")
        t_e = conn.get("to", "")
        if f_e in valid_edge_ids and t_e in valid_edge_ids and f_e != t_e:
            veh_next.setdefault(f_e, [])
            if t_e not in veh_next[f_e]:
                veh_next[f_e].append(t_e)

    rng = random.Random(seed)
    start_edge = min(edges, key=lambda item: math.hypot(item[3][0][0] - cx, item[3][0][1] - cy))
    target_walk_ids = _build_connected_walk(edges, by_from, start_edge, cx, cy, length=28, rng=rng)

    # Collect all timed actors and sort by depart time (SUMO requires depart-sorted routes.rou.xml)
    timed_actors: list[tuple[float, str]] = [
        (
            0.0,
            f'    <person id="target_person" depart="0.00" color="1.0,0.45,0.05">\n'
            f'        <walk edges="{" ".join(target_walk_ids)}" speed="1.35"/>\n'
            f'    </person>',
        )
    ]
    for p_idx in range(1, 4):
        s_edge = rng.choice(edges)
        p_ids = _build_connected_walk(edges, by_from, s_edge, cx, cy, length=12, rng=rng)
        dep = p_idx * 0.5
        timed_actors.append(
            (
                dep,
                f'    <person id="ped_{p_idx}" depart="{dep:.2f}" color="0.35,0.75,0.95">\n'
                f'        <walk edges="{" ".join(p_ids)}" speed="{rng.uniform(1.0, 1.5):.2f}"/>\n'
                f'    </person>',
            )
        )

    v_types = ("car", "car", "van", "truck")
    veh_starts = [eid for eid in veh_next if len(veh_next[eid]) > 0]
    for v_idx in range(1, 7):
        s_eid = veh_starts[(v_idx * 3) % len(veh_starts)] if veh_starts else edges[0][0]
        v_ids = _build_vehicle_route(veh_next, s_eid, length=18, rng=rng)
        vt = v_types[v_idx % len(v_types)]
        dep = v_idx * 0.8
        timed_actors.append(
            (
                dep,
                f'    <vehicle id="veh_{v_idx}" type="{vt}" depart="{dep:.2f}">\n'
                f'        <route edges="{" ".join(v_ids)}"/>\n'
                f'    </vehicle>',
            )
        )

    timed_actors.sort(key=lambda item: item[0])
    actor_xml = "\n".join(xml for _, xml in timed_actors)

    routes_xml = (
        "<routes>\n"
        '    <vType id="car" accel="2.2" decel="4.5" length="4.2" maxSpeed="8.5" color="0.25,0.68,1.0"/>\n'
        '    <vType id="van" accel="1.8" decel="4.0" length="5.2" maxSpeed="7.2" color="0.95,0.82,0.25"/>\n'
        '    <vType id="truck" accel="1.4" decel="3.5" length="6.8" maxSpeed="6.0" color="0.85,0.42,0.35"/>\n'
        + actor_xml
        + "\n</routes>\n"
    )
    routes_path.write_text(routes_xml, encoding="utf-8")

    # Generate diverse city obstacles: buildings (tall), pillars, crates, trees
    obstacles: list[ObstacleCircle] = []
    poly_lines = ["<additional>"]
    kinds = ("building", "tree", "crate", "pillar", "building")

    attempts = 0
    while len(obstacles) < num_obstacles and attempts < num_obstacles * 60:
        attempts += 1
        ox = rng.uniform(min_x + 6.0, max_x - 6.0)
        oy = rng.uniform(min_y + 6.0, max_y - 6.0)
        kind = rng.choice(kinds)
        rad = rng.uniform(2.0, 3.2) if kind == "building" else rng.uniform(1.0, 1.9)
        height = rng.uniform(5.0, 9.5) if kind == "building" else rng.uniform(1.8, 4.2)

        if math.hypot(ox - drone_spawn[0], oy - drone_spawn[1]) < 5.0:
            continue
        if any(math.hypot(ox - o.x, oy - o.y) < (rad + o.radius + 2.8) for o in obstacles):
            continue

        obs_id = len(obstacles) + 1
        obstacles.append(ObstacleCircle(obs_id=obs_id, x=ox, y=oy, radius=rad, height=height, kind=kind))

        color = {
            "building": "110,125,150,255",
            "tree": "45,170,70,255",
            "crate": "185,120,55,255",
            "pillar": "180,75,75,255",
        }[kind]
        oct_pts = []
        sides = 4 if kind in {"building", "crate"} else 8
        for k in range(sides):
            ang = (2.0 * math.pi * k) / sides + (math.pi / 4.0 if sides == 4 else 0.0)
            oct_pts.append(f"{ox + math.cos(ang) * rad:.2f},{oy + math.sin(ang) * rad:.2f}")
        poly_lines.append(
            f'    <poly id="obs_{obs_id}" type="obstacle_{kind}" color="{color}" fill="1" layer="2" shape="{" ".join(oct_pts)}"/>'
        )

    poly_lines.append("</additional>")
    add_path.write_text("\n".join(poly_lines) + "\n", encoding="utf-8")

    gui_cfg = """<viewsettings>
    <scheme name="real world"/>
    <delay value="50"/>
</viewsettings>
"""
    gui_cfg_path.write_text(gui_cfg, encoding="utf-8")

    sumocfg = f"""<configuration>
    <input>
        <net-file value="{net_path.name}"/>
        <route-files value="{routes_path.name}"/>
        <additional-files value="{add_path.name}"/>
    </input>
    <time>
        <begin value="0"/>
        <step-length value="0.05"/>
    </time>
    <gui_only>
        <gui-settings-file value="{gui_cfg_path.name}"/>
        <start value="true"/>
    </gui_only>
</configuration>
"""
    sumocfg_path.write_text(sumocfg, encoding="utf-8")
    return sumocfg_path, obstacles, drone_spawn
