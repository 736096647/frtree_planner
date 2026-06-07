"""
FRTree 2D Simulation — matches C++ FRTree algorithm exactly.

Features:
  - LiDAR simulation with 72 rays
  - Curvature-based interest point detection (matching C++ computeCurvature)
  - Full FRTree pipeline: decompose → sort → build tree → select → plan path
  - Node commitment (visited_=true) with sub-goal tracking (center_list_[2])
  - Backtrack mechanism: dead-end → back to parent → try sibling
  - Dead-end / visited region marking via SeedDecomp polyhedrons
  - Replan triggers matching C++ replanCheckCallback
  - Interactive matplotlib visualization

Controls: Mouse click = goal | r = reset | q = quit
"""

import numpy as np
import sys
import os

# Ensure the project parent is on sys.path for "frtree_planner.xxx" imports
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.patches import Polygon as MplPolygon, Rectangle, Ellipse

from frtree_planner.frtree.planner import FRTreePlanner
from frtree_planner.decomp.line_segment import LineSegment
from frtree_planner.geometry.geometric_utils import cal_vertices_2d

# ============================================================================
# Obstacle definitions
# ============================================================================
OBSTACLES = [
    (2.5, 0.5, 0.4, 1.8),      # right side
    (-1.5, 2.0, 1.2, 0.5),     # top-left
    (0.5, -2.0, 1.8, 0.5),     # bottom center
    (-2.5, -2.0, 0.6, 1.5),    # near start, blocks right
    (3.5, -2.5, 0.5, 1.0),     # bottom right
    (-4.0, 0.0, 0.5, 1.5),     # left side
    (-0.5, 0.0, 0.4, 0.4),     # center small
]

ROBOT_SIZE = (0.5, 0.3)         # length, width

# ============================================================================
# FSM states (matching C++ enum FSM_EXEC_STATE)
# ============================================================================
class FSMState:
    INIT = 0
    PLAN = 1         # GEN_NEW_GLOBAL equivalent
    EXEC = 2         # EXEC_LOCAL equivalent
    REPLAN = 3       # REPLAN_TRAJ equivalent


# ============================================================================
# FRTreeSimulation
# ============================================================================
class FRTreeSimulation:
    """2D FRTree navigation simulation."""

    def __init__(self):
        # Robot
        self.robot_pos = np.array([-3.5, -3.5], dtype=np.float64)
        self.robot_yaw = 0.0

        # Goal
        self.goal_pos = np.array([3.5, 3.5], dtype=np.float64)
        self.goal_active = True
        self.goal_reached = False

        # Obstacle point cloud (for decomposition)
        self.obs_pts = self._make_obs_cloud()

        # FRTree planner
        self.planner: FRTreePlanner = FRTreePlanner(self.obs_pts)
        self.current_path: list = []
        self.path_history: list = []

        # FSM
        self.fsm_state = FSMState.INIT
        self.plan_needed = True

        # Display data
        self.display_branches: list = []      # [(near, far), ...]
        self.display_polys: list = []          # polyhedrons to display
        self.display_ellipsoids: list = []     # ellipsoids to display
        self.display_best_idx: int = -1

        # Replan counters (matching C++ replanCheckCallback)
        self.no_interest_1 = False
        self.no_interest_2 = False
        self.no_ahead_1 = False
        self.no_ahead_2 = False
        self.no_ahead_3 = False
        self.no_ahead_4 = False

        # Stuck detection
        self.stuck_pos = None
        self.stuck_count = 0

        # Matplotlib
        self.fig, self.ax = plt.subplots(figsize=(11, 9))
        self.fig.canvas.manager.set_window_title('FRTree Planner')
        self._connect_events()
        self.status_text = self.ax.text(
            0.02, 0.98, '', transform=self.ax.transAxes,
            verticalalignment='top', fontfamily='monospace', fontsize=9,
            color='white', bbox=dict(boxstyle='round', facecolor='black', alpha=0.7))

    # ==================================================================
    # Main update loop
    # ==================================================================

    def update(self, frame):
        ax = self.ax
        ax.clear()
        self._setup_axes()

        dist_to_goal = np.linalg.norm(self.robot_pos - self.goal_pos)

        # --- FSM: INIT ---
        if self.fsm_state == FSMState.INIT:
            if self.goal_active:
                self.fsm_state = FSMState.PLAN
                self.plan_needed = True

        # --- FSM: Check goal reached ---
        if dist_to_goal < 0.4 and self.goal_active:
            self.goal_reached = True
            self.goal_active = False
            self.current_path = []

        # --- Replan check (matching C++ replanCheckCallback) ---
        need_replan = False

        if self.goal_active and self.fsm_state == FSMState.EXEC:
            sub_goal = self.planner.sub_goal

            # Condition 1: Near sub-goal (C++: dist < 0.15m, we use 0.25m for 2D)
            if sub_goal is not None and not self.planner.backtrack_flag:
                if np.linalg.norm(self.robot_pos - sub_goal) < 0.25:
                    if not self.planner.goal_in_first_two:
                        need_replan = True

            # Condition 2: No interest rays (C++: 3 consecutive ticks)
            if len(self.display_branches) == 0:
                if not self.no_interest_1:
                    self.no_interest_1 = True
                elif not self.no_interest_2:
                    self.no_interest_2 = True
                else:
                    need_replan = True
                    self.no_interest_1 = False
                    self.no_interest_2 = False
            else:
                self.no_interest_1 = False
                self.no_interest_2 = False

            # Condition 3: All rays away from committed direction > 100° (C++: 5 ticks)
            if (len(self.display_branches) > 0
                    and self.planner.committed_ray is not None
                    and not self.planner.backtrack_flag):
                lead = self.planner.committed_ray
                if np.linalg.norm(lead) > 0:
                    lead_u = lead[:2] / np.linalg.norm(lead[:2])
                    all_away = True
                    for _, far_pt in self.display_branches:
                        r = far_pt[:2] - self.robot_pos
                        if np.linalg.norm(r) > 0:
                            ru = r / np.linalg.norm(r)
                            angle = np.arccos(np.clip(np.dot(lead_u, ru), -1, 1))
                            if angle < 100.0 / 180.0 * np.pi:
                                all_away = False
                                break
                    if all_away:
                        if not self.no_ahead_1:
                            self.no_ahead_1 = True
                        elif not self.no_ahead_2:
                            self.no_ahead_2 = True
                        elif not self.no_ahead_3:
                            self.no_ahead_3 = True
                        elif not self.no_ahead_4:
                            self.no_ahead_4 = True
                        else:
                            need_replan = True
                            self.no_ahead_1 = self.no_ahead_2 = False
                            self.no_ahead_3 = self.no_ahead_4 = False
                    else:
                        self.no_ahead_1 = self.no_ahead_2 = False
                        self.no_ahead_3 = self.no_ahead_4 = False

            # Condition 4: Physically stuck (>80 frames, <1cm movement)
            if self.stuck_pos is None:
                self.stuck_pos = self.robot_pos.copy()
                self.stuck_count = 0
            else:
                self.stuck_count += 1
                moved = np.linalg.norm(self.robot_pos - self.stuck_pos)
                if moved > 0.2 or self.stuck_count > 150:
                    self.stuck_pos = self.robot_pos.copy()
                    self.stuck_count = 0
                elif self.stuck_count > 80 and moved < 0.01:
                    # Truly stuck — mark as dead-end and backtrack
                    if (self.planner.current_node is not None
                            and not self.planner.current_node.root
                            and self.planner.current_node.parent is not None
                            and not self.planner.backtrack_flag):
                        self.planner.current_node.dead_end = True
                        self.planner.mark_dead_end(
                            self.planner.current_node.replan_pos)
                        self.planner.graph.points_for_backtrack = [
                            self.planner.current_node.parent.replan_pos.copy()]
                        self.planner.graph.nodes_for_backtrack = [
                            self.planner.current_node]
                        self.planner.current_node = (
                            self.planner.current_node.parent)
                        self.planner.backtrack_flag = True
                    need_replan = True
                    self.stuck_pos = self.robot_pos.copy()
                    self.stuck_count = 0

            if need_replan:
                self.fsm_state = FSMState.REPLAN

        # --- Execute state machine ---
        if self.goal_active:
            if self.fsm_state == FSMState.PLAN or (self.plan_needed and self.fsm_state != FSMState.INIT):
                self._do_plan()
                self.fsm_state = FSMState.EXEC
            elif self.fsm_state == FSMState.REPLAN:
                self._do_replan()
                self.fsm_state = FSMState.EXEC

        # --- Follow path ---
        if self.goal_active and len(self.current_path) > 1:
            self._follow_path(self.current_path)

        # --- Check backtrack sub-goal ---
        if (self.planner.backtrack_flag
                and self.planner.sub_goal is not None
                and self.planner.graph.points_for_backtrack):
            d_sub = np.linalg.norm(self.robot_pos - self.planner.sub_goal)
            if d_sub < 0.6:
                done = self.planner.acknowledge_subgoal()
                if done:
                    self.fsm_state = FSMState.REPLAN

        # --- Draw ---
        self._draw_obstacles(ax)
        self._draw_polyhedrons(ax)
        self._draw_ellipsoids(ax)
        self._draw_branches(ax)
        self._draw_path(ax)
        self._draw_tree_edges(ax)
        self._draw_robot(ax)
        self._draw_goal(ax)
        self._draw_status(dist_to_goal)
        return []

    # ==================================================================
    # Planning pipeline
    # ==================================================================

    def _do_plan(self):
        """Initial planning (GEN_NEW_GLOBAL)."""
        self.plan_needed = False
        self.display_polys = []
        self.display_ellipsoids = []
        self.display_branches = []
        self.display_best_idx = -1

        interest = self._detect_interest()
        success, path = self.planner.plan(
            interest, self.robot_pos, self.goal_pos)
        # Collect AFTER plan — current_node has polys now
        self._collect_display_data(interest)
        if success and path:
            self.current_path = path
        else:
            self.current_path = FRTreePlanner._interpolate_path(
                [self.robot_pos, self.goal_pos])

    def _do_replan(self):
        """Replanning (REPLAN_TRAJ)."""
        self.plan_needed = False
        self.display_polys = []
        self.display_ellipsoids = []
        self.display_branches = []
        self.display_best_idx = -1

        interest = self._detect_interest()
        success, path = self.planner.replan(
            interest, self.robot_pos, self.goal_pos)
        # Collect AFTER replan — current_node has polys now
        self._collect_display_data(interest)
        if success and path:
            self.current_path = path
        else:
            # Fallback: try direct to goal
            self.current_path = FRTreePlanner._interpolate_path(
                [self.robot_pos, self.goal_pos])

    def _collect_display_data(self, interest_rays):
        """Collect polyhedrons, ellipsoids, branches for display."""
        # Polyhedrons from ALL children of root (full FRTree first level)
        root = self.planner.graph.root_node
        if root is not None:
            for child in root.children:
                for poly in child.polys[:2]:  # first 2 polys of each branch
                    if poly not in self.display_polys:
                        self.display_polys.append(poly)
        # Also include committed node's polys
        for poly in self.planner.current_polys:
            if poly not in self.display_polys:
                self.display_polys.append(poly)

        # Branches and ellipsoids
        robot_pos = self.robot_pos
        for angle, far_pt in interest_rays:
            near_pt = robot_pos + 0.05 * (np.asarray(far_pt)[:2] - robot_pos)
            self.display_branches.append((near_pt, np.asarray(far_pt)[:2]))

            # One ellipsoid per branch for display
            dir_vec = np.asarray(far_pt)[:2] - robot_pos
            dist = np.linalg.norm(dir_vec)
            if dist > 0.3:
                d = dir_vec / dist
                cd = min(dist, 3.0)
                p1 = near_pt + 0.05 * d * cd
                p2 = near_pt + 0.45 * d * cd
                try:
                    line = LineSegment(p1, p2)
                    line.set_local_bbox(np.array([0.7, 0.4]))
                    line.set_obs(self.obs_pts)
                    line.dilate(0.1)
                    ell = line.get_ellipsoid()
                    if ell is not None:
                        self.display_ellipsoids.append(ell)
                except Exception:
                    pass

        # Best branch = closest to committed direction
        if self.planner.committed_ray is not None and self.display_branches:
            lead = self.planner.committed_ray[:2]
            nrm = np.linalg.norm(lead)
            if nrm > 0:
                lead_u = lead / nrm
                best_dot = -2.0
                for i, (_, far) in enumerate(self.display_branches):
                    r = far[:2] - robot_pos
                    rn = np.linalg.norm(r)
                    if rn > 0:
                        dot = np.dot(r / rn, lead_u)
                        if dot > best_dot:
                            best_dot = dot
                            self.display_best_idx = i

    # ==================================================================
    # Interest detection
    # ==================================================================

    def _simulate_lidar(self, n_rays: int = 72):
        """Simulate LiDAR scan."""
        rays = []
        for i in range(n_rays):
            a = 2.0 * np.pi * i / n_rays
            d = np.array([np.cos(a), np.sin(a)])
            hit = self._raycast(d, 5.0)
            rays.append((a, d, hit))
        return rays

    def _detect_interest(self):
        """
        Curvature-based interest point detection.
        C++: computeCurvature (window=5) + pickCornerPoints + pruneSimilarRaysInxyPlane
        """
        rays = self._simulate_lidar(72)
        hits = np.array([r[2] for r in rays])
        N = len(hits)
        if N < 11:
            return []

        # Curvature with window=5
        curv = np.zeros(N)
        w = 5
        for i in range(N):
            left = (i - w) % N
            right = (i + w) % N
            diff = hits[left] + hits[right] - 2.0 * hits[i]
            curv[i] = np.dot(diff, diff)

        thresh = np.percentile(curv, 75)
        interest = []
        picked = set()

        for i in np.argsort(-curv):
            if curv[i] < thresh or len(interest) >= 8:
                break
            if any(min(abs(i - j), N - abs(i - j)) < 8 for j in picked):
                continue
            picked.add(i)
            hit = hits[i]
            if np.linalg.norm(hit - self.robot_pos) > 0.3:
                interest.append((rays[i][0], hit))

        # Always include direction toward goal as an interest ray
        dist_to_goal = np.linalg.norm(self.goal_pos - self.robot_pos)
        ga = np.arctan2(self.goal_pos[1] - self.robot_pos[1],
                        self.goal_pos[0] - self.robot_pos[0])
        d2g = (self.goal_pos - self.robot_pos) / dist_to_goal
        goal_pt = self.robot_pos + d2g * min(dist_to_goal, 3.0)
        interest.append((ga, goal_pt))

        return interest

    # ==================================================================
    # Ray casting
    # ==================================================================

    def _raycast(self, d: np.ndarray, max_r: float) -> np.ndarray:
        o = self.robot_pos
        h = o + d * max_r
        bt = max_r
        for cx, cy, hw, hh in OBSTACLES:
            tmin, tmax = -1e10, 1e10
            for i in range(2):
                lo = (cx - hw - o[i]) if i == 0 else (cy - hh - o[i])
                hi = (cx + hw - o[i]) if i == 0 else (cy + hh - o[i])
                if abs(d[i]) < 1e-10:
                    if lo > 0 or hi < 0:
                        tmin = float('inf')
                        break
                else:
                    tl, th = lo / d[i], hi / d[i]
                    if tl > th:
                        tl, th = th, tl
                    tmin, tmax = max(tmin, tl), min(tmax, th)
            if 0.001 < tmin <= tmax and tmin < bt:
                bt = tmin
                h = o + d * tmin
        return h

    def _ray_intersects(self, s: np.ndarray, e: np.ndarray) -> bool:
        v = e - s
        dist = np.linalg.norm(v)
        if dist < 1e-6:
            return False
        d = v / dist
        for cx, cy, hw, hh in OBSTACLES:
            tmin, tmax = -1e10, 1e10
            for i in range(2):
                lo = (cx - hw - s[i]) if i == 0 else (cy - hh - s[i])
                hi = (cx + hw - s[i]) if i == 0 else (cy + hh - s[i])
                if abs(d[i]) < 1e-10:
                    if lo > 0 or hi < 0:
                        tmin = float('inf')
                        break
                else:
                    tl, th = lo / d[i], hi / d[i]
                    if tl > th:
                        tl, th = th, tl
                    tmin, tmax = max(tmin, tl), min(tmax, th)
            if 0 < tmin <= tmax and tmin < dist:
                return True
        return False

    # ==================================================================
    # Path following
    # ==================================================================

    def _follow_path(self, path):
        path_arr = np.array(path)
        dists = np.linalg.norm(path_arr - self.robot_pos, axis=1)
        nearest = np.argmin(dists)
        look_ahead = min(nearest + 5, len(path_arr) - 1)
        target = path_arr[look_ahead]

        to_target = target - self.robot_pos
        d = np.linalg.norm(to_target)
        if d > 0.02:
            vel = to_target / d * min(0.5, d * 2.0)
            self.robot_yaw = np.arctan2(to_target[1], to_target[0])
            self._move(vel)

        self.path_history.append(self.robot_pos.copy())

    # ==================================================================
    # Movement + collision
    # ==================================================================

    def _move(self, vel):
        step = vel * 0.1
        if not self._is_coll(self.robot_pos + step):
            self.robot_pos += step
            return

        # Wall sliding
        best_pos = None
        best_dist = 0.0
        for sa in [0.3, -0.3, 0.6, -0.6, 0.9, -0.9, 1.2, -1.2]:
            c, s = np.cos(sa), np.sin(sa)
            sv = np.array([c * step[0] - s * step[1],
                           s * step[0] + c * step[1]])
            for scale in [1.0, 0.7, 0.5, 0.3]:
                sp = self.robot_pos + sv * scale
                if not self._is_coll(sp) and abs(sp[0]) < 5 and abs(sp[1]) < 5:
                    d = np.linalg.norm(sp - self.robot_pos)
                    if d > best_dist:
                        best_dist = d
                        best_pos = sp
        if best_pos is not None:
            self.robot_pos = best_pos
            return

        # Backup
        rev = -vel * 0.5
        for scale in [1.0, 1.5, 2.0]:
            sp = self.robot_pos + rev * scale
            if not self._is_coll(sp) and abs(sp[0]) < 5 and abs(sp[1]) < 5:
                self.robot_pos = sp
                return

    def _is_coll(self, p):
        if abs(p[0]) > 5 or abs(p[1]) > 5:
            return True
        for cx, cy, hw, hh in OBSTACLES:
            if abs(p[0] - cx) < hw + 0.08 and abs(p[1] - cy) < hh + 0.08:
                return True
        return False

    # ==================================================================
    # Obstacle cloud
    # ==================================================================

    def _make_obs_cloud(self, spacing: float = 0.2):
        pts = []
        for cx, cy, hw, hh in OBSTACLES:
            for x in np.arange(cx - hw, cx + hw + spacing, spacing):
                for y in np.arange(cy - hh, cy + hh + spacing, spacing):
                    pts.append(np.array([x, y], dtype=np.float64))
        return pts

    def reset(self):
        self.robot_pos = np.array([-3.5, -3.5], dtype=np.float64)
        self.robot_yaw = 0.0
        self.goal_active = True
        self.goal_reached = False
        self.path_history = [self.robot_pos.copy()]
        self.current_path = []
        self.fsm_state = FSMState.INIT
        self.plan_needed = True
        self.stuck_pos = None
        self.stuck_count = 0
        self.no_interest_1 = self.no_interest_2 = False
        self.no_ahead_1 = self.no_ahead_2 = self.no_ahead_3 = self.no_ahead_4 = False
        self.display_polys = []
        self.display_ellipsoids = []
        self.display_branches = []
        self.display_best_idx = -1
        self.planner = FRTreePlanner(self.obs_pts)

    # ==================================================================
    # Drawing
    # ==================================================================

    def _setup_axes(self):
        self.ax.set_xlim(-5.5, 5.5)
        self.ax.set_ylim(-5.5, 5.5)
        self.ax.set_aspect('equal')
        self.ax.set_title('FRTree Planner — Click=Goal | r=Reset | q=Quit', fontsize=12)
        self.ax.grid(True, alpha=0.2)

    def _draw_obstacles(self, ax):
        for cx, cy, hw, hh in OBSTACLES:
            ax.add_patch(Rectangle((cx - hw, cy - hh), 2 * hw, 2 * hh,
                                   facecolor='dimgray', edgecolor='black',
                                   linewidth=1.5, alpha=0.7))

    def _draw_polyhedrons(self, ax):
        for poly in self.display_polys:
            try:
                verts = cal_vertices_2d(poly)
                if len(verts) >= 3:
                    ax.add_patch(MplPolygon(
                        np.array(verts),
                        facecolor='lightblue', alpha=0.22,
                        edgecolor='steelblue', linewidth=1.0, zorder=1))
            except Exception:
                pass

    def _draw_ellipsoids(self, ax):
        for e in self.display_ellipsoids:
            try:
                C = e.C_
                d = e.d_
                vals, vecs = np.linalg.eigh(C @ C.T)
                w = 2.0 * np.sqrt(max(vals[0], 0.001))
                h = 2.0 * np.sqrt(max(vals[1], 0.001))
                ang = np.degrees(np.arctan2(vecs[1, 0], vecs[0, 0]))
                # Skip degenerate (near-zero size) ellipsoids
                if w < 0.05 and h < 0.05:
                    continue
                ax.add_patch(Ellipse(
                    (d[0], d[1]), w, h, angle=ang,
                    facecolor='lightcoral', alpha=0.25,
                    edgecolor='darkred', linewidth=1.2, zorder=1))
            except Exception:
                pass

    def _draw_branches(self, ax):
        for i, (near, far) in enumerate(self.display_branches):
            is_best = (i == self.display_best_idx)
            ax.plot([near[0], far[0]], [near[1], far[1]],
                    color='gold' if is_best else 'cyan',
                    linewidth=2.5 if is_best else 0.8,
                    alpha=1.0 if is_best else 0.35, zorder=2)
            if is_best:
                ax.scatter(far[0], far[1], color='gold', s=80, marker='*',
                           zorder=5, edgecolors='black', linewidths=0.5)

    def _draw_path(self, ax):
        if len(self.current_path) > 1:
            p = np.array(self.current_path)
            ax.plot(p[:, 0], p[:, 1], color='lime', linewidth=3, zorder=3)
        if len(self.path_history) > 1:
            t = np.array(self.path_history[-300:])
            ax.plot(t[:, 0], t[:, 1], color='green', linewidth=1, alpha=0.4, zorder=2)
        # Sub-goal
        sg = self.planner.sub_goal
        if sg is not None:
            ax.scatter(sg[0], sg[1], color='orange', s=70,
                       marker='D', zorder=6, edgecolors='black', linewidths=0.5)

    def _draw_tree_edges(self, ax):
        """Draw FRTree edges (parent → child connections)."""
        def _draw(node):
            if node is None:
                return
            for child in node.children:
                if node.replan_pos is not None and child.replan_pos is not None:
                    ax.plot([node.replan_pos[0], child.replan_pos[0]],
                            [node.replan_pos[1], child.replan_pos[1]],
                            color='magenta', linewidth=1.5, alpha=0.6,
                            linestyle='--', zorder=4)
                _draw(child)

        if self.planner is not None:
            if self.planner.graph.root_node is not None:
                _draw(self.planner.graph.root_node)
            if self.planner.backtrack_node is not None:
                _draw(self.planner.backtrack_node)

    def _draw_robot(self, ax):
        l, w = ROBOT_SIZE
        c, s = np.cos(self.robot_yaw), np.sin(self.robot_yaw)
        R = np.array([[c, -s], [s, c]])
        corners = np.array([
            self.robot_pos + R @ v for v in
            [[l / 2, w / 2], [l / 2, -w / 2],
             [-l / 2, -w / 2], [-l / 2, w / 2]]
        ])
        ax.add_patch(MplPolygon(corners, facecolor='cyan', edgecolor='darkblue',
                                linewidth=2, zorder=7))
        h = self.robot_pos + np.array([c, s]) * 0.4
        ax.plot([self.robot_pos[0], h[0]], [self.robot_pos[1], h[1]],
                color='darkblue', linewidth=2, zorder=7)

    def _draw_goal(self, ax):
        color = 'gray' if self.goal_reached else 'red'
        ax.scatter(self.goal_pos[0], self.goal_pos[1], color=color, s=150,
                   marker='*', zorder=8, edgecolors='darkred', linewidths=1.5)
        if self.goal_reached:
            ax.text(self.robot_pos[0], self.robot_pos[1] + 0.5, 'GOAL!',
                    color='lime', fontsize=18, fontweight='bold',
                    ha='center', zorder=9)

    def _draw_status(self, dist):
        sg = self.planner.sub_goal
        sg_str = f"({sg[0]:.2f},{sg[1]:.2f})" if sg is not None else "None"
        bt = "YES" if self.planner.backtrack_flag else "NO"

        def _count_nodes(node):
            if node is None:
                return 0
            return 1 + sum(_count_nodes(c) for c in node.children)

        n_nodes = _count_nodes(self.planner.graph.root_node) if self.planner else 0
        state_names = {FSMState.INIT: "INIT", FSMState.PLAN: "PLAN",
                       FSMState.EXEC: "EXEC", FSMState.REPLAN: "REPLAN"}
        st = state_names.get(self.fsm_state, "???")

        self.status_text.set_text(
            f"FSM: {st}  |  Pos: ({self.robot_pos[0]:.2f},{self.robot_pos[1]:.2f})  "
            f"Goal: ({self.goal_pos[0]:.2f},{self.goal_pos[1]:.2f})  Dist: {dist:.2f}m\n"
            f"Branches: {len(self.display_branches)}  Tree: {n_nodes} nodes  "
            f"Backtrack: {bt}  Sub-goal: {sg_str}\n"
            f"{'★ GOAL REACHED! Click to set new goal' if self.goal_reached else 'Following committed path...'}"
        )

    # ==================================================================
    # Events
    # ==================================================================

    def _connect_events(self):
        def click(e):
            if e.inaxes != self.ax or e.xdata is None:
                return
            self.goal_pos = np.array([e.xdata, e.ydata], dtype=np.float64)
            self.goal_active = True
            self.goal_reached = False
            self.current_path = []
            self.path_history = [self.robot_pos.copy()]
            self.fsm_state = FSMState.PLAN
            self.plan_needed = True
            self.stuck_pos = None
            self.stuck_count = 0
            self.planner = FRTreePlanner(self.obs_pts)

        def key(e):
            if e.key == 'r':
                self.reset()
            elif e.key == 'q':
                plt.close(self.fig)

        self.fig.canvas.mpl_connect('button_press_event', click)
        self.fig.canvas.mpl_connect('key_press_event', key)

    def run(self):
        print("FRTree Planner — C++ Algorithm Match")
        print("  Click = Goal | r = Reset | q = Quit")
        print(f"  Start: {self.robot_pos} → Goal: {self.goal_pos}")
        self.ani = animation.FuncAnimation(
            self.fig, self.update, frames=None, interval=50, cache_frame_data=False)
        plt.tight_layout()
        plt.show()


# ============================================================================
# Main
# ============================================================================
if __name__ == "__main__":
    FRTreeSimulation().run()
