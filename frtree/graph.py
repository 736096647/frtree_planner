"""
FRTree graph data structures — matches C++ global_graph.h exactly.

GraphNode: struct with replan_pos, polys, center_list, cost_to_goal,
           dead_end, visited, obstacle, leading_ray, parent, children.

FRTreeGraph: GlobalGraph with root node, goal, backtrack queues.
"""

import numpy as np
from typing import List, Optional


class GraphNode:
    """
    Equivalent to C++ struct GraphNode in global_graph.h.

    Each node represents a candidate navigation direction from the parent.
    The robot commits to a node (visited_=true) until reaching its sub-goal
    (center_list_[2] = center of the second polyhedron).
    """

    __slots__ = (
        'replan_pos',          # (2,) np.ndarray — sub-goal position
        'polys',               # list[Polyhedron] — [poly0, poly1, poly2]
        'center_list',         # list[(2,) ndarray]
        'cost_to_goal',        # float
        'dead_end',            # bool
        'visited',             # bool
        'obstacle',            # bool — early replan due to collision
        'original_replan_pos', # (2,) ndarray — saved before obstacle set
        'root',                # bool
        'leading_ray',         # (2,) ndarray — direction from parent
        'parent',              # GraphNode | None
        'children',            # list[GraphNode]
    )

    def __init__(self):
        self.replan_pos = None          # Eigen::Vector3d
        self.polys = []                 # vec_E<Polyhedron3D>
        self.center_list = []           # vector<Eigen::Vector3d>
        self.cost_to_goal = 0.0         # double
        self.dead_end = False           # bool dead_end_
        self.visited = False            # bool visited_
        self.obstacle = False           # bool obstacle_
        self.original_replan_pos = None # Eigen::Vector3d
        self.root = False               # bool root
        self.leading_ray = None         # Eigen::Vector3d
        self.parent = None              # GraphNode*
        self.children = []              # vector<GraphNode*>

    @property
    def sub_goal(self) -> Optional[np.ndarray]:
        """Sub-goal = center_list_[2] (center of second polyhedron)."""
        if len(self.center_list) >= 3:
            return self.center_list[2][:2].copy()
        return None

    @property
    def intersection_center(self) -> Optional[np.ndarray]:
        """center_list_[1] = intersection center of first two polyhedrons."""
        if len(self.center_list) >= 2:
            return self.center_list[1][:2].copy()
        return None

    def has_valid_centers(self) -> bool:
        """Check if center_list has at least 3 entries (poly0, inter, poly1)."""
        return len(self.center_list) >= 3

    def travel_distance(self) -> float:
        """Distance from center_list_[0] to center_list_[2]."""
        if not self.has_valid_centers():
            return 0.0
        return float(np.linalg.norm(
            self.center_list[2][:2] - self.center_list[0][:2]))

    def __repr__(self):
        pos_str = (f"({self.replan_pos[0]:.2f},{self.replan_pos[1]:.2f})"
                   if self.replan_pos is not None else "None")
        return (f"GraphNode(pos={pos_str}, children={len(self.children)}, "
                f"cost={self.cost_to_goal:.2f}, dead={self.dead_end}, "
                f"visited={self.visited}, root={self.root})")


class FRTreeGraph:
    """
    Equivalent to C++ class GlobalGraph in global_graph.h.

    Manages the root node, goal position, and backtrack queues.
    """

    def __init__(self):
        self.root_node: Optional[GraphNode] = None
        self.goal: Optional[np.ndarray] = None          # Eigen::Vector3d
        self.points_for_backtrack: List[np.ndarray] = [] # vector<Eigen::Vector3d>
        self.nodes_for_backtrack: List[GraphNode] = []   # vector<GraphNode*>

    def set_start_node(self, start_pos: np.ndarray):
        """Create the root node at start_pos. C++: setStartNode()."""
        self.root_node = GraphNode()
        self.root_node.replan_pos = np.asarray(start_pos, dtype=np.float64).copy()
        self.root_node.parent = None
        self.root_node.root = True
        self.root_node.leading_ray = np.zeros(2)

    def set_goal(self, goal: np.ndarray):
        """Set the goal position. C++: setGoal()."""
        self.goal = np.asarray(goal, dtype=np.float64).copy()

    def clear_backtrack(self):
        """Clear all backtrack state."""
        self.points_for_backtrack.clear()
        self.nodes_for_backtrack.clear()

    def has_backtrack_targets(self) -> bool:
        """Check if there are remaining backtrack targets."""
        return (len(self.points_for_backtrack) > 0
                and len(self.nodes_for_backtrack) > 0)
