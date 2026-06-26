import numpy as np
import cv2
import math
import matplotlib.pyplot as plt
import random
 
# -------------------------
# 1. Load & calibration
# -------------------------
def load_occupancy_map(map_path, meters_per_pixel=0.01):
    """Load a grayscale image and convert to a 0/255 binary occupancy map.
    Returns (map_bin, meters_per_pixel).
    map_bin[y,x] == 0 -> obstacle, 255 -> free
    """
    img = cv2.imread(map_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Map not found: {map_path}")
    map_bin = np.where(img > 127, 255, 0).astype(np.uint8)
    print(f"Loaded map {img.shape}, mpp={meters_per_pixel} m/pixel")
    return map_bin, meters_per_pixel
 
# -------------------------
# 2. Node class & utils
# -------------------------
class Node:
    def __init__(self, x, y):
        self.x = float(x)
        self.y = float(y)
        self.parent = None
        self.cost = 0.0  # cost-to-come in pixels (or meters if using metric)
 
def dist_nodes(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)
 
def dist_points(ax, ay, bx, by):
    return math.hypot(ax - bx, ay - by)
 
# -------------------------
# 3. Collision check
# -------------------------
def is_collision_free(n1, n2, occupancy):
    """Return True if straight segment n1->n2 lies inside free space.
    Samples along the line at approximately 1-pixel spacing.
    """
    x1, y1 = int(round(n1.x)), int(round(n1.y))
    x2, y2 = int(round(n2.x)), int(round(n2.y))
    dx = x2 - x1
    dy = y2 - y1
    num = int(max(abs(dx), abs(dy), 1))  # at least 1 sample
    xs = np.linspace(x1, x2, num, dtype=int)
    ys = np.linspace(y1, y2, num, dtype=int)
    H, W = occupancy.shape
    for x, y in zip(xs, ys):
        # bounds check
        if x < 0 or y < 0 or x >= W or y >= H:
            return False
        if occupancy[y, x] == 0:  # obstacle
            return False
    return True
 
# -------------------------
# 4. RRT* with rewiring
# -------------------------
def rrt_star_with_rewire(
    occupancy,
    start, goal,
    step_size=10,
    goal_radius=15,
    neighbor_radius=30,
    max_iter=2000,
    sample_goal_rate=0.05
):
    """
    occupancy: binary map (H,W), 0 obstacle, 255 free
    start, goal: (x, y) in pixels
    step_size, goal_radius, neighbor_radius: in pixels
    sample_goal_rate: probability to sample the goal directly (useful speed-up)
    """
    H, W = occupancy.shape
    start_node = Node(*start)
    goal_node = Node(*goal)
    nodes = [start_node]
 
    for it in range(max_iter):
        # -----------------------
        # 1) SAMPLE
        # -----------------------
        if random.random() < sample_goal_rate:
            rx, ry = goal_node.x, goal_node.y
        else:
            rx = random.randint(0, W - 1)
            ry = random.randint(0, H - 1)
 
        # reject samples that are on obstacles
        if occupancy[int(ry), int(rx)] == 0:
            continue
        rand = Node(rx, ry)
 
        # -----------------------
        # 2) NEAREST
        # -----------------------
        nearest = min(nodes, key=lambda n: dist_nodes(n, rand))
        dx = rand.x - nearest.x
        dy = rand.y - nearest.y
        d = math.hypot(dx, dy)
        if d == 0:
            continue
        ux, uy = dx / d, dy / d
 
        # -----------------------
        # 3) STEER (unit-vector)
        # -----------------------
        new_x = nearest.x + step_size * ux
        new_y = nearest.y + step_size * uy
        # clamp inside image
        new_x = min(max(new_x, 0.0), W - 1.0)
        new_y = min(max(new_y, 0.0), H - 1.0)
        new_node = Node(new_x, new_y)
 
        # set default parent and cost (via nearest)
        new_node.parent = nearest
        new_node.cost = nearest.cost + dist_nodes(nearest, new_node)
 
        # -----------------------
        # 4) COLLISION (nearest->new)
        # -----------------------
        if not is_collision_free(nearest, new_node, occupancy):
            continue
 
        # -----------------------
        # 5) NEIGHBORS (within radius)
        # -----------------------
        neighbors = []
        for n in nodes:
            if dist_nodes(n, new_node) <= neighbor_radius:
                if is_collision_free(n, new_node, occupancy):
                    neighbors.append(n)
 
        # -----------------------
        # 6) CHOOSE BEST PARENT (min cost)
        # -----------------------
        for n in neighbors:
            tentative_cost = n.cost + dist_nodes(n, new_node)
            if tentative_cost < new_node.cost:
                new_node.parent = n
                new_node.cost = tentative_cost
 
        # -----------------------
        # 7) ADD NEW NODE
        # -----------------------
        nodes.append(new_node)
 
        # -----------------------
        # 8) REWIRE NEIGHBORS (try to improve their cost via new_node)
        # -----------------------
        for n in neighbors:
            # cost if rewire n via new_node
            new_cost = new_node.cost + dist_nodes(new_node, n)
            if new_cost + 1e-6 < n.cost:  # small epsilon for numerical stability
                # check collision new_node -> n (we already checked n->new_node earlier)
                if is_collision_free(new_node, n, occupancy):
                    n.parent = new_node
                    n.cost = new_cost
 
        # -----------------------
        # 9) GOAL CHECK
        # -----------------------
        if dist_nodes(new_node, goal_node) <= goal_radius:
            # ensure final connection is collision-free
            if is_collision_free(new_node, goal_node, occupancy):
                goal_node.parent = new_node
                goal_node.cost = new_node.cost + dist_nodes(new_node, goal_node)
                print(f"Goal reached at iteration {it}")
                break
 
    # -----------------------
    # 10) EXTRACT PATH
    # -----------------------
    path = []
    cur = goal_node
    # if goal_node.parent is None -> no connection was found
    if cur.parent is None:
        print("No path found to goal.")
        return None
 
    while cur is not None:
        path.append((cur.x, cur.y))
        cur = cur.parent
    path.reverse()
    return np.array(path), nodes
 
# -------------------------
# 5. Path derivatives and kinematics
# -------------------------
def compute_path_derivatives(path_pixels, meters_per_pixel, dt=0.1):
    """Return vx, vy arrays in m/s. path_pixels: Nx2 array."""
    path_m = path_pixels * meters_per_pixel
    # if only two points, gradient still works but be careful
    vx = np.gradient(path_m[:, 0], dt)
    vy = np.gradient(path_m[:, 1], dt)
    return vx, vy
 
def compute_wheel_commands(vx, vy, wheel_base=0.5, wheel_radius=0.05, dt=0.1):
    """Convert global vx,vy arrays to wheel angular speeds (rad/s)."""
    # heading (theta) and yaw rate
    theta = np.arctan2(vy, vx)  # array
    omega = np.gradient(theta, dt)  # rad/s
    # forward velocity in body frame: project global velocity on heading
    v_forward = np.sqrt(vx**2 + vy**2)  # magnitude
    # left/right linear wheel speeds
    vl = v_forward - (wheel_base / 2.0) * omega
    vr = v_forward + (wheel_base / 2.0) * omega
    # convert to angular speeds (rad/s)
    wl = vl / wheel_radius
    wr = vr / wheel_radius
    return v_forward, omega, wl, wr
 
# -------------------------
# 6. Demo main
# -------------------------
def main():
    map_path = "occupancy_map_calibrated.png"
    occupancy, mpp = load_occupancy_map(map_path, meters_per_pixel=0.01)
 
    # start & goal in pixels (ensure these are in free space)
    start = (50, 400)
    goal = (580, 80)
 
    path_res = rrt_star_with_rewire(
        occupancy,
        start, goal,
        step_size=12,
        goal_radius=16,
        neighbor_radius=30,
        max_iter=5000,
        sample_goal_rate=0.05
    )
 
    if path_res is None:
        return
    path, nodes = path_res
 
    # compute derivatives and wheel commands (m/s and rad/s)
    vx, vy = compute_path_derivatives(path, mpp, dt=0.1)
    v, omega, wl, wr = compute_wheel_commands(vx, vy, wheel_base=0.5, wheel_radius=0.05, dt=0.1)
 
    # plot map + path
    plt.figure(figsize=(8,6))
    plt.imshow(occupancy, cmap='gray', origin='upper')
    plt.plot(path[:,0], path[:,1], '-r', linewidth=2, label='RRT* path')
    plt.scatter(start[0], start[1], c='green', label='Start')
    plt.scatter(goal[0], goal[1], c='blue', label='Goal')
    plt.legend()
    plt.title("RRT* with Rewiring")
    plt.show()
 
    print("Via points (pixels):")
    print(path)
    print("Linear speeds (m/s) sample:", v[:6])
    print("Yaw rates (rad/s) sample:", omega[:6])
    print("Wheel speeds (rad/s) sample (left,right):", list(zip(wl[:6], wr[:6]))[:6])
 
if __name__ == "__main__":
    main()