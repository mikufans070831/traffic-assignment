# network.py
import json
import heapq
from collections import defaultdict
import math
import matplotlib.pyplot as plt

# ================================================================
# 读取路网
# ================================================================
def load_network(path):
    with open(path, "r", encoding="utf8") as f:
        data = json.load(f)

    # 提取节点
    node_names = data["nodes"]["name"]
    xs = data["nodes"]["x"]
    ys = data["nodes"]["y"]

    nodes = {}
    for name, x, y in zip(node_names, xs, ys):
        nodes[name] = {"x": x, "y": y}

    # 提取路段（双向）
    bet = data["links"]["between"]
    caps = data["links"]["capacity"]
    vmaxs = data["links"]["speedmax"]

    links = {}

    for b, cap, vmax in zip(bet, caps, vmaxs):
        u = b[0]
        v = b[1]

        # 计算距离（单位：千米）
        x1, y1 = nodes[u]["x"], nodes[u]["y"]
        x2, y2 = nodes[v]["x"], nodes[v]["y"]
        length = ((x1 - x2)**2 + (y1 - y2)**2)**0.5

        # 自由流时间 t0 = length / vmax （小时）
        t0 = length / vmax

        attr = {
            "length": length,
            "t0": t0,
            "capacity": cap,
            "speedmax": vmax
        }

        # 双向：注意我们把两个方向都作为单独的键（但属性对象可以相同）
        links[(u, v)] = dict(attr)
        links[(v, u)] = dict(attr)

    return nodes, links


# ================================================================
# 读取需求
# ================================================================
def load_demand(path):
    with open(path, "r", encoding="utf8") as f:
        data = json.load(f)

    demand = []
    for u, v, a in zip(data["from"], data["to"], data["amount"]):
        demand.append((u, v, float(a)))
    return demand


# ================================================================
# Dijkstra（可指定边耗时字典）
# ================================================================
def dijkstra_with_cost(nodes, links, origin, cost):
    dist = {node: float("inf") for node in nodes}
    prev = {node: None for node in nodes}
    dist[origin] = 0.0

    pq = [(0.0, origin)]
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist[u]:
            continue

        # 遍历从 u 出发的边
        for (x, y), attr in links.items():
            if x != u:
                continue
            c = cost.get((x, y), attr["t0"])
            nd = dist[u] + c
            if nd < dist[y]:
                dist[y] = nd
                prev[y] = u
                heapq.heappush(pq, (nd, y))

    return prev, dist


# 复原路径
def get_path(prev, origin, dest):
    path = []
    cur = dest
    while cur is not None and cur != origin:
        path.append(cur)
        cur = prev[cur]
    if cur is None:
        return None
    path.append(origin)
    path.reverse()
    return path


# ================================================================
# 全有全无 AON（使用指定 cost，默认自由流 t0）
# ================================================================
def all_or_nothing(nodes, links, demand, cost=None):
    """
    返回 flows: {(u,v): flow}
    cost: dict mapping (u,v)->cost; 若为 None 则使用 free-flow t0
    """
    if cost is None:
        cost = {lk: attr["t0"] for lk, attr in links.items()}

    flows = defaultdict(float)

    for origin, dest, amount in demand:
        prev, dist = dijkstra_with_cost(nodes, links, origin, cost)
        path = get_path(prev, origin, dest)
        if path is None:
            continue
        for i in range(len(path) - 1):
            u = path[i]; v = path[i+1]
            flows[(u, v)] += amount

    return flows


# ================================================================
# 增量分配 Incremental Assignment（使用 AON 子例程）
# ================================================================
def incremental_assignment(nodes, links, demand, increments=[0.25,0.25,0.25,0.25]):
    # 初始化链路流量为 0
    flow = {lk: 0.0 for lk in links}

    for w in increments:
        # 计算当前阻抗（考虑拥堵），函数与你给出的一样： t = t0 * (1 + (q/cap)^2)
        current_cost = {}
        for lk, attr in links.items():
            q = flow[lk]
            t0 = attr["t0"]
            cap = attr["capacity"]
            t = t0 * (1 + (q / cap) ** 2)
            current_cost[lk] = t

        # 本轮 AON（将每个 OD 的 w*amount 分配）
        partial_dem = [(o,d,a*w) for (o,d,a) in demand]
        result = all_or_nothing(nodes, links, partial_dem, cost=current_cost)

        # 累加流量
        for lk, add in result.items():
            flow[lk] += add

    return flow


# ================================================================
# 评估 / 统计（总出行时间、平均行程时间、VC 等）
# ================================================================
def evaluate_assignment(flows, links):
    total_time = 0.0
    total_flow = 0.0

    slowdown_list = []
    vc_list = []

    for (u, v), q in flows.items():
        attr = links[(u, v)]
        t0 = attr["t0"]
        cap = attr["capacity"]

        # 与分配一致的拥堵函数
        t = t0 * (1 + (q / cap) ** 2)

        total_time += q * t
        total_flow += q

        slowdown_list.append(t / t0 if t0>0 else 1.0)
        vc_list.append(q / cap if cap>0 else 0.0)

    ATT = (total_time / total_flow) if total_flow > 0 else 0.0

    return {
        "Total_Travel_Time": total_time,
        "Average_Travel_Time": ATT,
        "Avg_Slowdown_TT/FF": sum(slowdown_list) / len(slowdown_list) if slowdown_list else 0.0,
        "Max_VC": max(vc_list) if vc_list else 0.0,
        "Avg_VC": sum(vc_list) / len(vc_list) if vc_list else 0.0
    }


# ================================================================
# 可视化：绘制路网并在每条路段上标注该路段流量
# ================================================================
def plot_network(nodes, links, flows=None, title='Network flows', filename=None):
    """
    nodes: {name: {'x': , 'y': }}
    links: {(u,v): attr}
    flows: dict {(u,v): value}
    说明：
      - 若 links 包含双方向，我们只绘制每对节点一次（按有向边的顺序决定箭头方向）
      - 标注流量时避免重复：以无序对 {u,v} 来控制只标注一次（显示合并流或显示单向流）
    """
    if flows is None:
        flows = {lk: 0.0 for lk in links}

    fig, ax = plt.subplots(figsize=(8,6))
    # 节点位置
    for n, p in nodes.items():
        ax.scatter(p['x'], p['y'], s=60, c='black')
        ax.text(p['x'], p['y']+0.4, n, ha='center', va='bottom')

    drawn_pairs = set()
    # 为了可视化清晰，按无序对只绘制一条线，但同时用箭头表示主方向（流较大的方向）
    for (u,v), attr in links.items():
        pair = tuple(sorted((u,v)))
        if pair in drawn_pairs:
            continue
        # get both directed flows (may be zero or absent)
        f_uv = flows.get((u,v), 0.0)
        f_vu = flows.get((v,u), 0.0)

        # choose arrow from higher-flow direction (or u->v if equal)
        if f_uv >= f_vu:
            from_n, to_n = u, v
            main_flow = f_uv
            sec_flow = f_vu
        else:
            from_n, to_n = v, u
            main_flow = f_vu
            sec_flow = f_uv

        x1, y1 = nodes[from_n]['x'], nodes[from_n]['y']
        x2, y2 = nodes[to_n]['x'], nodes[to_n]['y']

        # linewidth scale
        max_flow = max(max(flows.values()) if flows else 1.0, 1.0)
        lw = 0.8 + 4.0 * math.sqrt((main_flow + sec_flow) / max_flow)  # combined magnitude influences width

        # draw line
        ax.plot([x1, x2], [y1, y2], linewidth=lw, solid_capstyle='round', zorder=1)

        # draw arrow showing main direction
        dx = x2 - x1; dy = y2 - y1
        # small offset so arrowhead not overlap node
        ax.arrow(x1 + 0.1*dx, y1 + 0.1*dy, 0.7*dx, 0.7*dy, head_width=0.4, length_includes_head=True, linewidth=0.5, zorder=2)

        # place label at midpoint: show u->v and v->u flows
        xm, ym = (x1 + x2)/2.0, (y1 + y2)/2.0
        label = f"{u}->{v}:{flows.get((u,v),0.0):.0f}\n{v}->{u}:{flows.get((v,u),0.0):.0f}"
        ax.text(xm, ym, label, fontsize=8, ha='center', va='center', bbox=dict(facecolor='white', alpha=0.6, boxstyle='round'))

        drawn_pairs.add(pair)

    ax.set_title(title)
    ax.set_aspect('equal', adjustable='box')
    ax.axis('off')
    if filename:
        plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.show()


# ================================================================
# 回答问题的函数：最快路径（自由流 / 已知流量）
# ================================================================
def shortest_path_freeflow(nodes, links, origin, dest):
    cost = {lk: attr["t0"] for lk, attr in links.items()}
    prev, dist = dijkstra_with_cost(nodes, links, origin, cost)
    path = get_path(prev, origin, dest)
    total_time = dist.get(dest, float('inf'))
    return path, total_time

def shortest_path_congested(nodes, links, flows, origin, dest):
    # 构造拥堵阻抗
    cost = {}
    for lk, attr in links.items():
        q = flows.get(lk, 0.0)
        t0 = attr["t0"]
        cap = attr["capacity"]
        t = t0 * (1 + (q / cap) ** 2)
        cost[lk] = t
    prev, dist = dijkstra_with_cost(nodes, links, origin, cost)
    path = get_path(prev, origin, dest)
    total_time = dist.get(dest, float('inf'))
    return path, total_time


# ================================================================
# 单一 OD 分析：列出所有最短路径（等阻抗）、路径时间，按等分策略给出链路流量与路径是否等时
# ================================================================
def find_all_shortest_paths(nodes, links, origin, dest, cost):
    # 使用 Dijkstra 得到 dist 和 predecessors 图（可能多个前驱）
    # 为找到所有最短路径，我们先求距离，然后反向搜索所有最短路径（限制路径数量以免爆炸）
    # 1) 得到单源最短距离
    dist = {node: float('inf') for node in nodes}
    dist[origin] = 0.0
    pq = [(0.0, origin)]
    preds = {node: [] for node in nodes}
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist[u]:
            continue
        for (x, y), attr in links.items():
            if x != u: continue
            c = cost.get((x, y), attr["t0"])
            nd = dist[u] + c
            if nd < dist[y] - 1e-12:
                dist[y] = nd
                preds[y] = [u]
                heapq.heappush(pq, (nd, y))
            elif abs(nd - dist[y]) <= 1e-12:
                preds[y].append(u)

    # 2) 从 dest 反向展开所有最短路径 up to a limit
    paths = []
    limit = 50  # 防止爆炸
    def backtrack(node, cur):
        if len(paths) >= limit:
            return
        if node == origin:
            paths.append(list(reversed(cur + [origin])))
            return
        for p in preds[node]:
            backtrack(p, cur + [node])

    if dist[dest] == float('inf'):
        return [], float('inf')
    backtrack(dest, [])
    # reverse each path to normal order (origin..dest)
    paths = [p for p in paths]
    return paths, dist[dest]


def single_od_analysis(nodes, links, origin, dest, demand):
    # 不考虑拥堵（自由流）所有最快路径
    cost_ff = {lk: attr["t0"] for lk, attr in links.items()}
    paths_ff, tt_ff = find_all_shortest_paths(nodes, links, origin, dest, cost_ff)

    # 假设只有该 OD 的出行量，按自由流最短路径做 AON 分配（若多个最短路径则平均分配）
    results = {}
    if not paths_ff:
        return {"paths": [], "message": "No path"}

    # 平均分配到等成本的最短路径
    k = len(paths_ff)
    per = demand / k
    flow = {lk: 0.0 for lk in links}
    for p in paths_ff:
        for i in range(len(p)-1):
            flow[(p[i], p[i+1])] += per

    # 计算这些路径的行程时间（若需要考虑拥堵，使用此 flow）
    cost_cong = {}
    for lk, attr in links.items():
        q = flow[lk]
        t0 = attr["t0"]; cap = attr["capacity"]
        cost_cong[lk] = t0 * (1 + (q / cap) ** 2)

    path_times = []
    for p in paths_ff:
        s = 0.0
        for i in range(len(p)-1):
            s += cost_cong[(p[i], p[i+1])]
        path_times.append(s)

    # 判定路径时间是否相等（数值容差）
    times_equal = all(abs(t - path_times[0]) < 1e-9 for t in path_times)

    return {
        "shortest_freeflow_paths": paths_ff,
        "freeflow_time": tt_ff,
        "assigned_flow_on_links": flow,
        "path_times_under_assigned_flow": path_times,
        "path_times_equal": times_equal
    }


# ================================================================
# 全量结果分析（用在 AON / IA 的 flows）
# ================================================================
def full_assignment_analysis(nodes, links, flows, demand_list):
    # 给出每条链路流量（flows），并计算总出行时间（考虑拥堵）
    stats = evaluate_assignment(flows, links)
    # 另外报告每个 OD 的最短行程时间（自由流 vs 在当前流量下）方便比较
    per_od = []
    for (o,d,a) in demand_list:
        pf, tff = shortest_path_freeflow(nodes, links, o, d)
        pc, tc = shortest_path_congested(nodes, links, flows, o, d)
        per_od.append({
            "od": (o,d),
            "demand": a,
            "freeflow_path": pf,
            "freeflow_time": tff,
            "congested_path": pc,
            "congested_time": tc
        })
    return {"stats": stats, "per_od": per_od}


# ================================================================
# 主程序（示例） —— 运行 AON 与 增量分配，输出并绘图
# ================================================================
if __name__ == "__main__":
    nodes, links = load_network("network.json")
    demand = load_demand("demand.json")

    # 打印基础信息
    print("节点：")
    for k, v in nodes.items():
        print(k, v)
    print("\n路段（双向）：")
    done = set()
    for (u,v), attr in links.items():
        if tuple(sorted((u,v))) in done:
            continue
        print((u,v), attr)
        done.add(tuple(sorted((u,v))))

    print("\n出行需求：")
    for o,d,a in demand:
        print(f"{o} → {d} : {a}")

    # AON（自由流）
    print("\n===== 全有全无 AON 结果 =====")
    flows_aon = all_or_nothing(nodes, links, demand)  # 使用自由流阻抗
    for k, v in sorted(flows_aon.items()):
        if v > 0:
            print(k, "流量 =", v)

    # 增量分配
    print("\n===== 增量分配结果 =====")
    flows_inc = incremental_assignment(nodes, links, demand, increments=[0.25,0.25,0.25,0.25])
    for k, v in sorted(flows_inc.items()):
        if v >= 0:
            print(k, "流量 =", v)

    # 评估（针对增量分配）
    print("\n===== 分配结果定量评估 =====")
    eval_inc = evaluate_assignment(flows_inc, links)
    for k, v in eval_inc.items():
        print(f"{k}: {v}")

    # 可视化（把增量分配结果画出来）
    plot_network(nodes, links, flows=flows_inc, title='Incremental Assignment Flows')

    # 回答示例问题：
    print("\n回答：")
    # 1) 不考虑拥堵，任意两点间的最快路径（示例：A->F）
    p_ff, t_ff = shortest_path_freeflow(nodes, links, "A", "F")
    print("A->F 最快路径（不考虑拥堵）:", p_ff, "时间(小时):", t_ff)

    # 2) 考虑拥堵（用当前 flows_inc），任意两点间最快路径 (A->F)
    p_c, t_c = shortest_path_congested(nodes, links, flows_inc, "A", "F")
    print("A->F 最快路径（考虑拥堵 用增量分配流量）:", p_c, "时间(小时):", t_c)

    # 3) 只考虑 A->F 一对需求的情况分析
    single = single_od_analysis(nodes, links, "A", "F", 2000.0)
    print("\n单 OD (A->F) 分析：")
    print("自由流等价最短路径数:", len(single["shortest_freeflow_paths"]))
    for idx, p in enumerate(single["shortest_freeflow_paths"], 1):
        print(f"Path {idx}:", p, "time under own-assigned-flow (hr):", single["path_times_under_assigned_flow"][idx-1])
    print("路径行程时间是否相等?:", single["path_times_equal"])

    # 4) 全部 OD 情形下的分析（基于 flows_inc）
    full = full_assignment_analysis(nodes, links, flows_inc, demand)
    print("\n全部 OD 情形下（基于增量分配）总体统计：")
    for k, v in full["stats"].items():
        print(k, "=", v)

    # 若需要，把图保存为文件：
    # plot_network(nodes, links, flows=flows_inc, title='Incremental Assignment Flows', filename='inc_flows.png')
