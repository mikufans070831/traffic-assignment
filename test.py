from network import load_network
from network import load_demand

if __name__ == "__main__":
    nodes, links = load_network("network.json")
    demand = load_demand("demand.json")

    print("出行需求：")
    for o, d, q in demand:
        print(o, "→", d, ":", q)
