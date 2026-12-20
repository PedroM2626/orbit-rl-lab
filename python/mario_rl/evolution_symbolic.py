"""Evolutionary & Symbolic RL algorithms for Orbit: NEAT, CMA-ES, and Symbolic GP.

Implements three black-box / structural optimization paradigms:
1. `NEATEvolver` (Stanley & Miikkulainen, 2002): NeuroEvolution of Augmenting Topologies
   with historical innovation numbers, add-node / add-connection structural mutations,
   compatibility-distance speciation, and aligned-gene crossover.
2. `CMAESOptimizer` (Hansen, 2016): Full Covariance Matrix Adaptation Evolution Strategy
   with step-size control (`p_sigma`), rank-one + rank-mu covariance adaptation (`p_c`, `C`),
   and eigendecomposition sampling over compact linear/MLP policy parameter vectors.
3. `SymbolicGPEvolver` (Koza, 1992): Symbolic Genetic Programming evolving closed-form
   mathematical control trees (`+`, `-`, `*`, protected `/`, `sin`, `cos`, `abs`, `if_lt`)
   with subtree crossover, point/subtree mutation, parsimony pressure, and human-readable
   symbolic formula export.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
import math
from typing import Callable

import numpy as np


# =============================================================================
# 1. NEAT: NeuroEvolution of Augmenting Topologies
# =============================================================================


@dataclass
class ConnGene:
    in_node: int
    out_node: int
    weight: float
    enabled: bool
    innov: int


@dataclass
class NEATGenome:
    num_inputs: int
    num_outputs: int
    nodes: dict[int, str] = field(default_factory=dict)  # id -> 'input' | 'hidden' | 'output'
    conns: dict[int, ConnGene] = field(default_factory=dict)  # innov -> ConnGene
    fitness: float = -1e9

    def _topo_order(self) -> list[int]:
        """Topological ordering of non-input nodes (cycles safely ignored)."""
        adj: dict[int, list[int]] = {n: [] for n in self.nodes}
        indeg: dict[int, int] = {n: 0 for n in self.nodes}
        for c in self.conns.values():
            if c.enabled and c.in_node in adj and c.out_node in indeg:
                adj[c.in_node].append(c.out_node)
                indeg[c.out_node] += 1
        queue = [n for n, d in indeg.items() if d == 0]
        order: list[int] = []
        while queue:
            u = queue.pop(0)
            order.append(u)
            for v in adj[u]:
                indeg[v] -= 1
                if indeg[v] == 0:
                    queue.append(v)
        # Append any remaining nodes deterministically
        seen = set(order)
        for n in sorted(self.nodes):
            if n not in seen:
                order.append(n)
        return order

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Evaluate genome on batch `x: [B, num_inputs]` -> `[B, num_outputs]`."""
        if x.ndim == 1:
            x = x[None, :]
        bsz = x.shape[0]
        vals: dict[int, np.ndarray] = {}
        for i in range(self.num_inputs):
            vals[i] = x[:, i]
        incoming: dict[int, list[ConnGene]] = {n: [] for n in self.nodes}
        for c in self.conns.values():
            if c.enabled and c.out_node in incoming:
                incoming[c.out_node].append(c)

        for nid in self._topo_order():
            kind = self.nodes[nid]
            if kind == "input":
                continue
            acc = np.zeros(bsz, dtype=np.float32)
            for c in incoming[nid]:
                if c.in_node in vals:
                    acc += c.weight * vals[c.in_node]
            vals[nid] = np.tanh(acc) if kind == "hidden" else acc
        out_ids = [self.num_inputs + j for j in range(self.num_outputs)]
        return np.stack([vals[o] for o in out_ids], axis=-1)


class NEATEvolver:
    """Population manager for NEAT with innovation tracking, structural mutation, and speciation."""

    def __init__(
        self,
        num_inputs: int,
        num_outputs: int,
        pop_size: int = 32,
        compat_threshold: float = 2.0,
        seed: int = 0,
    ):
        self.num_inputs = num_inputs
        self.num_outputs = num_outputs
        self.pop_size = pop_size
        self.compat_threshold = compat_threshold
        self.rng = np.random.default_rng(seed)
        self._innov_counter = 0
        self._innov_map: dict[tuple[int, int], int] = {}
        self._next_node_id = num_inputs + num_outputs
        self.population = [self._init_genome() for _ in range(pop_size)]

    def _get_innov(self, in_n: int, out_n: int) -> int:
        key = (in_n, out_n)
        if key not in self._innov_map:
            self._innov_counter += 1
            self._innov_map[key] = self._innov_counter
        return self._innov_map[key]

    def _init_genome(self) -> NEATGenome:
        g = NEATGenome(self.num_inputs, self.num_outputs)
        for i in range(self.num_inputs):
            g.nodes[i] = "input"
        for j in range(self.num_outputs):
            g.nodes[self.num_inputs + j] = "output"
        # Sparse random initial connections (prevents bloated initial topology)
        for j in range(self.num_outputs):
            out_id = self.num_inputs + j
            chosen = self.rng.choice(self.num_inputs, size=min(4, self.num_inputs), replace=False)
            for i in chosen:
                inn = self._get_innov(int(i), out_id)
                g.conns[inn] = ConnGene(int(i), out_id, float(self.rng.normal(0.0, 0.5)), True, inn)
        return g

    @staticmethod
    def compatibility_distance(a: NEATGenome, b: NEATGenome, c1: float = 1.0, c3: float = 0.4) -> float:
        ka, kb = set(a.conns), set(b.conns)
        disjoint = len(ka ^ kb)
        matching = ka & kb
        w_diff = (
            float(np.mean([abs(a.conns[k].weight - b.conns[k].weight) for k in matching]))
            if matching
            else 0.0
        )
        n = max(len(ka), len(kb), 1)
        return c1 * (disjoint / n) + c3 * w_diff

    def mutate_add_node(self, g: NEATGenome) -> bool:
        enabled = [c for c in g.conns.values() if c.enabled]
        if not enabled:
            return False
        conn = enabled[int(self.rng.integers(0, len(enabled)))]
        conn.enabled = False
        new_id = self._next_node_id
        self._next_node_id += 1
        g.nodes[new_id] = "hidden"
        inn1 = self._get_innov(conn.in_node, new_id)
        inn2 = self._get_innov(new_id, conn.out_node)
        g.conns[inn1] = ConnGene(conn.in_node, new_id, 1.0, True, inn1)
        g.conns[inn2] = ConnGene(new_id, conn.out_node, conn.weight, True, inn2)
        return True

    def mutate_add_conn(self, g: NEATGenome) -> bool:
        srcs = [n for n, k in g.nodes.items() if k != "output"]
        dsts = [n for n, k in g.nodes.items() if k != "input"]
        existing = {(c.in_node, c.out_node) for c in g.conns.values()}
        for _ in range(16):
            u = srcs[int(self.rng.integers(0, len(srcs)))]
            v = dsts[int(self.rng.integers(0, len(dsts)))]
            if u != v and (u, v) not in existing and (v, u) not in existing:
                inn = self._get_innov(u, v)
                g.conns[inn] = ConnGene(u, v, float(self.rng.normal(0.0, 0.5)), True, inn)
                return True
        return False

    def mutate(self, g: NEATGenome) -> NEATGenome:
        child = copy.deepcopy(g)
        for c in child.conns.values():
            if self.rng.random() < 0.8:
                if self.rng.random() < 0.9:
                    c.weight += float(self.rng.normal(0.0, 0.25))
                else:
                    c.weight = float(self.rng.normal(0.0, 1.0))
                c.weight = float(np.clip(c.weight, -8.0, 8.0))
        if self.rng.random() < 0.15:
            self.mutate_add_conn(child)
        if self.rng.random() < 0.08:
            self.mutate_add_node(child)
        return child

    def crossover(self, a: NEATGenome, b: NEATGenome) -> NEATGenome:
        fitter, other = (a, b) if a.fitness >= b.fitness else (b, a)
        child = NEATGenome(fitter.num_inputs, fitter.num_outputs, nodes=dict(fitter.nodes))
        for inn, gene in fitter.conns.items():
            chosen = other.conns[inn] if (inn in other.conns and self.rng.random() < 0.5) else gene
            child.conns[inn] = copy.deepcopy(chosen)
        return child

    def speciate(self) -> list[list[NEATGenome]]:
        species: list[list[NEATGenome]] = []
        for g in self.population:
            placed = False
            for sp in species:
                if self.compatibility_distance(g, sp[0]) < self.compat_threshold:
                    sp.append(g)
                    placed = True
                    break
            if not placed:
                species.append([g])
        return species

    def step_generation(self, fitnesses: list[float]) -> NEATGenome:
        for g, f in zip(self.population, fitnesses):
            g.fitness = float(f)
        species = self.speciate()
        ranked = sorted(self.population, key=lambda x: x.fitness, reverse=True)
        best = copy.deepcopy(ranked[0])

        # Elitism + species-proportional reproduction
        next_pop: list[NEATGenome] = [copy.deepcopy(ranked[0]), copy.deepcopy(ranked[1])]
        sp_means = [float(np.mean([g.fitness for g in sp])) for sp in species]
        shift = min(sp_means)
        weights = np.array([max(1e-3, m - shift + 1.0) for m in sp_means], dtype=np.float64)
        weights /= weights.sum()

        while len(next_pop) < self.pop_size:
            sp_idx = int(self.rng.choice(len(species), p=weights))
            sp = sorted(species[sp_idx], key=lambda x: x.fitness, reverse=True)
            pool = sp[: max(1, len(sp) // 2)]
            p1 = pool[int(self.rng.integers(0, len(pool)))]
            p2 = pool[int(self.rng.integers(0, len(pool)))]
            child = self.crossover(p1, p2) if len(pool) > 1 and self.rng.random() < 0.75 else copy.deepcopy(p1)
            next_pop.append(self.mutate(child))
        self.population = next_pop
        return best


# =============================================================================
# 2. CMA-ES: Covariance Matrix Adaptation Evolution Strategy (Hansen 2016)
# =============================================================================


class CMAESOptimizer:
    """Full Covariance Matrix Adaptation Evolution Strategy (maximizing fitness)."""

    def __init__(
        self,
        dim: int,
        sigma: float = 0.5,
        pop_size: int | None = None,
        seed: int = 0,
    ):
        self.dim = int(dim)
        self.sigma = float(sigma)
        self.lam = int(pop_size) if pop_size is not None else max(8, 4 + int(3 * math.log(max(dim, 2))))
        self.mu = self.lam // 2
        self.rng = np.random.default_rng(seed)

        raw_w = np.log(self.mu + 0.5) - np.log(np.arange(1, self.mu + 1, dtype=np.float64))
        self.weights = raw_w / raw_w.sum()
        self.mu_eff = float(1.0 / np.sum(self.weights**2))

        n = self.dim
        self.c_c = (4.0 + self.mu_eff / n) / (n + 4.0 + 2.0 * self.mu_eff / n)
        self.c_s = (self.mu_eff + 2.0) / (n + self.mu_eff + 5.0)
        self.c_1 = 2.0 / ((n + 1.3) ** 2 + self.mu_eff)
        self.c_mu = min(
            1.0 - self.c_1,
            2.0 * (self.mu_eff - 2.0 + 1.0 / self.mu_eff) / ((n + 2.0) ** 2 + self.mu_eff),
        )
        self.d_s = 1.0 + 2.0 * max(0.0, math.sqrt((self.mu_eff - 1.0) / (n + 1.0)) - 1.0) + self.c_s
        self.chi_n = math.sqrt(n) * (1.0 - 1.0 / (4.0 * n) + 1.0 / (21.0 * n * n))

        self.mean = np.zeros(n, dtype=np.float64)
        self.p_c = np.zeros(n, dtype=np.float64)
        self.p_s = np.zeros(n, dtype=np.float64)
        self.C = np.eye(n, dtype=np.float64)
        self._B = np.eye(n, dtype=np.float64)
        self._D = np.ones(n, dtype=np.float64)
        self._gen = 0
        self.best_x = self.mean.copy()
        self.best_f = -1e18

    def ask(self) -> np.ndarray:
        """Sample `lam` candidate parameter vectors `[lam, dim]`."""
        z = self.rng.standard_normal((self.lam, self.dim))
        y = (z * self._D[None, :]) @ self._B.T
        return self.mean[None, :] + self.sigma * y

    def tell(self, candidates: np.ndarray, fitnesses: np.ndarray) -> tuple[np.ndarray, float]:
        """Update mean, step-size `sigma`, and full covariance matrix `C` (higher fitness = better)."""
        fit = np.asarray(fitnesses, dtype=np.float64)
        order = np.argsort(-fit)
        if fit[order[0]] > self.best_f:
            self.best_f = float(fit[order[0]])
            self.best_x = candidates[order[0]].copy()

        top = candidates[order[: self.mu]]
        old_mean = self.mean.copy()
        self.mean = self.weights @ top
        y_w = (self.mean - old_mean) / max(self.sigma, 1e-12)

        # Evolution paths
        inv_sqrt_C_yw = self._B @ ((self._B.T @ y_w) / np.maximum(self._D, 1e-12))
        self.p_s = (1.0 - self.c_s) * self.p_s + math.sqrt(self.c_s * (2.0 - self.c_s) * self.mu_eff) * inv_sqrt_C_yw
        self._gen += 1
        norm_ps = float(np.linalg.norm(self.p_s))
        h_sig = float(
            norm_ps / math.sqrt(max(1e-12, 1.0 - (1.0 - self.c_s) ** (2 * self._gen)))
            < (1.4 + 2.0 / (self.dim + 1.0)) * self.chi_n
        )
        self.p_c = (1.0 - self.c_c) * self.p_c + h_sig * math.sqrt(self.c_c * (2.0 - self.c_c) * self.mu_eff) * y_w

        # Rank-one + rank-mu covariance adaptation
        ys = (top - old_mean[None, :]) / max(self.sigma, 1e-12)
        rank_mu = (ys.T * self.weights[None, :]) @ ys
        delta_h = (1.0 - h_sig) * self.c_c * (2.0 - self.c_c)
        self.C = (
            (1.0 - self.c_1 - self.c_mu + self.c_1 * delta_h) * self.C
            + self.c_1 * np.outer(self.p_c, self.p_c)
            + self.c_mu * rank_mu
        )
        self.C = 0.5 * (self.C + self.C.T)
        self.sigma *= math.exp(min(1.0, (self.c_s / self.d_s) * (norm_ps / self.chi_n - 1.0)))
        self.sigma = float(np.clip(self.sigma, 1e-6, 10.0))

        # Eigendecomposition for next sampling step
        eigvals, eigvecs = np.linalg.eigh(self.C)
        self._D = np.sqrt(np.maximum(eigvals, 1e-12))
        self._B = eigvecs
        return self.best_x, self.best_f


# =============================================================================
# 3. Symbolic Genetic Programming (Expression-Tree Control Policies)
# =============================================================================


@dataclass
class GPNode:
    op: str  # 'var', 'const', 'add', 'sub', 'mul', 'pdiv', 'sin', 'cos', 'abs', 'tanh', 'if_lt'
    children: list["GPNode"] = field(default_factory=list)
    value: float = 0.0
    var_idx: int = 0

    def size(self) -> int:
        return 1 + sum(c.size() for c in self.children)

    def eval(self, x: np.ndarray) -> np.ndarray:
        """Evaluate symbolic expression on feature matrix `x: [B, F]` -> `[B]`."""
        if self.op == "var":
            return x[:, self.var_idx]
        if self.op == "const":
            return np.full(x.shape[0], self.value, dtype=np.float32)
        a = self.children[0].eval(x)
        if self.op == "sin":
            return np.sin(np.clip(a, -20.0, 20.0))
        if self.op == "cos":
            return np.cos(np.clip(a, -20.0, 20.0))
        if self.op == "abs":
            return np.abs(a)
        if self.op == "tanh":
            return np.tanh(a)
        b = self.children[1].eval(x)
        if self.op == "add":
            return a + b
        if self.op == "sub":
            return a - b
        if self.op == "mul":
            return np.clip(a * b, -1e4, 1e4)
        if self.op == "pdiv":
            return np.where(np.abs(b) > 1e-3, np.clip(a / np.where(np.abs(b) > 1e-3, b, 1.0), -1e3, 1e3), 0.0)
        if self.op == "if_lt":
            c = self.children[2].eval(x)
            d = self.children[3].eval(x)
            return np.where(a < b, c, d)
        raise ValueError(f"Unknown GP op: {self.op}")

    def to_formula(self, var_names: list[str] | None = None) -> str:
        if self.op == "var":
            return var_names[self.var_idx] if var_names and self.var_idx < len(var_names) else f"x{self.var_idx}"
        if self.op == "const":
            return f"{self.value:.2f}"
        if self.op in ("sin", "cos", "abs", "tanh"):
            return f"{self.op}({self.children[0].to_formula(var_names)})"
        if self.op == "add":
            return f"({self.children[0].to_formula(var_names)} + {self.children[1].to_formula(var_names)})"
        if self.op == "sub":
            return f"({self.children[0].to_formula(var_names)} - {self.children[1].to_formula(var_names)})"
        if self.op == "mul":
            return f"({self.children[0].to_formula(var_names)} * {self.children[1].to_formula(var_names)})"
        if self.op == "pdiv":
            return f"pdiv({self.children[0].to_formula(var_names)}, {self.children[1].to_formula(var_names)})"
        if self.op == "if_lt":
            return (
                f"if({self.children[0].to_formula(var_names)} < {self.children[1].to_formula(var_names)} "
                f"? {self.children[2].to_formula(var_names)} : {self.children[3].to_formula(var_names)})"
            )
        return self.op


@dataclass
class SymbolicControlProgram:
    """Multi-output symbolic control policy (3 expression trees: stick_x, stick_z, jump_logit)."""

    trees: list[GPNode]  # [stick_x, stick_z, jump_logit]
    fitness: float = -1e9

    def total_nodes(self) -> int:
        return sum(t.size() for t in self.trees)

    def predict_controls(self, x: np.ndarray) -> np.ndarray:
        """Evaluate symbolic trees on `x: [B, F]` -> 5D Orbit controls `[sx, sz, jump, crouch, spin]`."""
        if x.ndim == 1:
            x = x[None, :]
        sx = np.tanh(self.trees[0].eval(x))
        sz = np.tanh(self.trees[1].eval(x))
        jump = (self.trees[2].eval(x) > 0.0).astype(np.float32)
        zeros = np.zeros_like(sx, dtype=np.float32)
        return np.stack((sx, sz, jump, zeros, zeros), axis=-1).astype(np.float32)

    def to_formula_dict(self, var_names: list[str] | None = None) -> dict[str, str]:
        return {
            "stick_x": f"tanh({self.trees[0].to_formula(var_names)})",
            "stick_z": f"tanh({self.trees[1].to_formula(var_names)})",
            "jump": f"({self.trees[2].to_formula(var_names)} > 0)",
        }


class SymbolicGPEvolver:
    """Koza-style Symbolic Genetic Programming evolver for closed-form 3D control policies."""

    UNARY_OPS = ("sin", "cos", "abs", "tanh")
    BINARY_OPS = ("add", "sub", "mul", "pdiv")

    def __init__(
        self,
        num_features: int,
        pop_size: int = 40,
        max_depth: int = 4,
        parsimony_coef: float = 0.01,
        seed: int = 0,
    ):
        self.num_features = num_features
        self.pop_size = pop_size
        self.max_depth = max_depth
        self.parsimony_coef = parsimony_coef
        self.rng = np.random.default_rng(seed)
        self.population = [
            SymbolicControlProgram([self._random_tree(max_depth) for _ in range(3)])
            for _ in range(pop_size)
        ]

    def _random_tree(self, depth: int) -> GPNode:
        if depth <= 0 or (depth < self.max_depth and self.rng.random() < 0.35):
            if self.rng.random() < 0.75:
                return GPNode("var", var_idx=int(self.rng.integers(0, self.num_features)))
            return GPNode("const", value=float(self.rng.uniform(-2.0, 2.0)))
        r = self.rng.random()
        if r < 0.25:
            op = self.UNARY_OPS[int(self.rng.integers(0, len(self.UNARY_OPS)))]
            return GPNode(op, children=[self._random_tree(depth - 1)])
        if r < 0.85:
            op = self.BINARY_OPS[int(self.rng.integers(0, len(self.BINARY_OPS)))]
            return GPNode(op, children=[self._random_tree(depth - 1), self._random_tree(depth - 1)])
        return GPNode("if_lt", children=[self._random_tree(depth - 1) for _ in range(4)])

    def _collect_refs(self, node: GPNode) -> list[tuple[GPNode | None, int, GPNode]]:
        refs: list[tuple[GPNode | None, int, GPNode]] = [(None, -1, node)]
        stack = [node]
        while stack:
            cur = stack.pop()
            for idx, ch in enumerate(cur.children):
                refs.append((cur, idx, ch))
                stack.append(ch)
        return refs

    def mutate_tree(self, tree: GPNode) -> GPNode:
        t = copy.deepcopy(tree)
        refs = self._collect_refs(t)
        parent, idx, target = refs[int(self.rng.integers(0, len(refs)))]
        if target.op == "const" and self.rng.random() < 0.6:
            target.value += float(self.rng.normal(0.0, 0.4))
            return t
        replacement = self._random_tree(max(1, self.max_depth - 1))
        if parent is None:
            return replacement
        parent.children[idx] = replacement
        return t

    def crossover_tree(self, a: GPNode, b: GPNode) -> GPNode:
        ca = copy.deepcopy(a)
        refs_a = self._collect_refs(ca)
        refs_b = self._collect_refs(b)
        pa, ia, _ = refs_a[int(self.rng.integers(0, len(refs_a)))]
        _, _, sub_b = refs_b[int(self.rng.integers(0, len(refs_b)))]
        donor = copy.deepcopy(sub_b)
        if pa is None:
            return donor
        pa.children[ia] = donor
        return ca

    def step_generation(self, raw_fitnesses: list[float]) -> SymbolicControlProgram:
        for prog, rf in zip(self.population, raw_fitnesses):
            prog.fitness = float(rf) - self.parsimony_coef * prog.total_nodes()
        ranked = sorted(self.population, key=lambda p: p.fitness, reverse=True)
        best = copy.deepcopy(ranked[0])

        next_pop: list[SymbolicControlProgram] = [copy.deepcopy(ranked[0]), copy.deepcopy(ranked[1])]
        while len(next_pop) < self.pop_size:
            # Tournament selection (k=3)
            def _pick() -> SymbolicControlProgram:
                idxs = self.rng.choice(len(self.population), size=min(3, len(self.population)), replace=False)
                return max((self.population[int(i)] for i in idxs), key=lambda p: p.fitness)

            p1, p2 = _pick(), _pick()
            trees = []
            for k in range(3):
                t = self.crossover_tree(p1.trees[k], p2.trees[k]) if self.rng.random() < 0.7 else copy.deepcopy(p1.trees[k])
                if self.rng.random() < 0.4:
                    t = self.mutate_tree(t)
                if t.size() > 35:
                    t = self._random_tree(2)
                trees.append(t)
            next_pop.append(SymbolicControlProgram(trees))
        self.population = next_pop
        return best
