"""
知识图谱模块
===========
课程知识图谱的数据结构与操作，包含人工智能导论课程的预设知识体系。
"""
from typing import List, Optional, Dict, Set, Tuple
from dataclasses import dataclass, field
from collections import deque
from copy import deepcopy


@dataclass
class KnowledgeNode:
    """知识节点 — 课程中的一个知识点"""
    id: str                              # 唯一标识，如 "K01"
    name: str                            # 知识点名称
    description: str                     # 详细描述
    category: str                        # 分类: "基础" | "核心" | "进阶" | "应用"
    difficulty: int = 3                  # 难度 1-5
    prerequisites: List[str] = field(default_factory=list)  # 前置知识节点 id 列表
    estimated_hours: float = 2.0         # 预估学习时间 (小时)
    keywords: List[str] = field(default_factory=list)       # 关键词

    def to_dict(self) -> dict:
        return {
            "id": self.id, "name": self.name, "description": self.description,
            "category": self.category, "difficulty": self.difficulty,
            "prerequisites": self.prerequisites, "estimated_hours": self.estimated_hours,
            "keywords": self.keywords,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "KnowledgeNode":
        return cls(**{k: v for k, v in data.items()
                      if k in ["id", "name", "description", "category",
                               "difficulty", "prerequisites", "estimated_hours", "keywords"]})


class KnowledgeGraph:
    """课程知识图谱"""

    def __init__(self, name: str = "", nodes: List[KnowledgeNode] = None):
        self.name = name
        self.nodes: Dict[str, KnowledgeNode] = {}
        self.edges: Dict[str, List[str]] = {}       # node_id → children_ids
        self.reverse_edges: Dict[str, List[str]] = {}  # node_id → parent_ids
        if nodes:
            for node in nodes:
                self.add_node(node)

    # ========== 基础操作 ==========

    def add_node(self, node: KnowledgeNode):
        """添加知识点"""
        self.nodes[node.id] = node
        if node.id not in self.edges:
            self.edges[node.id] = []
        if node.id not in self.reverse_edges:
            self.reverse_edges[node.id] = []
        for prereq in node.prerequisites:
            if prereq in self.nodes:
                self._add_edge(prereq, node.id)

    def _add_edge(self, from_id: str, to_id: str):
        """添加有向边: from_id → to_id"""
        if to_id not in self.edges[from_id]:
            self.edges[from_id].append(to_id)
        if from_id not in self.reverse_edges[to_id]:
            self.reverse_edges[to_id].append(from_id)

    def get_node(self, node_id: str) -> Optional[KnowledgeNode]:
        return self.nodes.get(node_id)

    def get_all_nodes(self) -> List[KnowledgeNode]:
        return list(self.nodes.values())

    # ========== 图谱查询 ==========

    def get_prerequisites(self, node_id: str) -> List[KnowledgeNode]:
        """获取某节点的所有前置知识"""
        node = self.nodes.get(node_id)
        if not node:
            return []
        return [self.nodes[pid] for pid in node.prerequisites if pid in self.nodes]

    def get_dependents(self, node_id: str) -> List[KnowledgeNode]:
        """获取依赖某节点的所有后续知识 (谁以它为前置)"""
        children = self.edges.get(node_id, [])
        return [self.nodes[cid] for cid in children if cid in self.nodes]

    def get_root_nodes(self) -> List[KnowledgeNode]:
        """获取无前置依赖的根节点"""
        return [node for node in self.nodes.values() if not node.prerequisites]

    def get_leaf_nodes(self) -> List[KnowledgeNode]:
        """获取无后继的叶节点"""
        return [node for node in self.nodes.values()
                if not self.edges.get(node.id)]

    # ========== 拓扑排序 ==========

    def topological_sort(self) -> List[str]:
        """Kahn 算法拓扑排序，返回 node_id 列表，检测环路则抛出异常"""
        in_degree = {nid: 0 for nid in self.nodes}
        for nid in self.nodes:
            for child in self.edges.get(nid, []):
                if child in in_degree:
                    in_degree[child] += 1

        queue = deque([nid for nid, deg in in_degree.items() if deg == 0])
        result = []

        while queue:
            nid = queue.popleft()
            result.append(nid)
            for child in self.edges.get(nid, []):
                if child in in_degree:
                    in_degree[child] -= 1
                    if in_degree[child] == 0:
                        queue.append(child)

        if len(result) != len(self.nodes):
            raise ValueError("知识图谱存在环路依赖，请检查前置关系")
        return result

    # ========== 学习路径相关 ==========

    def get_available_nodes(self, completed: Set[str]) -> List[KnowledgeNode]:
        """获取当前可学习的节点 (所有前置已完成)"""
        available = []
        for node in self.nodes.values():
            if node.id in completed:
                continue
            prereqs_done = all(pid in completed for pid in node.prerequisites)
            if prereqs_done:
                available.append(node)
        return available

    def get_next_nodes(self, completed: Set[str], top_n: int = 5) -> List[KnowledgeNode]:
        """获取推荐的下一个学习节点，按依赖顺序 + 难度排序"""
        available = self.get_available_nodes(completed)
        # 按前置数量 (越底层越先学) + 难度排序
        available.sort(key=lambda n: (len(n.prerequisites), n.difficulty))
        return available[:top_n]

    def get_learning_order(self, completed: Set[str] = None) -> List[str]:
        """获取完整推荐学习顺序"""
        completed = completed or set()
        order = []
        remaining = set(self.nodes.keys()) - completed
        while remaining:
            available = [nid for nid in remaining
                         if all(pid in completed for pid in self.nodes[nid].prerequisites)]
            if not available:
                # 可能存在环或孤立节点
                break
            # 按前置数量 + 难度选最优
            available.sort(key=lambda nid: (len(self.nodes[nid].prerequisites),
                                            self.nodes[nid].difficulty))
            chosen = available[0]
            order.append(chosen)
            completed.add(chosen)
            remaining.remove(chosen)
        return order

    # ========== 统计信息 ==========

    def get_stats(self) -> dict:
        """图谱统计"""
        nodes = self.nodes
        return {
            "total_nodes": len(nodes),
            "categories": {cat: sum(1 for n in nodes.values() if n.category == cat)
                           for cat in set(n.category for n in nodes.values())},
            "avg_difficulty": round(sum(n.difficulty for n in nodes.values()) / len(nodes), 1),
            "total_hours": round(sum(n.estimated_hours for n in nodes.values()), 1),
            "max_depth": self._max_depth(),
        }

    def _max_depth(self) -> int:
        """计算图谱最大深度 (最长依赖链)"""
        if not self.nodes:
            return 0
        visited = {}
        visiting = set()

        def dfs(nid):
            if nid in visited:
                return visited[nid]
            if nid in visiting:
                raise ValueError("知识图谱存在环路依赖，请检查前置关系")
            visiting.add(nid)
            node = self.nodes[nid]
            if not node.prerequisites:
                depth = 1
            else:
                depth = 1 + max((dfs(pid) for pid in node.prerequisites if pid in self.nodes),
                                default=0)
            visiting.remove(nid)
            visited[nid] = depth
            return depth

        return max(dfs(nid) for nid in self.nodes)

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "nodes": [n.to_dict() for n in self.nodes.values()],
        }

    @classmethod
    def from_dict(cls, data: dict) -> "KnowledgeGraph":
        kg = cls(name=data.get("name", ""))
        for nd in data.get("nodes", []):
            kg.add_node(KnowledgeNode.from_dict(nd))
        return kg


# ============================================================
# 预设课程：人工智能导论 知识图谱
# ============================================================

def build_ai_intro_graph() -> KnowledgeGraph:
    """构建「人工智能导论」课程知识图谱 (≥20 节点)"""
    nodes = [
        # ── 基础层 ──
        KnowledgeNode(id="K01", name="人工智能概述", category="基础", difficulty=1,
                      description="AI定义、发展历史、主要流派与应用领域",
                      estimated_hours=2.0, keywords=["AI", "图灵测试", "强弱AI"]),
        KnowledgeNode(id="K02", name="数学基础：线性代数", category="基础", difficulty=2,
                      description="向量、矩阵运算、特征值与特征向量、SVD",
                      estimated_hours=4.0, keywords=["矩阵", "特征值", "SVD"]),
        KnowledgeNode(id="K03", name="数学基础：概率统计", category="基础", difficulty=2,
                      description="概率分布、贝叶斯定理、期望与方差、信息熵",
                      estimated_hours=4.0, keywords=["概率", "贝叶斯", "熵"]),
        KnowledgeNode(id="K04", name="Python编程基础", category="基础", difficulty=1,
                      description="Python语法、NumPy、Pandas、Matplotlib",
                      estimated_hours=3.0, keywords=["Python", "NumPy", "可视化"]),

        # ── 核心算法层 ──
        KnowledgeNode(id="K05", name="搜索算法", category="核心", difficulty=2,
                      prerequisites=["K01"],
                      description="BFS/DFS/A*搜索、博弈搜索（Minimax）",
                      estimated_hours=4.0, keywords=["BFS", "A*", "博弈树"]),
        KnowledgeNode(id="K06", name="机器学习概述", category="核心", difficulty=2,
                      prerequisites=["K01", "K02", "K03"],
                      description="监督/无监督/强化学习、训练/验证/测试",
                      estimated_hours=3.0, keywords=["监督学习", "过拟合", "交叉验证"]),
        KnowledgeNode(id="K07", name="线性回归与逻辑回归", category="核心", difficulty=2,
                      prerequisites=["K06"],
                      description="最小二乘法、梯度下降、逻辑函数、决策边界",
                      estimated_hours=3.0, keywords=["回归", "梯度下降", "Sigmoid"]),
        KnowledgeNode(id="K08", name="决策树与随机森林", category="核心", difficulty=2,
                      prerequisites=["K06"],
                      description="ID3/C4.5、信息增益、剪枝、Bagging/Boosting",
                      estimated_hours=4.0, keywords=["决策树", "随机森林", "集成学习"]),
        KnowledgeNode(id="K09", name="支持向量机", category="核心", difficulty=3,
                      prerequisites=["K07"],
                      description="最大间隔分类、核函数、软间隔与正则化",
                      estimated_hours=3.0, keywords=["SVM", "核函数", "支持向量"]),
        KnowledgeNode(id="K10", name="神经网络基础", category="核心", difficulty=3,
                      prerequisites=["K02", "K07"],
                      description="感知机、多层网络、反向传播、激活函数",
                      estimated_hours=5.0, keywords=["MLP", "BP算法", "激活函数"]),

        # ── 深度学习层 ──
        KnowledgeNode(id="K11", name="深度学习框架 (PyTorch)", category="核心", difficulty=2,
                      prerequisites=["K04", "K10"],
                      description="PyTorch张量操作、自动微分、模块定义",
                      estimated_hours=4.0, keywords=["PyTorch", "autograd", "nn.Module"]),
        KnowledgeNode(id="K12", name="卷积神经网络", category="核心", difficulty=3,
                      prerequisites=["K11"],
                      description="卷积/池化/全连接层、经典架构（LeNet/AlexNet/VGG/ResNet）",
                      estimated_hours=5.0, keywords=["CNN", "卷积", "ResNet"]),
        KnowledgeNode(id="K13", name="循环神经网络", category="核心", difficulty=3,
                      prerequisites=["K11"],
                      description="RNN/LSTM/GRU、序列建模、梯度消失与爆炸",
                      estimated_hours=4.0, keywords=["RNN", "LSTM", "GRU"]),
        KnowledgeNode(id="K14", name="Transformer与注意力机制", category="核心", difficulty=4,
                      prerequisites=["K11"],
                      description="Self-Attention、Multi-Head Attention、Positional Encoding",
                      estimated_hours=5.0, keywords=["Transformer", "Attention", "BERT"]),

        # ── 应用领域层 ──
        KnowledgeNode(id="K15", name="计算机视觉", category="应用", difficulty=3,
                      prerequisites=["K12"],
                      description="图像分类、目标检测（YOLO）、图像分割",
                      estimated_hours=4.0, keywords=["CV", "YOLO", "分割"]),
        KnowledgeNode(id="K16", name="自然语言处理", category="应用", difficulty=4,
                      prerequisites=["K14"],
                      description="词嵌入、文本分类、命名实体识别、大语言模型原理",
                      estimated_hours=5.0, keywords=["NLP", "词向量", "LLM"]),
        KnowledgeNode(id="K17", name="强化学习", category="应用", difficulty=4,
                      prerequisites=["K05", "K06"],
                      description="MDP、Q-Learning、Policy Gradient、DQN",
                      estimated_hours=5.0, keywords=["RL", "Q-Learning", "Policy"]),

        # ── 进阶主题层 ──
        KnowledgeNode(id="K18", name="生成对抗网络", category="进阶", difficulty=4,
                      prerequisites=["K12"],
                      description="GAN原理、DCGAN、条件生成、对抗训练技巧",
                      estimated_hours=4.0, keywords=["GAN", "生成器", "判别器"]),
        KnowledgeNode(id="K19", name="大语言模型与提示工程", category="进阶", difficulty=3,
                      prerequisites=["K14", "K16"],
                      description="GPT系列、Prompt设计、RAG、Agent架构",
                      estimated_hours=4.0, keywords=["LLM", "Prompt", "RAG"]),
        KnowledgeNode(id="K20", name="AI伦理与安全", category="进阶", difficulty=2,
                      prerequisites=["K01"],
                      description="算法偏见、可解释性、隐私保护、AI安全",
                      estimated_hours=2.0, keywords=["伦理", "偏见", "可解释AI"]),
    ]

    return KnowledgeGraph(name="人工智能导论", nodes=nodes)
