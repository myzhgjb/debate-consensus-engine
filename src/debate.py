"""Debate Consensus Engine - 零依赖的多 Agent 结构化辩论与共识引擎.

灵感来源:
    - Detrol/quorum-cli   (https://github.com/Detrol/quorum-cli) 多模型结构化辩论
    - trekhleb/yesbrainer (https://github.com/trekhleb/yesbrainer) 模型议会/辩论共识
    - jonathansantilli/freemad (https://github.com/jonathansantilli/freemad) 无共识引导的辩论

核心思想:
    多个持有不同初始立场的 Agent, 围绕一个命题做多轮辩论. 每轮每个 Agent
    根据「他人论据强度 + 自身证据确定性 + 社会影响力」更新自己的置信度;
    引擎用分歧指数与多数带检测收敛, 收敛后由裁决器产生最终结论与置信度.
    全程确定性、纯标准库、可离线复现.

本文件既是库也是可运行 demo: python src/debate.py
"""

from __future__ import annotations

import json
import math
import re
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

TOKEN_RE = re.compile(r"[a-z0-9]+|[\u4e00-\u9fff]")


# ---------------------------------------------------------------------------
# 论据与 Agent
# ---------------------------------------------------------------------------
@dataclass
class Argument:
    """一条论据: 文本 + 强度(0~1) + 来源可信度(0~1)."""

    text: str
    strength: float = 0.5
    credibility: float = 0.5

    def __post_init__(self) -> None:
        self.strength = max(0.0, min(1.0, float(self.strength)))
        self.credibility = max(0.0, min(1.0, float(self.credibility)))

    def weight(self) -> float:
        return self.strength * self.credibility

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "strength": self.strength,
            "credibility": self.credibility,
        }


@dataclass
class Agent:
    """辩论参与者.

    stance: True 支持命题, False 反对命题.
    confidence: 当前置信度(0~1), 会随辩论更新.
    openness: 开放度, 越高越容易被他人论据影响.
    """

    name: str
    stance: bool
    confidence: float = 0.6
    openness: float = 0.4
    arguments: List[Argument] = field(default_factory=list)
    confidence_history: List[float] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.confidence = max(0.0, min(1.0, float(self.confidence)))
        self.openness = max(0.0, min(1.0, float(self.openness)))
        self.confidence_history.append(self.confidence)

    def add_argument(self, arg: Argument) -> None:
        self.arguments.append(arg)

    def evidence_strength(self, same_side: bool = True) -> float:
        """本方论据加权强度(取最强三条的平均, 避免堆砌)."""
        weights = sorted((a.weight() for a in self.arguments), reverse=True)[:3]
        if not weights:
            return 0.0
        return sum(weights) / len(weights)

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "stance": self.stance,
            "confidence": round(self.confidence, 4),
            "openness": self.openness,
            "arguments": [a.to_dict() for a in self.arguments],
        }


# ---------------------------------------------------------------------------
# 更新规则
# ---------------------------------------------------------------------------
def opposing_pressure(agent: Agent, others: Sequence[Agent]) -> float:
    """反对阵营对 agent 施加的压力: 对方论据强度 * 对方平均置信度."""
    opponents = [o for o in others if o.stance != agent.stance]
    if not opponents:
        return 0.0
    pressures = [o.evidence_strength() * o.confidence for o in opponents]
    return sum(pressures) / len(pressures)


def supporting_boost(agent: Agent, others: Sequence[Agent]) -> float:
    """支持阵营对 agent 的增益: 同阵营论据强度的均值."""
    allies = [o for o in others if o.stance == agent.stance and o.name != agent.name]
    if not allies:
        return 0.0
    boosts = [a.evidence_strength() for a in allies]
    return sum(boosts) / len(boosts)


def update_confidence(
    agent: Agent, others: Sequence[Agent], lr: float = 0.25
) -> float:
    """置信度更新: 自身证据稳固性 + 盟友增益 - 对手压力, 按开放度调整步长."""
    own = agent.evidence_strength()
    target = 0.5 + 0.5 * own + 0.2 * supporting_boost(agent, others) \
        - 0.4 * opposing_pressure(agent, others)
    target = max(0.05, min(0.95, target))
    step = lr * (0.5 + agent.openness)
    new = agent.confidence + step * (target - agent.confidence)
    new = max(0.0, min(1.0, new))
    agent.confidence = round(new, 4)
    agent.confidence_history.append(agent.confidence)
    return agent.confidence


# ---------------------------------------------------------------------------
# 共识度量
# ---------------------------------------------------------------------------
@dataclass
class ConsensusMetrics:
    """一轮辩论后的群体状态."""

    round_no: int
    support_share: float      # 支持阵营人口占比
    mean_confidence: float
    polarization: float       # 阵营间平均置信度差
    disagreement: float       # 全局分歧指数(0~1)
    converged: bool

    def to_dict(self) -> dict:
        return {
            "round": self.round_no,
            "support_share": round(self.support_share, 4),
            "mean_confidence": round(self.mean_confidence, 4),
            "polarization": round(self.polarization, 4),
            "disagreement": round(self.disagreement, 4),
            "converged": self.converged,
        }


def compute_metrics(agents: Sequence[Agent], round_no: int) -> ConsensusMetrics:
    n = len(agents)
    if n == 0:
        return ConsensusMetrics(round_no, 0.0, 0.0, 0.0, 0.0, True)
    supporters = [a for a in agents if a.stance]
    opponents = [a for a in agents if not a.stance]
    mean_conf = sum(a.confidence for a in agents) / n
    # 分歧指数: 置信度的加权标准差(标准差 * 2 归一化到约 0~1)
    var = sum((a.confidence - mean_conf) ** 2 for a in agents) / n
    disagreement = min(1.0, math.sqrt(var) * 2)
    if supporters and opponents:
        s_conf = sum(a.confidence for a in supporters) / len(supporters)
        o_conf = sum(a.confidence for a in opponents) / len(opponents)
        polarization = abs(s_conf - o_conf)
    else:
        polarization = 0.0  # 全员同阵营, 无阵营对立
    converged = disagreement <= 0.12 and polarization <= 0.25
    return ConsensusMetrics(
        round_no=round_no,
        support_share=len(supporters) / n,
        mean_confidence=mean_conf,
        polarization=polarization,
        disagreement=disagreement,
        converged=converged,
    )


@dataclass
class Verdict:
    """裁决结果."""

    proposition: str
    outcome: str              # "支持" / "反对" / "僵持"
    confidence: float
    support_weight: float
    oppose_weight: float
    rationale: str
    metrics: List[ConsensusMetrics] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "proposition": self.proposition,
            "outcome": self.outcome,
            "confidence": round(self.confidence, 4),
            "support_weight": round(self.support_weight, 4),
            "oppose_weight": round(self.oppose_weight, 4),
            "rationale": self.rationale,
            "rounds": [m.to_dict() for m in self.metrics],
        }


# ---------------------------------------------------------------------------
# 辩论引擎
# ---------------------------------------------------------------------------
class DebateEngine:
    """驱动多轮辩论并裁决."""

    def __init__(
        self,
        proposition: str,
        agents: List[Agent],
        convergence_rounds: int = 2,
        lr: float = 0.25,
    ) -> None:
        self.proposition = proposition
        self.agents = agents
        self.convergence_rounds = convergence_rounds
        self.lr = lr
        self.metrics: List[ConsensusMetrics] = []

    def step(self, round_no: int) -> ConsensusMetrics:
        """执行一轮: 所有 agent 依据当前群体状态更新置信度后计算指标."""
        snapshot = list(self.agents)
        for agent in self.agents:
            update_confidence(agent, snapshot, lr=self.lr)
        metrics = compute_metrics(self.agents, round_no)
        self.metrics.append(metrics)
        return metrics

    def run(self, max_rounds: int = 8) -> Verdict:
        """运行辩论直到收敛(连续 convergence_rounds 轮)或用尽轮次."""
        stable = 0
        for round_no in range(1, max_rounds + 1):
            metrics = self.step(round_no)
            if metrics.converged:
                stable += 1
                if stable >= self.convergence_rounds:
                    break
            else:
                stable = 0
        return self.verdict()

    def verdict(self) -> Verdict:
        """加权裁决: 各阵营置信度 * 论据强度 的总和对比."""
        support_weight = sum(
            a.confidence * (0.5 + a.evidence_strength()) for a in self.agents if a.stance
        )
        oppose_weight = sum(
            a.confidence * (0.5 + a.evidence_strength()) for a in self.agents if not a.stance
        )
        total = support_weight + oppose_weight
        if total == 0:
            return Verdict(self.proposition, "僵持", 0.0, 0.0, 0.0, "无有效论据", self.metrics)
        margin = abs(support_weight - oppose_weight) / total
        if margin < 0.08:
            outcome = "僵持"
        elif support_weight > oppose_weight:
            outcome = "支持"
        else:
            outcome = "反对"
        last = self.metrics[-1] if self.metrics else compute_metrics(self.agents, 0)
        if outcome == "僵持":
            rationale = f"双方加权论据接近(差 {margin:.1%})，未能形成有效多数。"
        else:
            rationale = (
                f"{outcome}方加权论据领先 {margin:.1%}，"
                f"经 {len(self.metrics)} 轮辩论分歧指数降至 {last.disagreement:.2f}。"
            )
        return Verdict(
            proposition=self.proposition,
            outcome=outcome,
            confidence=round(margin, 4),
            support_weight=round(support_weight, 4),
            oppose_weight=round(oppose_weight, 4),
            rationale=rationale,
            metrics=self.metrics,
        )

    def to_json(self) -> str:
        return json.dumps(
            {
                "proposition": self.proposition,
                "agents": [a.to_dict() for a in self.agents],
                "metrics": [m.to_dict() for m in self.metrics],
            },
            ensure_ascii=False,
            indent=2,
        )


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------
def build_demo_agents() -> List[Agent]:
    a1 = Agent("证据派", True, 0.7, 0.35)
    a1.add_argument(Argument("多轮实验显示准确率提升 12%", 0.9, 0.8))
    a1.add_argument(Argument("论文提供了可复现数据", 0.8, 0.9))
    a2 = Agent("效率派", True, 0.65, 0.5)
    a2.add_argument(Argument("部署成本下降 30%", 0.7, 0.7))
    a3 = Agent("风险派", False, 0.75, 0.3)
    a3.add_argument(Argument("存在回归缺陷未覆盖", 0.85, 0.75))
    a4 = Agent("审计派", False, 0.6, 0.6)
    a4.add_argument(Argument("缺乏长期稳定性验证", 0.6, 0.8))
    return [a1, a2, a3, a4]


def demo() -> None:
    proposition = "是否在生产环境引入该 Agent 框架"
    engine = DebateEngine(proposition, build_demo_agents(), lr=0.25)
    print("=" * 64)
    print("Debate Consensus Engine · Demo")
    print("=" * 64)
    print("命题:", proposition)
    print("\n初始立场:")
    for a in engine.agents:
        side = "支持" if a.stance else "反对"
        print(f"  {a.name}[{side}] conf={a.confidence:.2f} openness={a.openness:.2f}")
    verdict = engine.run(max_rounds=8)
    print("\n--- 逐轮指标 ---")
    for m in engine.metrics:
        print(f"  第{m.round_no}轮 支持占比={m.support_share:.2f} "
              f"平均置信={m.mean_confidence:.2f} 分歧={m.disagreement:.2f} "
              f"极化={m.polarization:.2f} 收敛={m.converged}")
    print("\n--- 裁决 ---")
    print("  结论:", verdict.outcome, " 置信:", verdict.confidence)
    print("  支持权重:", verdict.support_weight, " 反对权重:", verdict.oppose_weight)
    print("  理由:", verdict.rationale)
    print("\n--- 各 Agent 置信度轨迹 ---")
    for a in engine.agents:
        print(f"  {a.name}: {[round(c,2) for c in a.confidence_history]}")


if __name__ == "__main__":
    demo()
