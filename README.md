# debate-consensus-engine

零依赖的多 Agent 结构化辩论与共识引擎：持有不同立场的 Agent 多轮辩论，按「自身证据 + 盟友增益 - 对手压力」更新置信度，用分歧指数与极化度检测收敛，最后加权裁决产出结论与置信度。

## 1. 项目介绍

单模型容易陷入自身偏见。多 Agent 辩论让不同立场的「专家」互相质证，往往能得到更稳健的结论。本项目独立重写辩论共识的核心机制，不依赖任何 LLM 或第三方库，用确定性规则模拟立场演化，适合教学、流程验证与算法原型。

参考项目与出处：

- Detrol/quorum-cli — https://github.com/Detrol/quorum-cli （多模型结构化辩论 CLI）
- trekhleb/yesbrainer — https://github.com/trekhleb/yesbrainer （模型议会，并行回答→辩论→裁决）
- jonathansantilli/freemad — https://github.com/jonathansantilli/freemad （FREE-MAD 共识自由多智能体辩论）

## 2. 核心架构

```
Argument                 论据 = 强度 * 可信度
Agent                    立场(支持/反对) + 置信度 + 开放度 + 论据集
        │
   opposing_pressure()    对手论据强度 * 对手置信度 (均值)
   supporting_boost()     盟友论据强度均值
   update_confidence()    target = 0.5 + 0.5*自身 + 0.2*盟友 - 0.4*对手
        │                 按 openness 调步长, clip 到 [0,1]
   compute_metrics()      支持占比 / 平均置信 / 极化度 / 分歧指数 / 是否收敛
        │
DebateEngine.run()        逐轮更新, 连续 N 轮收敛即停
        │
   verdict()              各阵营 Σ置信*(0.5+论据强度) 对比 -> 支持/反对/僵持
```

关键设计：分歧指数用置信度的标准差×2 近似（0~1），极化度是两阵营平均置信度之差。收敛需同时满足低分歧、低极化，避免「全员高置信但势均力敌」被误判为收敛。裁决引入 8% 僵持阈值，防止在差距极小时武断下结论。

## 3. 目录结构

```
debate-consensus-engine/
├── src/debate.py              # 核心实现（341 行，库 + demo）
├── tests/
│   ├── test_debate.py         # 18 项 unittest 断言
│   └── make_screenshots.py
├── screenshots/
│   ├── 01-demo.png
│   └── 02-tests.png
├── README.md
└── .gitignore
```

## 4. 运行过程（真实实测输出）

```bash
$ python -m unittest discover -s tests
..................
----------------------------------------------------------------------
Ran 18 tests in 0.001s

OK
```

```bash
$ python src/debate.py
================================================================
Debate Consensus Engine · Demo
================================================================
命题: 是否在生产环境引入该 Agent 框架

初始立场:
  证据派[支持] conf=0.70 openness=0.35
  效率派[支持] conf=0.65 openness=0.50
  风险派[反对] conf=0.75 openness=0.30
  审计派[反对] conf=0.60 openness=0.60

--- 逐轮指标 ---
  第1轮 支持占比=0.50 平均置信=0.64 分歧=0.11 极化=0.02 收敛=True
  第2轮 支持占比=0.50 平均置信=0.62 分歧=0.10 极化=0.01 收敛=True

--- 裁决 ---
  结论: 反对  置信: 0.18
  支持权重: 2.09  反对权重: 3.02
  理由: 反对方加权论据领先 18.0%，经 2 轮辩论分歧指数降至 0.10。

--- 各 Agent 置信度轨迹 ---
  证据派: [0.7, 0.66, 0.64]
  ...
```

## 5. 截图说明

- `screenshots/01-demo.png`：真实运行 demo 的输出，展示初始立场、逐轮指标、裁决与各 Agent 置信度轨迹。
- `screenshots/02-tests.png`：`python -m unittest discover -s tests` 真实输出，18 项断言通过。
- 中文用 `C:/Windows/Fonts/msyh.ttc` 微软雅黑渲染。

## 6. 与参考项目的差距

- quorum-cli / yesbrainer 接入真实 LLM，论据由模型生成，语义丰富；本项目用预置论据 + 确定性更新，语义能力弱但完全可复现、零成本。
- freemad 有 CLI 适配器、记录与 dashboard；本项目聚焦共识算法本身，不含 UI。
- 未建模论据之间的语义蕴含/矛盾关系，`opposing_pressure` 仅按阵营聚合。
- 未来可加：真实 LLM 生成论据、论据相似度去重、Brooks 式权重动态、多命题批量辩论。

## 许可

MIT License.
