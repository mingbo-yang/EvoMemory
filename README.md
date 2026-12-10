# EvoMemory v6.2 with paired confirmation

v6 在同一母体上初筛候选，再在独立题流上确认记忆和角色是否替换。部署分支的轨迹与终态直接成为下一轮的学习起点。正式规格为启动 60 题、每轮初筛 60 题及确认 90 题。运行入口为 `v6-arm` 和 `v6-frozen`。[v6 修改计划与验收](docs/v6-plan.md)

正式实验通过题表中的 `independent_review.rule=paired-confirm90-margin3-v1` 启用复测。若首批 90 题的候选净胜差绝对值不超过 3，再用预登记的另一批 90 道题做配对确认。已执行的确认批次合计净胜超过 3 题才采纳候选。[复测规则、题表和运行命令](docs/v6.2-repair-plan-zh.md#paired-confirm90)

题表中的 `implementation_version` 启用绑定证据的角色请求、候选行为回执和独立复核。角色语法使用 XGrammar 0.2.9，可用 `EVOMEMORY_XGRAMMAR_PYTHON` 指向含该版本的解释器。各模型的每轮 `runtime.json` 都会记录可比对的 `source_tree_sha256`。原版四批各 24 道复核题的 HotpotQA 登记仍可使用 `--hotpot-review-train` 和 `--review-exclude`。

## 既有协议

每组可提出 0–3 个候选，宿主在评测前按源码去重。v5.4 的记忆机制、Reviewer 和 Evolver 都须在同题比较中严格胜出才能替换已有版本。每个角色的开发证据、每个候选的行为观察以及冻结评测的环境均可回溯。[v5.4 执行与核验](docs/v5.md#v54-的执行与核验)

v5.1 新增受预算约束的分族记忆容量与存储超限返修。使用 `prepare-v5 --storage-evolution` 登记这个版本。预算与返修规则写入新运行的正式题表。[v5.1 运行说明](docs/v5.md#v51-的容量与超限返修)

本目录包含基于 v3 并行评测版本的 **Reviewer 与 Evolver 协同进化初试**。Reviewer 负责诊断，Evolver 负责把诊断变为可测试的记忆机制。两者独立判断是否修订，统一通过环境实测决定是否采纳。六类 ALFWorld 任务共享机制、诊断策略、提案策略及进化历史，每类独立维护任务记忆。正式论文指定 D 为完整方法，A/B/C 为消融。各组完成预登记轮次后，通过 `coevolve-frozen` 从最后的部署检查点直接跑同一套 100 题。 [冻结评测命令](docs/v5.md#正式论文的冻结评测)

**Evolving agent memory mechanisms with structured experience from earlier mechanism changes.**

EvoMemory evolves the program that supplies memory to a fixed Executor. A
Reviewer diagnoses observed behavior. Evolution Memory stores evidence
from earlier edits for subsequent proposals.

| Workflow | Entry point | What can change |
|---|---|---|
| [Six-family v4 campaign](docs/coevolution_pilot.md) | `python -m rsi_paired prepare-coevolution --protocol mixed-10x60` | Shared Task Memory program and independently revisable Reviewer and Evolver strategies |
| Online task stream | `python -m math_apps_online` | The Task Memory program, with feedback on the same task |
| ALMA campaign | `python -m phase1_codegen` | The Task Memory program across a registered campaign |
| [Paired proposal-policy search](docs/rsi_paired.md) | `python -m rsi_paired` | The Task Memory program and the Evolver's proposal policy |

From this paired-search checkout, run `python -m rsi_paired`. Both proposal policies generate fresh mechanisms
from the same starting program, learning state and external evidence.
See the [English run guide](docs/rsi_paired.md) or the
[中文运行说明](docs/rsi_quickstart_zh.md) for the six-task native smoke test.
The [formal ALFWorld guide](docs/rsi_formal_alfworld.md) describes six rounds per task
family, the sequential transfer of Evolution Memory and the paired 100-game final tests.

## Task Memory evolution

```mermaid
flowchart LR
    T[Task] --> X[Fixed Executor]
    M[Task Memory program] --> X
    X --> F[Native outcome and execution evidence]
    F --> R[Fixed Reviewer]
    R --> E[Fixed Evolver]
    H[Structured Evolution Memory] --> E
    E --> C[Candidate memory code]
    C --> V[Contract, isolated execution and native validation]
    V --> R
    V --> A[Fixed adoption decision]
    A --> M
    A --> H
```

Every memory program implements `on_event(state, event, context)`. The fixed
events are `task_start`, `before_action`, `after_observation`, and `task_end`.
The implementation controls its state, session, and memory output within fixed
interfaces and resource limits. Generated Python runs in isolated Linux workers
with language validation, syscall filtering, and CPU/memory/output budgets.

The online stream keeps Task Memory local to each task family while sharing
Evolution Memory within a dataset. Accepted code carries across families.
The registered ALMA campaign has its own environment-wide continuity protocol.
Different datasets/environments never share their memory stores implicitly.

## Install

Use **Linux and Python 3.10 or 3.11**. The isolation layer requires `libseccomp`;
there is no unrestricted execution fallback.

```bash
git clone --branch v4 https://github.com/mingbo-yang/EvoMemory.git
cd EvoMemory
python3.10 -m venv .venv
source .venv/bin/activate
pip install -e '.[models,data,dev]'
# Debian/Ubuntu: sudo apt-get install libseccomp2 git
```

Start your own local OpenAI-compatible model endpoint separately. EvoMemory
does not start, stop, drain, or acquire other users' model services. Configure
the checkpoint and served model name explicitly:

```bash
cp .env.example .env
# Edit the checkpoint path in .env, then:
source .env
python -m scripts.register_model --model "$EVOMEMORY_MODEL_PATH" \
  --output "$EVOMEMORY_MODEL_MANIFEST"
python -m math_apps_online --help
```

The checkpoint registration hashes metadata and records weight-shard sizes;
it is not a full hash of the model weights. The endpoint must advertise the
expected model/checkpoint identity. Only configured loopback HTTP endpoints
are permitted. No remote API credentials are needed or forwarded.

## Prepare data and run

Download benchmarks explicitly under their upstream terms. Setup commands do
not call a model or execute a task. APPS downloads exceed 1 GB, plus the author
archive used for identity verification.

```bash
python -m scripts.prepare_assets alma
python -m scripts.prepare_assets math
python -m scripts.prepare_assets apps
# Optional native embodied benchmark:
pip install -e '.[alfworld]'
python -m scripts.prepare_assets alfworld
```

MATH uses eligible integer-answer algebra/number-theory questions, not the full
MATH score. APPS uses its native call-based and standard-I/O interfaces.
ALFWorld uses the official 200-instance EvoMemBench CrossEp-Emb mapping with
ALMA's original action loop and a 30-action budget. This is EvoMemory's online
protocol on those instances, not a reproduction of the benchmark leaderboard.

```bash
# Outcome-blind plans; do not run the task stream:
python -m math_apps_online plan math --per-family 8
python -m math_apps_online plan apps --per-family 8
python -m math_apps_online plan alfworld --per-family 2

# Each condition needs its own fresh output directory:
python -m math_apps_online run math --per-family 8 \
  --condition no_external_em --output runs/math_control_seed11
python -m math_apps_online run math --per-family 8 \
  --condition cross_type_em --output runs/math_transfer_seed11
```

On a failed first attempt the fixed Reviewer diagnoses, Evolution Memory is
retrieved, and the Evolver gets a proposal opportunity. Candidate validation is
on the same item. An evidence-grounded adoption also requires native **0 → 1**;
the Reviewer can request continuation or stop. The online repair loop has no
fixed proposal-count or aggregate-cost cap, so record and monitor actual costs.
The two conditions must use identical item order, initial program, model,
seeds, permissions, and resource settings.

Report **first-attempt accuracy** separately from **eventual solved rate after
feedback**. A repaired answer is not evidence of an unseen-task transfer gain.
Compare subsequent first attempts, including new families, with actual costs.

See [online protocol](docs/online_protocol.md),
[ALMA campaign protocol](docs/alma_campaign.md),
[configuration](docs/configuration.md), and
[data preparation](docs/datasets.md) for details.

## Repository layout

| Directory | Purpose |
|---|---|
| `phase1_codegen/roles/` | Fixed Reviewer and Evolver implementations |
| `phase1_codegen/reporting/` | Offline experiment reports |
| `phase1_codegen/` | Event contract, memory execution, evidence, orchestration, adoption |
| `rsi_paired/` | Paired proposal-policy search, native smoke run and receipt audit |
| `math_apps_online/` | Transactional online task-stream scheduling and reporting |
| `evomem/` | ALMA/model transport and common infrastructure |
| `benchmarks/` | Pinned MATH/APPS and CrossEp-Emb adapters and host-side judging |
| `scripts/` | Explicit checkpoint registration and upstream asset preparation |
| `tests/core/`, `tests/online/`, and release tests | CPU contracts, separate from installed runtime code |
| `docs/` | Method, setup, protocol, and release limitations |

## Tests and evidence

See the [architecture and code map](docs/architecture.md) for module ownership,
entry points, and the full development-test commands. Workflow documentation is
maintained under `docs/` rather than duplicated inside runtime packages.

```bash
python -m pytest -q
python -m build
```

Native integration tests require separately prepared assets and are skipped
when these assets are absent. Unit tests and fake transports are not research
results. The paired branch documents its native engineering validation separately.
See [release scope](docs/release_scope.md) for portability edits and validation.

## License and upstream projects

Original EvoMemory code is released under the [MIT License](LICENSE).
ALMA, benchmark datasets, model weights, and other upstream assets retain their
own terms; they are downloaded separately and are not covered by this license.
See [third-party notices](THIRD_PARTY_NOTICES.md).

Please use [GitHub Issues](https://github.com/mingbo-yang/EvoMemory/issues) for
bugs and reproducible reports. See [CONTRIBUTING.md](CONTRIBUTING.md).
