用户刚过国庆，失忆了，需要我完整回忆项目目标、架构设计、实现步骤、当前进度。我要从项目背景开始，用清晰的分层结构讲清楚，不要太技术术语堆砌，但关键节点要准确。


# 🚀 my_DeepEval 项目状态恢复速报（2026-10-08）

## 🎯 1. 一句话讲清「我们在做什么」

我们在做 **「AI+机器人领域技术面试助手」的评测闭环**：
> 先建立开源基座模型（Qwen2.5 0.5B/3B）在 8 道专业面试题上的 S0 能力基线，然后用 LoRA SFT 做领域微调，再用同一套评测体系量化「微调涨了多少分」，最终目标是把 3B 模型的均分从 4.81 拉到接近 DeepSeek 的 7.19。

---

## 🏗️ 2. 5 组件架构（你之前反复纠偏确认过的分层，角色绝对不混）

| 组件角色 | 对应文件 | 负责什么 |
|---|---|---|
| 📚 **题库** | `data/benchmark/s0_dataset.jsonl` | 8 道 AI+机器人专业题（4 种题型 × 3 档难度，已移除 STAR/行为面软技能） |
| 🤖 **被测模型客户端** | `models/model_client.py` | 调用本地 Qwen2.5 或云端 DeepSeek，**参数解耦设计**（生成参数全部从 payload 显式传，不依赖服务端默认） |
| 🚦 **S0 纯规则过滤** | `eval_scripts_method/run_s0_batch.py` 内的 `S0RuleFilter` v4 | 零成本筛低级错误（长度/抄题复读/违规词/无意义重复字符），已删重叠率毒药算法，误杀率 0% |
| ⚖️ **LLM-as-Judge 打分器** | `metrics/s0_standard_metric.py` | 调 DeepSeek-reasoner 当评委，**6 行纯文本抽分**（不强求 JSON，避免解析失败），4 维度 10 分制（框架3/话术2/范式3/策略2） |
| 🎬 **考场总控** | `eval_scripts_method/run_s0_batch.py' 的 main()函数 ,批量读题→喊被测答→过规则→喊评委打分→汇总出 JSON 报告 |

---


## 📅 3. 完整路线图（4 大阶段，标红=已完成）

| 阶段 | 内容 | 状态 | 关键产出 |
|---|---|---|---|
| **Phase 1** | 环境修复 + 题库改造 + 打分器/规则引擎重构 | ✅ 全部完成 | deepeval 不兼容解决 / S0RuleFilter v4 / 6 行抽分打分器 |
| **Phase 2** | 建立 4 条 S0 基线（天花板 + 2 个开源基座） | ✅ 全部 VERIFIED | 见下方硬数据表 |
| **Phase 3** | LoRA SFT 领域微调 | 🔲 待启动 | 选基座→准备数据→调参训练 |
| **Phase 4** | SFT 后重跑 S0 + 逐题分析 + 迭代数据 | 🔲 待启动 | 「微调前 vs 微调后」涨分对比 |

---

## ✅ 4. 已 VERIFIED 的硬数据（国庆前最后结果，3 模型真实横比）

| 模型 | 均分 | 面试通过率(≥6分) | vs 天花板差距 = SFT 可争取空间 |
|---|---|---|---|
| 🏆 **DeepSeek-reasoner（Gold Baseline 天花板）** | **7.19 / 10** | 87.5%（7/8） | 0 |
| 🟢 **Qwen2.5-3B-Instruct（修复后真实值）** | **4.81 / 10** ✅ 国庆前刚出 | 37.5%（3/8） | **+2.38 分** |
| 🔴 Qwen2.5-0.5B-Instruct | 3.06 / 10 | 12.5%（1/8） | +4.13 分 |

### 逐题能力结论（调 SFT 数据时要用到）：
- ✅ **3B 比 0.5B 强的地方（+3~5 分）**：架构设计题（s0_005 前台机器人 / s0_006 AMR 软件栈）、概念解释结构化（s0_002 SLAM）
- ❌ **两个基座都弱的地方（排障题 s0_007 = 2.5 / 1.0）**：需要「故障树 + 假设验证链」的逻辑推理，SFT 数据要专门补这类

---

## 💡 5. 关键设计决策 & 踩过的坑（防止你再踩一遍）

| 坑 | 最终方案（已落地） |
|---|---|
| ❌ deepeval 4.x 每次小版本改 GEval 参数签名，反复炸 | ✅ 彻底弃用 deepeval 打分类，**自实现 InterviewStandardMetric**（HTTP 直连 + 6 行正则抽分） |
| ❌ S0RuleFilter 字符重叠率算法误杀率 50%（专业题 100% 判复读） | ✅ v3 **删掉重叠率**，长度放宽到 3 万字，重复字符检测先去 markdown 分隔线 |
| ❌ 强 JSON 契约对 Reasoner 不友好，6/8 道解析失败判 0 | ✅ 改回**6 行纯文本格式抽分**（总分/4维度/评语），简单正则无 fallback |
| ❌ 客户端只传 `max_tokens`，LLaMA-Factory 吃 `max_new_tokens`，静默截断到 1024 | ✅ **参数解耦**：payload 双名同传 `max_tokens` + `max_new_tokens` + `repetition_penalty` + `do_sample` 全显式传，不依赖服务端默认 |
| ❌ 评委客户端漏取 `reasoning_content`，Reasoner 把评分写在推理链里→空→判 0 | ✅ `s0_standard_metric.py` 加 **reasoning_content/thinking/reasoning 三级兜底**（国庆前最后修的那个 bug，直接让 3B 均分从 3.25→4.81） |

---

## 🖥️ 6. 快速恢复 AutoDL 工作环境（3 条命令直接抄）

```
# ① 进项目目录 + 确认 3 份基线报告都在
cd ~/LLaMA-Factory/my_DeepEval && ls outputs/

# ② 杀旧端口 + 起 Qwen2.5-3B 服务（如果要继续跑评测/生成 SFT 数据）
pkill -9 -f llamafactory-cli ; sleep 3
cd ~/LLaMA-Factory && llamafactory-cli api --model_name_or_path /root/autodl-tmp/Qwen2.5-3B-Instruct --template qwen --infer_dtype float16 --max_length 32768

# ③ 验证服务起来了（新开终端）
curl -s http://127.0.0.1:8000/v1/chat/completions -H "Content-Type: application/json" -d '{"model":"default","messages":[{"role":"user","content":"hi"}],"max_tokens":32}' | python3 -c "import sys,json;d=json.load(sys.stdin);print(d['choices'][0]['message']['content'][:50])"
```

---

## 🚀 7. 现在立刻可以选的 2 条路线

### 路线 A：快速 SFT 上限验证（推荐，2 小时出结果，验证「SFT 能不能涨分」）
1. 用 DeepSeek-reasoner 批量生成 8 道 S0 题的「满分标准答案」
2. 复制 10~20 份做成 ShareGPT 格式小数据集（过拟合一下，验证天花板）
3. 跑 LoRA SFT（3B + rank=8 + lr=5e-5 + 3 epoch，单卡 24GB 20 分钟）
4. 重跑 S0 → 看均分能不能从 4.81 → 6.5+

### 路线 B：正经准备 SFT 训练数据（正式路线，出最终可用模型）
整理 100~300 条 AI+机器人面试题（ShareGPT 格式 conversations），按题型分布：
- 概念解释 30% / 对比选型 25% / 架构设计 25% / 排障思路 20%（重点补排障题，两个基座都弱在这里）

---

**看完回一句话：走路线 A 还是路线 B？或者你有别的想法？**