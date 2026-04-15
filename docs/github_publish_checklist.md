# GitHub 公开上传清单

## 1. 推荐作为主仓库的项目

建议你把当前这个仓库作为主公开项目：

- [infrared_vl_eval_platform](F:/大模型/AI大模型工程师/3、进阶篇/4-多模态大模型项目实战/infrared_vl_eval_platform)

原因很简单：

- 它天然就是“微调 + 后训练 + 评测闭环”的完整项目
- 训练路线清楚，容易让评审理解
- 更适合作为比赛主页
- 智能体项目可以作为补充链接，不必和主仓库揉在一起

## 2. 公开仓库建议保留的内容

以下内容建议上传：

- `README.md`
- `pyproject.toml`
- `LICENSE`
- `.gitignore`
- `src/infrared_vl_eval_platform/`
- `scripts/`
- `offline_runner/`
- `grpo_stage/`
- `tests/`
- `docs/post_training_project_intro.md`
- `docs/competition_form_answers.md`
- `docs/github_publish_checklist.md`

这些内容已经足够支撑：

- 项目介绍
- 方法说明
- 训练逻辑
- 评测闭环
- 代码结构展示

## 3. 不建议上传的内容

以下内容建议不要上传：

- `artifacts/`
- `.pytest_cache/`
- `.tmp/`
- `.tmp_tests/`
- `.idea/`
- `__pycache__/`
- 所有模型权重和 Adapter
- 中间推理结果
- 导出的 Word 文档
- 历史实验 notebook
- 重复目录 `LoRA-GRPO/`

原因：

- 体积大
- 干扰阅读
- 有些是中间实验痕迹，不利于公开展示
- 重复目录会让仓库显得不够干净

## 4. 建议的 GitHub 仓库名

推荐你用下面这几个名字中的一个：

- `infrared-multimodal-posttraining`
- `infrared-posttraining-platform`
- `qwen2vl-infrared-posttraining`

如果你想更偏比赛展示，推荐：

- `infrared-multimodal-posttraining`

这个名字清楚、专业，而且不局限于某一个训练阶段。

## 5. 仓库首页建议呈现的内容

GitHub 首页最重要的是这几个部分：

1. 项目一句话定位  
说明这是做什么的，不要一上来就铺技术细节。

2. 项目解决的问题  
告诉评审你为什么要做这个项目。

3. 核心方法  
把数据、LoRA、GRPO、评测、误差分析串起来。

4. 项目亮点  
强调闭环、阶段化训练、多维评测、可扩展性。

5. 代码结构  
让人一眼知道仓库是清晰的。

6. 快速开始  
展示你不是“只有文档”，而是真的能跑。

## 6. 推荐的展示策略

推荐你这样放链接：

- 主链接：后训练项目仓库
- 补充链接：智能体项目仓库

也就是说：

- 比赛主页看主仓库
- 如果评审继续看，会发现你还有下游智能体系统

这样整体会显得非常完整。

## 7. 上传前最后检查

上传前请确认：

- README 已经替换成 GitHub 展示版
- `.gitignore` 已启用
- 没有把模型权重一起传上去
- 没有把个人隐私、路径、账号信息写进文档
- 文档中引用的内容都能被公开展示

## 8. 最终建议

对于这次比赛，不建议把“后训练”和“智能体”硬塞进同一个代码仓库。  
更好的方式是：

- 主项目上传“后训练平台”
- 智能体项目作为附加成果链接

这样会更清晰，也更利于评审理解你的项目主线。
