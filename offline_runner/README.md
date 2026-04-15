# Offline Runner

这个文件夹现在只负责阶段一，也就是：

- `baseline`
- `repeat-localize`

如果你要在 AutoDL 上脱机顺序完成阶段一训练，主入口就是：

```bash
cd /root/autodl-tmp/infrared_vl_eval_platform
export PYTHONPATH=/root/autodl-tmp/infrared_vl_eval_platform:/root/autodl-tmp/infrared_vl_eval_platform/src:$PYTHONPATH
python -u offline_runner/run_all.py --mode formal
```

推荐顺序：

1. 先跑 `--mode smoke`
2. 冒烟通过后再跑 `--mode formal`
3. 阶段一完成后，再进入 `grpo_stage/` 做阶段二强化学习

主要输出目录：

- `artifacts/offline_runs/`: 两组阶段一模型
- `artifacts/offline_suite_eval/`: 两组阶段一总榜与总结
- `offline_runner/docs_output/`: 项目说明 Word 文档
