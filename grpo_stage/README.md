# GRPO Stage

这个文件夹负责阶段二：在阶段一 LoRA Adapter 的基础上继续做 `GRPO` 强化学习。

## 奖励设计

- 格式奖励：输出能成功解析出 `class_name + boxes` 时加分
- 定位奖励：预测框与真值框的 IoU 越高，奖励越高
- 分类奖励：类别正确时加分；如果任务里有遮挡字段，也会一起计入
- 惩罚：输出崩溃、乱说、无法解析时直接扣分

## 重要提醒

视觉 GRPO 默认 **不要截断 prompt**。  
如果你把 `max_prompt_length` 设得太小，Qwen2.5-VL 的图像 token 数量会和文本模板不一致，训练会直接报错。

所以这里默认做法是：
- 不传 `--max-prompt-length`
- 或者显式传 `--max-prompt-length 0`

另外，阶段二当前**不要使用 `bnb-4bit` 基座，也不要传 `--load-in-4bit`**。  
`Qwen2.5-VL + PEFT + GRPO + 4bit bitsandbytes` 在视觉分支上容易直接崩溃。

所以阶段二请改用类似下面这种非量化基座：

```text
/root/autodl-tmp/Qwen2.5-VL-7B-Instruct
```

## 推荐训练命令

```bash
cd /root/autodl-tmp/infrared_vl_eval_platform
export PYTHONPATH=/root/autodl-tmp/infrared_vl_eval_platform:/root/autodl-tmp/infrared_vl_eval_platform/src:$PYTHONPATH

python -u grpo_stage/train_grpo.py \
  --base-model /root/autodl-tmp/Qwen2.5-VL-7B-Instruct \
  --stage1-adapter-dir /root/autodl-tmp/infrared_vl_eval_platform/artifacts/offline_runs/baseline/lora_adapter \
  --prepared-dir /root/autodl-tmp/infrared_vl_eval_platform/artifacts/prepared_full \
  --output-dir /root/autodl-tmp/infrared_vl_eval_platform/artifacts/grpo_runs/grpo_baseline \
  --task-types localize describe \
  --max-steps 300 \
  --num-generations 4
```

## 评测命令

```bash
python -u grpo_stage/evaluate_adapter.py \
  --base-model /root/autodl-tmp/Qwen2.5-VL-7B-Instruct \
  --adapter-dir /root/autodl-tmp/infrared_vl_eval_platform/artifacts/grpo_runs/grpo_baseline/grpo_adapter \
  --test-jsonl /root/autodl-tmp/infrared_vl_eval_platform/artifacts/prepared_full/test.jsonl \
  --output-dir /root/autodl-tmp/infrared_vl_eval_platform/artifacts/grpo_runs/grpo_baseline/eval
```

## 推荐流程

1. 先用 `offline_runner/run_all.py --mode formal` 跑完阶段一
2. 看阶段一总榜，挑一个阶段一 adapter 作为 GRPO 起点
3. 跑 `train_grpo.py`
4. 跑 `evaluate_adapter.py`
5. 最后再用统一评测脚本对阶段一和阶段二结果做对比
