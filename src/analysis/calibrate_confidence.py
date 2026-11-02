"""独立验证标签的候选可靠性温度校准。

输入 JSON 含等长 logits 与 targets，targets 可以是核验过的 0/1 或软概率。
不要以注释缺失标记作为负例，不要用测试集拟合。输出温度通过训练/采样的
--set model.confidence_temperature=... 接入，Brier/ECE 仅描述输入标签口径。
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import torch
import torch.nn.functional as F


def confidence_metrics(probabilities, targets, bins=10):
    """报告二分类 Brier 与按预测概率等宽分箱的 ECE。"""
    brier = (probabilities-targets).square().mean()
    ece = probabilities.new_zeros(())
    indices = (probabilities*bins).long().clamp(max=bins-1)
    for index in range(bins):
        mask=indices==index
        if mask.any():
            ece += mask.float().mean()*(probabilities[mask].mean()-targets[mask].mean()).abs()
    return {'brier':float(brier),'ece':float(ece)}


def fit_temperature(logits, targets):
    """只优化一个正温度，不改变片段图或映射预测参数。"""
    logits=torch.as_tensor(logits,dtype=torch.float64).flatten()
    targets=torch.as_tensor(targets,dtype=torch.float64).flatten()
    if not logits.numel() or logits.shape!=targets.shape or not torch.isfinite(logits).all() or not torch.isfinite(targets).all() or ((targets<0)|(targets>1)).any():
        raise ValueError('需要非空、有限、等长的 logits 和 [0,1] targets')
    parameter=torch.zeros((),dtype=torch.float64,requires_grad=True)
    optimizer=torch.optim.LBFGS([parameter],max_iter=40,line_search_fn='strong_wolfe')
    def closure():
        optimizer.zero_grad()
        temperature=parameter.clamp(-5,5).exp()
        loss=F.binary_cross_entropy_with_logits(logits/temperature,targets)
        loss.backward()
        return loss
    optimizer.step(closure)
    temperature=float(parameter.detach().clamp(-5,5).exp())
    return {'temperature':temperature,'count':len(logits),
        'before':confidence_metrics(logits.sigmoid(),targets),
        'after':confidence_metrics((logits/temperature).sigmoid(),targets)}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',required=True)
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    data=json.loads(Path(args.input).read_text())
    report=fit_temperature(data['logits'],data['targets'])
    path=Path(args.output); path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print(json.dumps(report,ensure_ascii=False))

if __name__=='__main__': main()
