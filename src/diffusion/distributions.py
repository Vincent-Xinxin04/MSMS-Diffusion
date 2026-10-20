"""节点数分布采样（与 DiGress 保持一致）。"""
import torch


class DistributionNodes:
    def __init__(self, histogram):
        """根据节点数直方图采样节点数。

        :param histogram: dict，键为节点数、值为计数；或已归一化的概率向量。
        """
        if isinstance(histogram, dict):
            max_n = max(histogram.keys())
            prob = torch.zeros(max_n + 1)
            for num_nodes, count in histogram.items():
                prob[num_nodes] = count
        else:
            prob = histogram
        self.prob = prob / prob.sum()
        self.m = torch.distributions.Categorical(self.prob)

    def sample_n(self, n_samples: int, device) -> torch.Tensor:
        return self.m.sample((n_samples,)).to(device)

    def log_prob(self, batch_n_nodes: torch.Tensor) -> torch.Tensor:
        p = self.prob.to(batch_n_nodes.device)
        return torch.log(p[batch_n_nodes] + 1e-6)
