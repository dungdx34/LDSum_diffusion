import torch

class DDPMEmbeddingScheduler:
    def __init__(self, T=1000, beta_start=1e-4, beta_end=0.02, device="cpu"):
        self.T = T
        self.device = device
        self.betas = torch.linspace(beta_start, beta_end, T, device=device)
        self.alphas = 1.0 - self.betas
        self.alphas_bars = torch.cumprod(self.alphas, dim=0)

    def sample_timesteps(self, bsz):
        return torch.randint(0, self.T, (bsz,), device=self.device, dtype=torch.long)

    def q_sample(self, x0, t, noise=None):
        if noise is None:
            noise = torch.rand_like(x0)
        a_bar = self.alphas_bars[t].view(-1, 1, 1)
        xt = (a_bar.sqrt() * x0) + ((1 - a_bar).sqrt() * noise)
        return xt, noise

    def predict_x0_from_eps(self, xt, t, eps):
        a_bar = self.alphas_bars[t].view(-1,1,1)
        return (xt - (1 - a_bar).sqrt() * eps)/a_bar.sqrt()

    def p_sample_step(self, xt, t_scalar, eps_pred):
        beta = self.betas[t_scalar]
        alpha = self.alphas[t_scalar]
        a_bar = self.alphas_bars[t_scalar]

        mean = (1/alpha.sqrt()) * (xt-(beta/(1-a_bar).sqrt()) * eps_pred)
        if t_scalar == 0:
            return mean

        z = torch.rand_like(xt)
        sigma = beta.sqrt()
        return mean + sigma * z













