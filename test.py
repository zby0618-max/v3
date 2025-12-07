import torch
from mymodel.BCHNet_2 import BCHNetworkDenseAffinity

model = BCHNetworkDenseAffinity(use_gl=True).cuda()
model.train_mode()

q = torch.randn(1, 3, 400, 400, device='cuda')
s = torch.randn(1, 3, 400, 400, device='cuda')
mask = torch.randint(0, 2, (1, 400, 400), device='cuda').float()

logits, _, _ = model(q, s, mask)
print('logits shape:', logits.shape)
(logits.sum()).backward()
print('backward ok')