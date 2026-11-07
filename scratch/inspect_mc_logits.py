import torch

st = torch.load('runs/turbine_r1_missing_6_w4_e3-10e6ad8b/train_out/motion_component_logits.pth', map_location='cpu')
print("Logits shape:", st.shape)
print("Min:", st.min().item(), "Max:", st.max().item(), "Mean:", st.mean().item())

# Softmax responsibilities:
# In MotionComponents: q, q0 = softmax([0, logits], dim=-1)
# With K=1, logits is [N, 1]. null component is 0.
# responsibilities:
logits_with_null = torch.cat([torch.zeros_like(st), st], dim=-1)
probs = torch.softmax(logits_with_null, dim=-1)
q0 = probs[:, 0]
q1 = probs[:, 1]
print("q0 (null) mean:", q0.mean().item(), "min:", q0.min().item(), "max:", q0.max().item())
print("q1 (comp) mean:", q1.mean().item(), "min:", q1.min().item(), "max:", q1.max().item())
print("Number of points with q1 > 0.5:", (q1 > 0.5).sum().item(), "out of", len(q1))
print("Number of points with q1 > 0.1:", (q1 > 0.1).sum().item(), "out of", len(q1))
print("Number of points with q1 > 0.9:", (q1 > 0.9).sum().item(), "out of", len(q1))
