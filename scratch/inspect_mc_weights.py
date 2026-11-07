import torch

st = torch.load('runs/turbine_r1_missing_6_w4_e3-10e6ad8b/train_out/motion_components.pth', map_location='cpu')
print("Keys:", list(st.keys()))
for k, v in st.items():
    if isinstance(v, torch.Tensor):
        print(f"  {k}: shape={v.shape}, values={v.tolist()}")
    else:
        print(f"  {k}: {v}")
