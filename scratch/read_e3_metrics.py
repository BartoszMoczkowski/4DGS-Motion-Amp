import json

d = json.load(open('runs/turbine_r1_missing_6_w4_e3-10e6ad8b/eval_w2.json'))
psnrs = [v['psnr_db'] for v in d['cameras'].values()]
ssims = [v['ssim'] for v in d['cameras'].values()]
tstds = [v['tstd_ratio_rotor'] for v in d['cameras'].values()]

print(f"Mean PSNR: {sum(psnrs)/len(psnrs):.4f} dB")
print(f"Mean SSIM: {sum(ssims)/len(ssims):.4f}")
print(f"Mean TSTD Ratio: {sum(tstds)/len(tstds):.4f}")

for cam, v in d['cameras'].items():
    print(f"  {cam}: PSNR = {v['psnr_db']:.2f} dB, SSIM = {v['ssim']:.4f}, TSTD = {v['tstd_ratio_rotor']:.3f}")
