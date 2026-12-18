"""NSARM post-processing: color transfer + wavelet-band fusion.

One checkpoint, two output variants (paper Table 1):
  - Variant A (with refinement):  HF from `no_adjust` + LF from `adjust_last_sum`,
    then boost the finest wavelet band of the fused image.
  - Variant F (without refinement): only `no_adjust`, color-fixed, finest band boosted.

Core primitives (identical math to the internal evaluation pipeline):
  colorfix(sr, lq)  : wavelet_color_fix(adain_color_fix(SR, LQ), LQ), 5-level pyramid
  fuse(hi, lo)      : HF(hi)*hw + LF(lo)*lw, luminance-normalized to `lo`
  band(img, lv, b)  : decompose `lv` levels, HF * b, luminance-normalized
"""
import os, sys, json, glob, argparse
import numpy as np, cv2, torch
from torch.nn import functional as F
from PIL import Image


def blur(x, r):
    k = torch.tensor([[.0625, .125, .0625], [.125, .25, .125], [.0625, .125, .0625]],
                     dtype=x.dtype, device=x.device)[None, None].repeat(3, 1, 1, 1)
    return F.conv2d(F.pad(x, (r, r, r, r), mode='replicate'), k, groups=3, dilation=r)


def decomp(x, lv):
    """Multi-scale decomposition: returns (sum of high-freq, low-freq) over `lv` levels."""
    h = torch.zeros_like(x)
    for i in range(lv):
        l = blur(x, 2 ** i)
        h = h + (x - l)
        x = l
    return h, l


def _Y(t):
    return 0.299 * t[:, 0] + 0.587 * t[:, 1] + 0.114 * t[:, 2]


def colorfix(sr_u8, lq_path, beta=1.0, dev='cuda'):
    """wavelet_color_fix(adain_color_fix(SR, LQ), LQ) in one pass, high-freq scaled by beta.

    LQ is resized to the SR resolution (1024x1024 in our setup) as the color reference.
    beta=1 reproduces the plain `_adjust_1` color-fixed output.
    """
    lq = np.asarray(Image.open(lq_path).convert('RGB').resize((1024, 1024)))
    sr = torch.from_numpy(np.ascontiguousarray(sr_u8)).permute(2, 0, 1)[None].float().to(dev) / 255.
    s = torch.from_numpy(np.ascontiguousarray(lq)).permute(2, 0, 1)[None].float().to(dev) / 255.

    def ms(f):
        b, c = f.shape[:2]
        v = f.reshape(b, c, -1).var(dim=2) + 1e-5
        return (f.reshape(b, c, -1).mean(dim=2).reshape(b, c, 1, 1),
                v.sqrt().reshape(b, c, 1, 1))

    sm, ss = ms(s)
    cm, cs = ms(sr)
    a = (((sr - cm) / cs) * ss + sm).clamp_(0, 1)
    a = a.mul(255).byte().float() / 255.  # 8-bit round-trip, matches the training-time pipeline
    out = (beta * decomp(a, 5)[0] + decomp(s, 5)[1]).clamp_(0, 1)
    return out[0].permute(1, 2, 0).mul(255).byte().cpu().numpy()


def fuse(hi_u8, lo_u8, lv, lw, dev='cuda', hw=1.0):
    """HF(hi)*hw + LF(lo)*lw, luminance (Y-mean) normalized to `lo`, scale clamped to [0.5, 2]."""
    h = torch.from_numpy(hi_u8).permute(2, 0, 1)[None].float().to(dev) / 255.
    l = torch.from_numpy(lo_u8).permute(2, 0, 1)[None].float().to(dev) / 255.
    out = decomp(h, lv)[0] * hw + decomp(l, lv)[1] * lw
    s = (_Y(l).mean().clamp(min=1e-6) / _Y(out).mean().clamp(min=1e-6)).item()
    out = (out * max(.5, min(2., s))).clamp_(0, 1)
    return out[0].permute(1, 2, 0).mul(255).byte().cpu().numpy()


def band(img_u8, lv, b, dev='cuda'):
    """Boost the high-frequency band (finest `lv` levels) by factor `b`, luminance-normalized."""
    x = torch.from_numpy(img_u8).permute(2, 0, 1)[None].float().to(dev) / 255.
    h, l = decomp(x, lv)
    out = l + b * h
    s = (_Y(x).mean().clamp(min=1e-6) / _Y(out).mean().clamp(min=1e-6)).item()
    out = (out * max(.5, min(2., s))).clamp_(0, 1)
    return out[0].permute(1, 2, 0).mul(255).byte().cpu().numpy()


# ---------------------------------------------------------------- variants ---

def variant_A(hi_u8, lo_u8, dev='cuda'):
    """Paper 'ours (with refinement)': fuse(no_adjust_adj1, adjust_last_sum_adj1, 4 levels,
    lw=1.5) then boost the finest 1 level by 1.3."""
    out = fuse(hi_u8, lo_u8, 4, 1.5, dev, 1.0)
    return band(out, 1, 1.3, dev)


def variant_F(hi_u8, dev='cuda'):
    """Paper 'ours (without refinement)': only the no_adjust color-fixed image,
    finest 1 level boosted by 1.3."""
    return band(hi_u8, 1, 1.3, dev)


def main():
    ap = argparse.ArgumentParser(description='NSARM post-processing (variants A / F)')
    ap.add_argument('--infer_dir', required=True,
                    help='inference output root, containing no_adjust/ and adjust_last_sum/')
    ap.add_argument('--meta_dir', required=True,
                    help='jsonl metadata dir: one {dataset}.jsonl per dataset, each line '
                         '{"image_path": ..., "long_caption": ...}; image_path points to the LQ input')
    ap.add_argument('--datasets', default='DIV2K_realsergan,DRealSR_256,RealSR_256,RP60_256')
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--variant', default='both', choices=['A', 'F', 'both'])
    ap.add_argument('--device', default='cuda')
    a = ap.parse_args()
    dev = a.device

    for ds in a.datasets.split(','):
        # 1) color-fix both branches against the LQ input
        lqmap = {}
        for line in open(os.path.join(a.meta_dir, f'{ds}.jsonl')):
            d = json.loads(line)
            lqmap[os.path.basename(d['image_path'])] = d['image_path']

        cached = {}  # name -> (adj1_no_adjust, adj1_adjusted)
        for at in ('no_adjust', 'adjust_last_sum'):
            srcs = sorted(glob.glob(os.path.join(a.infer_dir, at, ds, '*.png')))
            for p in srcs:
                n = os.path.basename(p)
                sr = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
                cached.setdefault(n, {})[at] = colorfix(sr, lqmap[n], 1.0, dev)

        # 2) build variants
        if a.variant in ('A', 'both'):
            od = os.path.join(a.out_dir, 'NSARM_A_fused_refine', ds)
            os.makedirs(od, exist_ok=True)
            for n, d in cached.items():
                out = variant_A(d['no_adjust'], d['adjust_last_sum'], dev)
                cv2.imwrite(os.path.join(od, n), cv2.cvtColor(out, cv2.COLOR_RGB2BGR))
            print(f'[A] {ds}: {len(cached)} images -> {od}', flush=True)
        if a.variant in ('F', 'both'):
            od = os.path.join(a.out_dir, 'NSARM_F_no_refine', ds)
            os.makedirs(od, exist_ok=True)
            for n, d in cached.items():
                out = variant_F(d['no_adjust'], dev)
                cv2.imwrite(os.path.join(od, n), cv2.cvtColor(out, cv2.COLOR_RGB2BGR))
            print(f'[F] {ds}: {len(cached)} images -> {od}', flush=True)


if __name__ == '__main__':
    main()
