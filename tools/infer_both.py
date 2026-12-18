"""NSARM inference: one checkpoint, two outputs per image.

Loads the released checkpoint once, then for every input image runs sampling twice:
  - `no_adjust`        : backbone only, adjustment head disabled  (variant F base)
  - `adjust_last_sum`  : adjustment head applied to the summed codes (variant A base)

The adjustment head is applied after all scales are sampled and before VAE decoding;
it does not consume randomness, so both outputs come from the same seed.

Usage (paths may also be given via environment variables CKPT / META / OUT / ATS):
  python3 tools/infer_both.py \
      --ckpt   checkpoints/NSARM_final.pth \
      --meta   data/test/path_caption \
      --out    results/inference \
      --vae    weights/infinity_vae_d56_f8_14_patchify.pth \
      --t5     weights/T5
"""
import sys, os, json, argparse, types

# flex_attention stub: inference runs with use_flex_attn=0, this only lets the import pass
# on torch builds that lack the symbol.
try:
    import torch.nn.attention.flex_attention  # noqa: F401
except Exception:
    _m = types.ModuleType('torch.nn.attention.flex_attention')
    _m.flex_attention = None
    _m.create_block_mask = None
    sys.modules['torch.nn.attention.flex_attention'] = _m

import torch, cv2

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, 'tools'))
os.chdir(REPO)

import run_infinity as RI  # tools/run_infinity.py


_TORCH_LOAD = torch.load  # keep a handle to the unpatched loader


def load_raw_ckpt(p):
    """Load the released checkpoint, unwrapping the training-time container if present.

    NOTE: never enable --enable_model_cache on a training-format `ar-ckpt`; that code path
    converts it to slim format and deletes the original file.
    """
    c = _TORCH_LOAD(p, map_location='cpu', mmap=True, weights_only=False)
    if isinstance(c, dict) and 'trainer' in c:
        c = c['trainer']['gpt_fsdp']
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default=os.environ.get('CKPT', 'checkpoints/NSARM_final.pth'))
    ap.add_argument('--meta', default=os.environ.get('META', 'data/test/path_caption'))
    ap.add_argument('--out', default=os.environ.get('OUT', 'results/inference'))
    ap.add_argument('--ats', default=os.environ.get('ATS', 'adjust_last_sum,no_adjust'),
                    help='comma list of adjustment modes to run per image')
    ap.add_argument('--vae', default='weights/infinity_vae_d56_f8_14_patchify.pth')
    ap.add_argument('--t5', default='weights/T5')
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--cfg', type=float, default=1.0)
    ap.add_argument('--tau', type=float, default=0.5)
    args = ap.parse_args()

    p = argparse.ArgumentParser(); RI.add_common_arguments(p)
    ri_args = p.parse_args(['--cfg', '1', '--tau', str(args.tau), '--pn', '1M', '--model_path', args.ckpt,
                            '--vae_type', '14', '--vae_path', args.vae,
                            '--add_lvl_embeding_only_first_block', '1', '--use_bit_label', '1',
                            '--model_type', 'infinity_8b', '--rope2d_each_sa_layer', '1',
                            '--rope2d_normalized_by_hw', '2', '--use_scale_schedule_embedding', '0',
                            '--checkpoint_type', 'torch', '--text_encoder_ckpt', args.t5,
                            '--text_channels', '2048', '--apply_spatial_patchify', '1',
                            '--enable_model_cache', '0',
                            # Build the refinement head so its weights load; whether it is
                            # actually applied is decided per image by `adjust_type` below.
                            '--adjust_type', 'adjust_last_sum', '--which_cond', 'LQ'])

    tok, enc = RI.load_tokenizer(t5_path=args.t5)
    vae = RI.load_visual_tokenizer(ri_args)
    # run_infinity loads the transformer with a plain torch.load; redirect it so the
    # training-time container is unwrapped before load_state_dict.
    torch.load = lambda p, *a, **k: load_raw_ckpt(p)
    try:
        inf = RI.load_transformer(vae, ri_args)
    finally:
        torch.load = _TORCH_LOAD

    ss = [(1, h, w) for (_, h, w) in RI.dynamic_resolution_h_w[ri_args.h_div_w_template][ri_args.pn]['scales']]
    ats = args.ats.split(',')

    with torch.autocast('cuda', dtype=torch.bfloat16), torch.no_grad():
        for f in sorted(os.listdir(args.meta)):
            if not f.endswith('.jsonl'):
                continue
            ds = f[:-6]  # strip '.jsonl'
            for line in open(os.path.join(args.meta, f)):
                d = json.loads(line)
                n = os.path.basename(d['image_path'])
                if all(os.path.exists(os.path.join(args.out, at, ds, n)) for at in ats):
                    continue
                for at in ats:
                    img = RI.gen_one_img(inf, vae, tok, enc, d['long_caption'],
                                         g_seed=args.seed, gt_leak=0, gt_ls_Bl=None,
                                         negative_prompt='', cfg_list=args.cfg, tau_list=args.tau,
                                         scale_schedule=ss, cfg_insertion_layer=[ri_args.cfg_insertion_layer],
                                         vae_type=ri_args.vae_type,
                                         sampling_per_bits=ri_args.sampling_per_bits,
                                         enable_positive_prompt=ri_args.enable_positive_prompt,
                                         trunk_scale=100, img_path=d['image_path'],
                                         adjust_type=at, which_cond='LQ')
                    os.makedirs(os.path.join(args.out, at, ds), exist_ok=True)
                    cv2.imwrite(os.path.join(args.out, at, ds, n), img.cpu().numpy())
                    print('saved', at, ds, n, flush=True)


if __name__ == '__main__':
    main()
