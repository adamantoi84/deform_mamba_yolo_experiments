"""D3 audit: inti SSM G1 harus identik dengan B2 (host), kecuali K=3 dan modul deformable.
Pakai: python cek_inti_ssm_g1_vs_b2.py <klon Mamba-YOLO, commit 51f7be9>"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from patched_mamba_yolo import prepare
pp, REPO = prepare(sys.argv[1])
from ultralytics.nn.modules.mamba_yolo import SS2D
from ultralytics.nn.tasks import DetectionModel

def ciri(name):
    m = DetectionModel(f'{REPO}/ultralytics/cfg/models/mamba-yolo/' + pp.MODEL_CONFIG[name]['yaml'], nc=8, verbose=False)
    out = []
    for s in [x for x in m.modules() if isinstance(x, SS2D)]:
        out.append((s.out_proj.out_channels, s.x_proj_weight.shape[-1], s.d_state, s.dt_rank, type(s.act).__name__,
                    type(s.out_norm).__name__, tuple(s.conv2d.kernel_size), s.conv2d.bias is not None,
                    type(s.in_proj).__name__, s.in_proj.bias is None, type(s.out_proj).__name__,
                    bool((s.A_logs == 0).all()), bool((s.Ds == 1).all()), s.disable_force32, s.disable_z,
                    s.ssm_low_rank, type(s.dropout).__name__))
    return out, sum(p.numel() for p in m.parameters())

b, nb = ciri('B2'); g, ng = ciri('G1')
assert len(b) == len(g) == 10, (len(b), len(g))
for i, (x, y) in enumerate(zip(b, g)):
    assert x == y, f"blok {i}: {x} vs {y}"
assert abs(ng - nb) / nb <= 0.05, (ng, nb)
print(f"OK: 10/10 blok inti SSM G1 = B2; params G1 {ng:,} vs B2 {nb:,} ({100*(ng-nb)/nb:+.2f}%)")
