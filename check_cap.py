"""Offline regression test. Needs torch and numpy, no Dassl, dataset or CLIP download."""
import ast
import math
import runpy
from pathlib import Path
from types import SimpleNamespace as NS
import torch
from torch import nn

root = Path(__file__).resolve().parent
Transformer = runpy.run_path(str(root / "clip/model_chas.py"))["Transformer"]
# Load the real learner definitions without importing Dassl's trainer registry.
source = root / "trainers/CHAS.py"
tree = ast.parse(source.read_text(encoding="utf8"))
tree.body = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name in
             {"ConditionalAttentionPrior", "SharedRepresentationReader", "CHASPromptLearner", "CHASCLIP", "PromptedTextEncoder"}]
exec(compile(tree, str(source), "exec"))
CUSTOM_TEMPLATES = {"mock": "{}"}
clip = NS(tokenize=lambda name: torch.tensor([[1, int(name), 9]]))
_trainer_cfg = lambda cfg: cfg
torch.set_num_threads(1)


def case(mode, text):
    torch.manual_seed(4)
    d = 32
    cfg = NS(DATASET=NS(NAME="mock"), N_REP_TOKENS=5, REP_LAYERS=list(range(6, 13)),
             REP_DIM=16, N_SRB_TOKENS=1, CAP_MODE=mode, CAP_MAX_SCALE=0.5, BOTTLENECK_DIM=8)
    backbone = NS(dtype=torch.float32, ln_final=nn.LayerNorm(d), token_embedding=nn.Embedding(10,d),
                  visual=NS(conv1=nn.Conv2d(3,d,1)))
    backbone.transformer = backbone.visual.transformer = NS(resblocks=range(12))
    model = Transformer(d, 12, 4, text_layer=text,
                        attn_mask=torch.full((6, 6), -torch.inf).triu(1) if text else None,
                        design_details=dict(model="CHAS", prompt_layers=cfg.REP_LAYERS,
                                            num_prompt_tokens=5, cap_mode=mode)).requires_grad_(False)
    learner = CHASPromptLearner(cfg, ["2"], backbone)
    tp, vp, tb, vb = learner()
    prompts, biases = (tp, tb) if text else (vp, vb)
    x = torch.randn(6, 2, d)
    head = torch.randn(d, 3)
    def logits(b):
        out = model([x, prompts, 0], b)[0]
        return out[-1 if text else 0] @ head
    calls = []
    def capture(module, inputs, kwargs):
        calls.append(kwargs.get("attn_mask"))
    hooks = [block.attn.register_forward_pre_hook(capture, with_kwargs=True)
             for block in model.resblocks]
    y = logits(biases)
    for h in hooks:
        h.remove()
    assert torch.isfinite(y).all()
    if mode in ("conditional", "learned", "none"):
        assert len(calls) == 12 and biases[-1] is None
        start = 1 if text else 6
        for mask, b in zip(calls[5:], biases):
            expected = torch.zeros(11, 11)
            if text:
                expected.fill_(-torch.inf).triu_(1)
            if b is not None:
                expected[start:start+5, start:start+5] += b.detach()
            torch.testing.assert_close(mask if mask is not None else torch.zeros_like(expected), expected)
    if mode == "none":
        assert all(b is None for b in biases)
        return
    active = [b for b in biases if b is not None]
    assert len(active) == (7 if mode in ("legacy", "pre_attention") else 6)
    for b in active:
        b.retain_grad()
    y.square().mean().backward()
    with torch.no_grad():
        y = logits(biases)
        change = (y - logits([torch.zeros_like(b) if b is not None else None for b in biases])).abs().max().item()
        perturbed = biases.copy()
        perturbed[len(active)-1] = torch.randn(5, 5)
        last = (y - logits(perturbed)).abs().max().item()
        if text:
            masked = [b + torch.randn_like(b).triu(1) if b is not None else None for b in biases]
            torch.testing.assert_close(y, logits(masked), rtol=0, atol=0)
    grads = [b.grad.norm().item() for b in active]
    print(mode, "EOT" if text else "CLS", "zero_delta=%.6g last_delta=%.6g min_grad=%.6g" %
          (change, last, min(grads)))
    if mode == "legacy":
        assert change == last == max(grads) == 0
        return
    assert last > 0 and all(math.isfinite(g) and g > 0 for g in grads)
    if mode in ("conditional", "pre_attention"):
        cap = learner.text_cap if text else learner.visual_cap
        assert change > 0
        for p in [learner.shared_bridge_state, cap.prior_projector[0].weight,
                  learner.text_state_reader.attn.out_proj.weight,
                  learner.visual_state_reader.attn.out_proj.weight]:
            assert p.grad.isfinite().all() and p.grad.norm() > 0
    else:
        assert (learner.text_bias if text else learner.visual_bias).grad.norm() > 0


def classifier_step():
    torch.manual_seed(17)
    CLIP = runpy.run_path(str(root / "clip/model_chas.py"))["CLIP"]
    cfg = NS(DATASET=NS(NAME="mock"), N_REP_TOKENS=5, REP_LAYERS=list(range(6, 13)),
             REP_DIM=16, N_SRB_TOKENS=1, CAP_MODE="conditional", CAP_MAX_SCALE=0.5, BOTTLENECK_DIM=8)

    backbone = CLIP(32, 16, 12, 64, 4, 3, 10, 32, 4, 12,
                    dict(model="CHAS", prompt_layers=cfg.REP_LAYERS,
                         num_prompt_tokens=5, cap_mode=cfg.CAP_MODE)).requires_grad_(False)
    net = CHASCLIP(cfg, ["2", "3", "4"], backbone)
    images = torch.randn(2, 3, 16, 16)
    opt = torch.optim.AdamW(net.prompt_learner.parameters(), lr=0.001)
    logits = net(images)[0]
    loss = nn.functional.cross_entropy(logits, torch.tensor([0, 2]))
    loss.backward()
    for name, param in net.prompt_learner.named_parameters():
        assert param.grad is not None and param.grad.isfinite().all(), name
    for cap in (net.prompt_learner.visual_cap, net.prompt_learner.text_cap):
        assert cap.prior_projector[0].weight.grad.norm() > 0
    assert net.prompt_learner.shared_bridge_state.grad.norm() > 0
    assert all(p.grad is None for p in backbone.parameters())
    opt.step()
    net.eval()
    with torch.no_grad():
        after = net(images)[0]
        assert after.isfinite().all() and not torch.equal(logits, after)
        torch.testing.assert_close(after, net(images)[0])
    print("CHASCLIP train step and cached inference passed")


if __name__ == "__main__":
    classifier_step()
    for mode in ("legacy", "pre_attention", "conditional", "learned", "none"):
        for text in (False, True):
            case(mode, text)
    print("PASS")
