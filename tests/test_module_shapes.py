import torch

from module import (
    ARPredictor,
    Attention,
    ConditionalBlock,
    Embedder,
    MLP,
    SIGReg,
    Transformer,
    modulate,
)


def test_modulate_applies_adaln_affine_transform():
    x = torch.tensor([[1.0, 2.0]])
    shift = torch.tensor([[0.5, -1.0]])
    scale = torch.tensor([[2.0, -0.5]])

    torch.testing.assert_close(modulate(x, shift, scale), x * (1 + scale) + shift)


def test_small_module_forward_shapes_are_stable():
    torch.manual_seed(0)

    embedder = Embedder(input_dim=3, smoothed_dim=5, emb_dim=7, mlp_scale=2)
    assert embedder(torch.randn(2, 4, 3)).shape == (2, 4, 7)

    mlp = MLP(input_dim=7, hidden_dim=11, output_dim=5)
    assert mlp(torch.randn(8, 7)).shape == (8, 5)

    attn = Attention(dim=8, heads=2, dim_head=4, dropout=0.0)
    assert attn(torch.randn(2, 5, 8), causal=True).shape == (2, 5, 8)
    assert attn(torch.randn(2, 5, 8), causal=False).shape == (2, 5, 8)


def test_transformer_supports_standard_and_conditional_blocks():
    torch.manual_seed(0)
    x = torch.randn(2, 4, 3)

    standard = Transformer(
        input_dim=3,
        hidden_dim=8,
        output_dim=5,
        depth=1,
        heads=2,
        dim_head=4,
        mlp_dim=16,
        dropout=0.0,
    )
    assert standard(x).shape == (2, 4, 5)

    conditional = Transformer(
        input_dim=3,
        hidden_dim=8,
        output_dim=5,
        depth=1,
        heads=2,
        dim_head=4,
        mlp_dim=16,
        dropout=0.0,
        block_class=ConditionalBlock,
    )
    assert conditional(x, c=torch.randn(2, 4, 3)).shape == (2, 4, 5)


def test_autoregressive_predictor_and_sigreg_are_cpu_safe():
    torch.manual_seed(0)

    predictor = ARPredictor(
        num_frames=6,
        depth=1,
        heads=2,
        mlp_dim=16,
        input_dim=4,
        hidden_dim=8,
        output_dim=4,
        dim_head=4,
        dropout=0.0,
        emb_dropout=0.0,
    )
    assert predictor(torch.randn(2, 5, 4), torch.randn(2, 5, 4)).shape == (2, 5, 4)

    reg = SIGReg(knots=5, num_proj=8)
    value = reg(torch.randn(3, 4, 6))
    assert value.shape == ()
    assert torch.isfinite(value)
