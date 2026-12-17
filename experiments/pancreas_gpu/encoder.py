"""Frozen scGPT encoder and checkpoint digests."""
from pathlib import Path
FILE_SHA256 = {
    "config.json": "9cf69ca3bdb0215c4188b54c451b6f02adfe68b8f66011a57d0f32845133fd4b",
    "model.safetensors": "a5e33a757431643b3697de7ef6127950cdc49e06e58d4266b3a3ab191b683f14",
    "gene_median_dictionary.pkl": "b3b589bb5ec75040d05fc44dd6bf0184cf87f3c362cf158d196a6ed3b7fe5f39",
    "gene_name_id_dict.pkl": "55e67962e79c0039a6c32d43c5c99f38e51964bbcfa32f736150ee1e285c438c",
    "token_dictionary.pkl": "ab9dc40973fa5224d77b793e2fd114cacf3d08423ed9c4c49caf0ba9c7f218f1",
}


CHECKPOINT_SHA256 = {
    "args.json": "c18e075e018140cb8b2d9029387b9de26607a5ce6a8ccabd6ead70cd76b95d60",
    "best_model.pt": "6cb5d451ab5c4b33eb673adbe4fddc61d2389df1b89b7651a9fe2e557572b922",
    "vocab.json": "acca93d114ca62c3f0f50debbd23e8c87f0714f4737764454f6b2b13f2e8580f",
}
SOURCE = "https://huggingface.co/wanglab/scGPT-human/tree/a24c237"


def build_encoder(args: dict, vocab: dict):
    """GeneEncoder + ContinuousValueEncoder + TransformerEncoder of scGPT v0.1.6 (`TransformerModel._encode`)."""
    import torch
    from torch import nn

    class Encoder(nn.Module):
        def __init__(self):
            super().__init__()
            width = args["embsize"]
            self.encoder = nn.ModuleDict({
                "embedding": nn.Embedding(max(vocab.values()) + 1, width, padding_idx=vocab[args["pad_token"]]),
                "enc_norm": nn.LayerNorm(width)})
            self.value_encoder = nn.ModuleDict({"linear1": nn.Linear(1, width), "linear2": nn.Linear(width, width),
                                                "norm": nn.LayerNorm(width)})
            layer = nn.TransformerEncoderLayer(width, args["nheads"], args["d_hid"], args["dropout"],
                                               batch_first=True, norm_first=False)
            self.transformer_encoder = nn.TransformerEncoder(layer, args["nlayers"], enable_nested_tensor=False)

        def forward(self, ids, values, pad):
            genes = self.encoder["enc_norm"](self.encoder["embedding"](ids))
            x = self.value_encoder["linear1"](values.unsqueeze(-1).clamp(max=512)).relu()
            x = self.value_encoder["norm"](self.value_encoder["linear2"](x))
            x = self.transformer_encoder(genes + x, src_key_padding_mask=pad)
            return torch.nn.functional.normalize(x[:, 0], dim=1)          # <cls>, L2-normalised as upstream

    return Encoder()


def load_model(directory: Path, args: dict, vocab: dict, init: str, init_seed: int):
    import torch

    torch.manual_seed(init_seed)
    model = build_encoder(args, vocab)
    if init == "random":
        # scGPT's own init_weights(): gene embedding ~ U(-0.1, 0.1); every other layer keeps the PyTorch default
        model.encoder["embedding"].weight.data.uniform_(-0.1, 0.1)
        return model.eval().requires_grad_(False), 0
    checkpoint = torch.load(directory / "best_model.pt", map_location="cpu", weights_only=True)
    wanted = {k.replace(".Wqkv.weight", ".in_proj_weight").replace(".Wqkv.bias", ".in_proj_bias"): v
              for k, v in checkpoint.items() if k.startswith(("encoder.", "value_encoder.", "transformer_encoder."))}
    model.load_state_dict(wanted, strict=True)
    for name, tensor in model.state_dict().items():
        if not torch.equal(tensor, wanted[name]):
            raise ValueError(f"scGPT tensor not loaded exactly: {name}")
    return model.eval().requires_grad_(False), len(wanted)


