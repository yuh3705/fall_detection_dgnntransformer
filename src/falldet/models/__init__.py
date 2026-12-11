from __future__ import annotations

from falldet.features import NUM_GLOBAL, NUM_JOINTS


def build_model(cfg: dict):
    name = cfg["model"]["name"]
    if name == "rule":
        from falldet.models.rule import RuleModel

        return RuleModel(**cfg["model"]["rule"], fps=cfg["data"]["fps"])
    if name == "tcn":
        from falldet.models.tcn import CausalTCN

        m = cfg["model"]["tcn"]
        return CausalTCN(
            in_dim=NUM_JOINTS * 3 + NUM_GLOBAL,
            channels=m["channels"],
            kernel=m["kernel"],
            dilations=m["dilations"],
            dropout=m["dropout"],
        )
    if name == "gcn":
        from falldet.models.gcn import CausalSTGCN

        m = cfg["model"]["gcn"]
        return CausalSTGCN(
            channels=m["channels"],
            temporal_kernel=m["temporal_kernel"],
            dropout=m["dropout"],
            window=cfg["data"]["window"],
        )
    if name in ("dgnn_lstm", "dgnn_tf"):
        from falldet.models.dgnn import DGNNTemporal

        m = cfg["model"]["dgnn"]
        return DGNNTemporal(
            temporal="lstm" if name == "dgnn_lstm" else "transformer",
            channels=m["channels"],
            embed=m["embed"],
            window=cfg["data"]["window"],
            dropout=m["dropout"],
            lstm_hidden=m["lstm_hidden"],
            lstm_layers=m["lstm_layers"],
            tf_layers=m["tf_layers"],
            tf_heads=m["tf_heads"],
            tf_ff=m["tf_ff"],
        )
    raise ValueError(f"Mô hình không hỗ trợ: {name}")
