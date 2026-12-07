#!/usr/bin/env python3
"""Local case sandbox. Optional trained weights enable real AnchorFuse inference."""
import argparse
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]


def preview(case, text):
    """Small offline mechanism preview for installations without checkpoints."""
    past = case["history"]
    center = sum(past[-4:]) / 4
    trend = max(-1, min(1, (center - sum(past[-8:-4]) / 4) / 4))
    base = [center + trend * (i + 1) * .65 for i in range(6)]
    wrong = re.search(r"miami|marine layer|big sur|coastal fog|tropical ridge", text, re.I)
    shock = case["unit"] == "kt" and re.search(r"gust|squall|cold front|convective", text, re.I)
    noise = re.search(r"seasonal fair weather|light variable breezes", text, re.I)
    gate = 0 if wrong or not text.strip() else .319 if shock else .08 if noise else .16
    if not text.strip():
        impulse = 0
    elif wrong:
        impulse = -8 if case["unit"] == "kt" else 9
    elif shock:
        match = re.search(r"(\d+(?:\.\d+)?)\s*(kt|knot|mph)", text, re.I)
        speed = float(match.group(1)) * (.868976 if match.group(2).lower() == "mph" else 1) if match else 34
        impulse = max(3, min(19, (speed-center)*.7))
    else:
        impulse = (3 if case["unit"] == "kt" else -4) + (2.5 if noise else 0)
    pred = [v + gate * impulse * (.48 + i*.145) for i,v in enumerate(base)]
    return base, pred, gate, "Local mechanism preview"


class AnchorFuseInference:
    """Loads Step 35 HybridTimeMixer AnchorFuse and frozen train-only transforms."""

    def __init__(self, sprint, checkpoints, encoder, device):
        import numpy as np
        import torch
        from transformers import AutoModel, AutoTokenizer

        sys.path.insert(0, str(sprint / "step25_loss_bugfix_diag"))
        from gatemix_v3_fixed_models import GateMixE2Ev3Fixed
        from afd_fixed_models import fit_event_scaler, prepare_inputs

        self.np, self.torch = np, torch
        self.device, self.prepare = torch.device(device), prepare_inputs
        self.encoder = AutoModel.from_pretrained(str(encoder), local_files_only=True).to(self.device).eval()
        self.tokenizer = AutoTokenizer.from_pretrained(str(encoder), local_files_only=True)
        self.tasks = {}
        for task in ("ORD-temp", "ORD-wind"):
            model = GateMixE2Ev3Fixed(36, 6, 6)
            path = checkpoints / f"{task}.pt"
            weights = torch.load(path, map_location="cpu", weights_only=True)
            model.load_state_dict(weights, strict=True)
            data = sprint / "step19_afd_freetext_bench" / "prepared" / f"{task}.npz"
            with np.load(data) as z:
                self.tasks[task] = (model.to(self.device).eval(), z["pca_mu"], z["pca_pc"],
                                    float(z["target_mu"]), float(z["target_sd"]),
                                    fit_event_scaler(z["train_e"]))

    def __call__(self, case, text):
        np, torch = self.np, self.torch
        model, pca_mean, pcs, mu, sd, event_scaler = self.tasks[case["task"]]
        origin = int(case["origin_ns"])
        with torch.inference_mode():
            if text.strip():
                tokens = self.tokenizer(text, truncation=True, max_length=512, return_tensors="pt").to(self.device)
                embedding = torch.nn.functional.normalize(self.encoder(**tokens).last_hidden_state[:, 0].float(), dim=-1)
                event = (embedding.cpu().numpy() - pca_mean) @ pcs
            else:
                event = np.zeros((1, pcs.shape[1]), dtype=np.float32)
            packed = {
                "x": (np.asarray(case["history"], dtype=np.float32)[None] - mu) / sd,
                "e": np.broadcast_to(event[:,None,:], (1,6,event.shape[-1])),
                "t": origin + np.arange(6, dtype=np.int64)[None] * 3_600_000_000_000,
                "origin_ns": np.array([origin], dtype=np.int64),
            }
            inputs, _ = self.prepare(packed, 6, event_scaler)
            batch = {key: torch.as_tensor(value, device=self.device) for key, value in inputs.items()}
            q, pure, _, g = model(batch, force_gate_zero=not text.strip())
            base = (pure[0,:,4] * sd + mu).cpu().tolist()
            forecast = (q[0,:,4] * sd + mu).cpu().tolist()
        return base, forecast, float(g.item()), "PyTorch AnchorFuse · trained checkpoint"


def create_app(predict):
    import gradio as gr

    cases = {case["id"]: case for case in json.loads((ROOT/"assets"/"sandbox_cases.json").read_text())}

    def run(name, text):
        case = cases[name]
        base, forecast, gate, mode = predict(case, text)
        rows = [[step, round(numeric, 3), round(out, 3), observed]
                for step, (numeric, out, observed) in enumerate(zip(base, forecast, case["truth"]))]
        return f"{mode} | {case['unit']} | gate = {gate:.3f}", rows

    with gr.Blocks(analytics_enabled=False, title="AnchorTS Case Sandbox") as app:
        gr.Markdown("# AnchorTS Case Sandbox")
        case = gr.Radio([("ORD routine temperature", "routine"), ("ORD wind surge", "shock"),
                         ("SFO → ORD mismatch", "mismatch")], value="routine", label="Archived case")
        text = gr.Textbox(value=cases["routine"]["bulletin"], label="Editable NWS bulletin", lines=6)
        button = gr.Button("Run Forecast", variant="primary")
        status = gr.Textbox(label="Inference mode", interactive=False)
        result = gr.Dataframe(headers=["Lead (h)", "Numeric median", "AnchorTS median", "Observed"],
                              datatype=["number"] * 4, interactive=False)
        case.change(lambda name: cases[name]["bulletin"], case, text).then(run, [case, text], [status, result])
        button.click(run, [case, text], [status, result])
        app.load(run, [case, text], [status, result])
    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sprint-root", type=Path, help="Local research checkout's EventTSF sprint directory")
    parser.add_argument("--checkpoints", type=Path, help="Directory with trained ORD-temp.pt and ORD-wind.pt state dicts")
    parser.add_argument("--encoder", type=Path, help="Local BGE-M3 model snapshot")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    model_inputs = (args.sprint_root, args.checkpoints, args.encoder)
    if any(model_inputs) and not all(model_inputs):
        parser.error("--sprint-root, --checkpoints and --encoder must be supplied together")
    predictor = AnchorFuseInference(*model_inputs, args.device) if all(model_inputs) else preview
    create_app(predictor).launch(server_name="127.0.0.1", share=False)


if __name__ == "__main__":
    main()
