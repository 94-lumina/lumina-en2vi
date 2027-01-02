"""Build model.onnx.zip: int8 encoder and decoder, for apps that run ONNX.

Usage: python -m envi onnx [--run runs/public/styles5]

Writes dist/model.onnx.zip. The cases in it are made with the packed files themselves.
"""

import argparse
import importlib.util
import json
import shutil
import subprocess
import sys
import tempfile
import zipfile
from importlib.metadata import version
from pathlib import Path

import numpy as np
import sentencepiece as spm

from envi import glossary as glossaries
from envi import inputs
from envi.translate import Translator, soften_capitals

ENCODER, DECODER = "encoder_model.onnx", "decoder_model_merged.onnx"
FILES = [ENCODER, DECODER, inputs.TOKENIZER_FILE, "config.json", "cases.json"]
PAPERS = ["LICENSE", "NOTICE"]
ARCHIVE = "model.onnx.zip"
# The export tools, pinned; optimum asks for an older transformers than the rest of the project.
EXPORT_TOOLS = ["optimum-onnx==0.1.0", "transformers==4.57.6"]
SHARED = "model.shared.weight_merged_0"  # the embedding table, as the exporter names it
_FOLDED = "lm_head.weight_folded"


class Failed(Exception):
    """The export did not give a usable model."""


def _graphs(graph):
    yield graph
    for node in graph.node:
        for attribute in node.attribute:
            if attribute.HasField("g"):
                yield from _graphs(attribute.g)


def fold_output_layer(source: Path, target: Path) -> None:
    """The export transposes the embedding table while running, which hides it from the quantizer."""
    import onnx
    from onnx import numpy_helper

    model = onnx.load(source)
    table = next((t for t in model.graph.initializer if t.name == SHARED), None)
    if table is None:
        raise Failed(f"{source.name} has no {SHARED}; the exporter changed its names")
    folded = 0
    for graph in _graphs(model.graph):
        transposes = [n for n in graph.node if n.op_type == "Transpose" and list(n.input) == [SHARED]]
        renamed = {n.output[0] for n in transposes}
        for node in transposes:
            graph.node.remove(node)
        for node in graph.node:
            for i, name in enumerate(node.input):
                if name in renamed:
                    node.input[i] = _FOLDED
        folded += len(transposes)
    if not folded:
        raise Failed(f"{source.name} has no transposed table; the exporter changed its graph")
    model.graph.initializer.append(numpy_helper.from_array(numpy_helper.to_array(table).T.copy(), _FOLDED))
    onnx.save(model, target)


def quantize(fp32: Path, target: Path) -> None:
    from onnxruntime.quantization import QuantType, quantize_dynamic

    with tempfile.TemporaryDirectory() as folder:
        folded = Path(folder) / DECODER
        fold_output_layer(fp32 / DECODER, folded)
        for source, name in ((fp32 / ENCODER, ENCODER), (folded, DECODER)):
            # Gather too: the embedding table is a large part of the model.
            quantize_dynamic(source, target / name, weight_type=QuantType.QInt8, per_channel=True,
                             op_types_to_quantize=["MatMul", "Gather"], extra_options={"EnableSubgraph": True})


def write_config(exported: Path, target: Path) -> None:
    """Only what an app needs; the exporter's own file names a temporary folder."""
    full = json.loads(exported.read_text(encoding="utf-8"))
    config = {key: full[key] for key in (
        "decoder_start_token_id", "eos_token_id", "pad_token_id", "vocab_size",
        "decoder_layers", "decoder_attention_heads", "d_model")}
    config |= {
        "unk_token_id": 1,
        "max_length": inputs.MAX_TOKENS,
        "head_dim": full["d_model"] // full["decoder_attention_heads"],
    }
    target.write_text(json.dumps(config, indent=1) + "\n", encoding="utf-8", newline="\n")


class Net:
    """Greedy decoding with nothing but the two sessions: what an app has to do."""

    def __init__(self, config: dict, encoder, decoder):
        self.config, self.encoder, self.decoder = config, encoder, decoder
        self.outputs = [output.name for output in decoder.get_outputs()]

    @classmethod
    def load(cls, folder: Path, threads: int = 4) -> "Net":
        import onnxruntime

        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = threads
        sessions = [
            onnxruntime.InferenceSession(folder / name, options, providers=["CPUExecutionProvider"])
            for name in (ENCODER, DECODER)
        ]
        return cls(json.loads((folder / "config.json").read_text(encoding="utf-8")), *sessions)

    def generate(self, source_ids: list[int]) -> list[int]:
        """Target ids without the start and end ids."""
        c = self.config
        ids = np.array([source_ids], dtype=np.int64)
        mask = np.ones_like(ids)
        hidden = self.encoder.run(None, {"input_ids": ids, "attention_mask": mask})[0]
        empty = np.zeros((1, c["decoder_attention_heads"], 0, c["head_dim"]), dtype=np.float32)
        past = {f"past_key_values.{layer}.{kind}.{part}": empty for layer in range(c["decoder_layers"])
                for kind in ("decoder", "encoder") for part in ("key", "value")}
        token, result = c["decoder_start_token_id"], []
        for step in range(c["max_length"]):
            feed = {"input_ids": np.array([[token]], dtype=np.int64), "encoder_hidden_states": hidden,
                    "encoder_attention_mask": mask, "use_cache_branch": np.array([step > 0]), **past}
            values = dict(zip(self.outputs, self.decoder.run(None, feed)))
            logits = values["logits"][0, -1].copy()
            logits[c["pad_token_id"]] = -np.inf
            token = int(logits.argmax())
            if token == c["eos_token_id"]:
                break
            result.append(token)
            for name in past:
                # The cross-attention cache comes out of the first step only; later it is empty.
                if ".decoder." in name or step == 0:
                    past[name] = values["present" + name.removeprefix("past_key_values")]
        return result


class OnnxTranslator(Translator):
    """The package's own preparation and markup handling, with the network replaced."""

    def __init__(self, folder: Path):
        self._net = Net.load(folder)
        self._sp = spm.SentencePieceProcessor(model_file=str(folder / inputs.TOKENIZER_FILE))

    def _run_model(self, texts, styles, previous, beam_size, glossary):
        sources = [
            inputs.encode_source(
                self._sp, soften_capitals(text), style, before, glossary=glossaries.match(text, glossary)
            )
            for text, style, before in zip(texts, styles, previous)
        ]
        return [self._sp.decode(self._net.generate(source)) for source in sources]


def make_cases(source: Path, folder: Path) -> dict:
    """The inputs of examples/cases.json, answered by the ONNX files in the folder."""
    spec = importlib.util.spec_from_file_location("standalone", source / "examples/standalone.py")
    standalone = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(standalone)

    class Model(standalone.Model):
        def __init__(self):
            self._net = Net.load(folder)
            self._sp = spm.SentencePieceProcessor(model_file=str(folder / inputs.TOKENIZER_FILE))

        def _run(self, text, style, previous, glossary):
            pieces = standalone.source_pieces(
                self._sp, standalone.soften_capitals(text), style, previous, glossary
            )
            ids = [self._sp.piece_to_id(piece) for piece in pieces]
            result = self._net.generate(ids)
            self.seen = {"pieces": pieces, "input_ids": ids, "output_ids": result}
            return self._sp.decode(result)

    wanted = json.loads((source / "examples/cases.json").read_text(encoding="utf-8"))
    model, cases = Model(), []
    for case in wanted["cases"]:
        model.seen = {"pieces": None, "input_ids": None, "output_ids": None}
        output = model.translate(case["text"], case["style"], case["previous"], case.get("glossary", ()))
        given = {key: case[key] for key in ("text", "style", "previous", "glossary") if key in case}
        cases.append(given | model.seen | {"output": output})
    return {
        "about": "Made with these ONNX files. 'pieces' and 'input_ids' must match exactly (null: do not "
                 "call the model). 'output_ids' are without the start and end ids, greedy decoding.",
        "model": wanted["model"],
        "made_with": {name: version(name) for name in ("onnxruntime", "sentencepiece")},
        "cases": cases,
    }


def pack(source: Path, folder: Path, archive: Path) -> None:
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as packed:
        for name in FILES:
            packed.write(folder / name, name)
        for name in PAPERS:
            packed.write(source / name, name)


def score(source: Path, folder: Path) -> dict[str, float]:
    """chrF on each test set, with the style of every line given."""
    from envi.eval import runner
    from envi.eval.exported import translate_rows

    translator = OnnxTranslator(folder)

    def translate_set(rows):
        return translate_rows(translator, rows)

    with tempfile.TemporaryDirectory() as out:
        summary = runner.evaluate(translate_set, source / "testsets", Path(out))
    return {name: round(result["chrf"], 1) for name, result in summary["sets"].items()}


def _export_graphs(checkpoint: Path, out: Path) -> None:
    tools = [argument for tool in EXPORT_TOOLS for argument in ("--with", tool)]
    command = ["uv", "run", "--no-sync", *tools, "python", "-I", "-X", "utf8", "-m", "envi.onnx_graphs"]
    result = subprocess.run([*command, str(checkpoint.resolve()), str(out.resolve())], capture_output=True,
                            text=True, encoding="utf-8", errors="replace")
    if result.returncode:
        raise Failed(f"the ONNX export failed:\n{result.stderr[-2000:]}")


def build(source: Path, run: Path, work: Path) -> Path:
    """Export, quantize and pack the best checkpoint of a run; returns the archive in `work`."""
    checkpoint, tokenizer = run / "best.pt", run / "ct2" / inputs.TOKENIZER_FILE
    for path in (checkpoint, tokenizer):
        if not path.is_file():
            raise Failed(f"missing {path}; train and export the run first")
    fp32, int8 = work / "fp32", work / "int8"
    int8.mkdir(parents=True, exist_ok=True)
    _export_graphs(checkpoint, fp32)
    quantize(fp32, int8)
    write_config(fp32 / "config.json", int8 / "config.json")
    shutil.copyfile(tokenizer, int8 / inputs.TOKENIZER_FILE)
    data = make_cases(source, int8)
    (int8 / "cases.json").write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n",
                                     encoding="utf-8", newline="\n")
    pack(source, int8, work / ARCHIVE)
    return work / ARCHIVE


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="envi onnx", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--run", type=Path, default=Path("runs/public/styles5"), help="the training run to export")
    args = parser.parse_args(argv)
    source, dist = Path.cwd(), Path.cwd() / "dist"
    with tempfile.TemporaryDirectory() as work:
        try:
            archive = build(source, args.run, Path(work))
        except Failed as error:
            parser.error(str(error))
        print("chrF:", score(source, Path(work) / "int8"))
        dist.mkdir(exist_ok=True)
        shutil.copyfile(archive, dist / ARCHIVE)
    print(f"{dist / ARCHIVE} ({(dist / ARCHIVE).stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
