import json
import zipfile
from types import SimpleNamespace

import numpy as np
import onnx
import onnxruntime
import pytest
from onnx import TensorProto, helper, numpy_helper

from envi import onnx_model

CONFIG = {"decoder_start_token_id": 9, "pad_token_id": 9, "eos_token_id": 0, "max_length": 6,
          "decoder_layers": 1, "decoder_attention_heads": 2, "head_dim": 4}


def graph_with_transposed_table(path):
    """Two branches that each transpose the table, as the exported decoder does."""
    table = numpy_helper.from_array(np.arange(12, dtype=np.float32).reshape(4, 3), onnx_model.SHARED)

    def branch(name):
        nodes = [
            helper.make_node("Transpose", [onnx_model.SHARED], [f"{name}_t"]),
            helper.make_node("MatMul", ["x", f"{name}_t"], [f"{name}_y"]),
        ]
        output = helper.make_tensor_value_info(f"{name}_y", TensorProto.FLOAT, [1, 4])
        return helper.make_graph(nodes, name, [], [output])

    graph = helper.make_graph(
        [helper.make_node("If", ["flag"], ["y"], then_branch=branch("then"), else_branch=branch("else"))],
        "decoder",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3]),
         helper.make_tensor_value_info("flag", TensorProto.BOOL, [])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
        [table],
    )
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8), path)


def answers(path):
    session = onnxruntime.InferenceSession(path, providers=["CPUExecutionProvider"])
    x = np.array([[1.0, 2.0, 3.0]], dtype=np.float32)
    return [session.run(None, {"x": x, "flag": np.array(flag)})[0].tolist() for flag in (True, False)]


def test_folding_the_output_layer_keeps_the_numbers_and_removes_the_transpose(tmp_path):
    graph_with_transposed_table(tmp_path / "in.onnx")
    onnx_model.fold_output_layer(tmp_path / "in.onnx", tmp_path / "out.onnx")
    folded = onnx.load(tmp_path / "out.onnx").graph
    [branches] = folded.node
    assert [n.op_type for a in branches.attribute for n in a.g.node] == ["MatMul", "MatMul"]
    assert answers(tmp_path / "out.onnx") == answers(tmp_path / "in.onnx")


class FakeEncoder:
    def run(self, names, feed):
        return [np.zeros((1, feed["input_ids"].shape[1], 8), dtype=np.float32)]


class FakeDecoder:
    """Says the given tokens, and returns the cross-attention cache on the first step only."""

    def __init__(self, tokens):
        self.tokens, self.feeds = tokens, []

    def get_outputs(self):
        names = ["logits"] + [f"present.0.{k}.{p}" for k in ("decoder", "encoder") for p in ("key", "value")]
        return [SimpleNamespace(name=name) for name in names]

    def run(self, names, feed):
        self.feeds.append(feed)
        step = len(self.feeds)
        logits = np.zeros((1, 1, 10), dtype=np.float32)
        logits[0, 0, 9] = 100.0  # padding must never be chosen
        logits[0, 0, self.tokens[step - 1]] = 1.0
        grown = np.zeros((1, 2, step, 4), dtype=np.float32)
        cross = np.ones((1, 2, 5, 4) if step == 1 else (0, 2, 5, 4), dtype=np.float32)
        return [logits, grown, grown, cross, cross]


def test_decoding_keeps_the_first_cross_attention_cache_and_stops_at_the_end():
    decoder = FakeDecoder([5, 7, 0, 3])
    net = onnx_model.Net(CONFIG, FakeEncoder(), decoder)
    assert net.generate([2, 3, 0]) == [5, 7]
    assert [bool(f["use_cache_branch"][0]) for f in decoder.feeds] == [False, True, True]
    assert [int(f["input_ids"][0, 0]) for f in decoder.feeds] == [9, 5, 7]
    assert [f["past_key_values.0.decoder.key"].shape[2] for f in decoder.feeds] == [0, 1, 2]
    assert [f["past_key_values.0.encoder.key"].shape for f in decoder.feeds[1:]] == [(1, 2, 5, 4)] * 2


def test_decoding_stops_at_the_length_limit():
    assert len(onnx_model.Net(CONFIG, FakeEncoder(), FakeDecoder([4] * 20)).generate([2])) == 6


def test_the_config_names_the_ids_and_no_folder(tmp_path):
    full = {"_name_or_path": "somewhere/temporary", "decoder_start_token_id": 32000, "eos_token_id": 0,
            "pad_token_id": 32000, "vocab_size": 32001, "decoder_layers": 4, "decoder_attention_heads": 10,
            "d_model": 640}
    (tmp_path / "full.json").write_text(json.dumps(full), encoding="utf-8")
    onnx_model.write_config(tmp_path / "full.json", tmp_path / "config.json")
    written = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
    assert "_name_or_path" not in written
    assert (written["decoder_start_token_id"], written["eos_token_id"], written["head_dim"]) == (32000, 0, 64)


def test_the_archive_holds_exactly_the_files_an_app_asked_for(tmp_path):
    for name in [*onnx_model.FILES, "LICENSE", "NOTICE", "left-over.onnx"]:
        (tmp_path / name).write_text(name, encoding="utf-8")
    onnx_model.pack(tmp_path, tmp_path, tmp_path / onnx_model.ARCHIVE)
    with zipfile.ZipFile(tmp_path / "model.onnx.zip") as packed:
        assert sorted(packed.namelist()) == sorted(
            ["encoder_model.onnx", "decoder_model_merged.onnx", "spm.model", "config.json",
             "LICENSE", "NOTICE", "cases.json"])
