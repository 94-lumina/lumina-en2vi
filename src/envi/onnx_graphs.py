"""Write the fp32 ONNX graphs of a checkpoint. Run through `envi onnx`, not by hand.

Usage: python -I -m envi.onnx_graphs CHECKPOINT OUT_DIR

Needs optimum, which wants an older transformers than the project uses; `envi.onnx_model`
therefore runs this module in a temporary environment.
"""

import sys
import tempfile
from pathlib import Path

from optimum.exporters.onnx import main_export

from envi.export import load_checkpoint


def main() -> None:
    checkpoint, out = Path(sys.argv[1]), Path(sys.argv[2])
    with tempfile.TemporaryDirectory() as folder:
        load_checkpoint(checkpoint).save_pretrained(folder)
        main_export(folder, out, task="text2text-generation-with-past", library_name="transformers")


if __name__ == "__main__":
    main()
