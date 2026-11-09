"""Print the input/output tensor contract of the bundled LiteRT models."""
import sys
from pathlib import Path

from ai_edge_litert.interpreter import Interpreter

ASSETS = Path(__file__).resolve().parent.parent / "app" / "src" / "main" / "assets"

for path in sorted(ASSETS.glob("*.tflite")) if len(sys.argv) < 2 else map(Path, sys.argv[1:]):
    it = Interpreter(model_path=str(path))
    print(f"== {path.name}")
    for d in it.get_input_details():
        print("  in ", d["name"], d["shape"], d["dtype"].__name__)
    for d in it.get_output_details():
        print("  out", d["name"], d["shape"], d["dtype"].__name__)
    print("  signatures", it.get_signature_list())
